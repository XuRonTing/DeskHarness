import os
import re
import json
import subprocess
from pathlib import Path
from openai import OpenAI

# ================= 1. 核心配置（针对本地 Ollama 与 16GB 显存调优） =================
BASE_URL = "http://localhost:11434/v1"
API_KEY = "ollama"
MODEL_NAME = "gemma4:26b"  # 若已创建 gemma4-32k 也可直接填 "gemma4-32k"
NUM_CTX = 16384            # 显存安全上下文上限（16K 兼顾速度与长对话）
MAX_TOOL_OUTPUT_CHARS = 4500  # 单次工具输出截断上限，防止读大文档撑爆上下文
PROFILE_CHAR_LIMIT = 4000  # 画像字数上限（唯一真源）：BASE_SYSTEM_PROMPT / update_profile / TOOLS_SCHEMA 三处共用
CONFIRM_RISKY_ACTIONS = True  # 覆盖已有文件或执行 Shell 命令前人工确认

# 画像/备份文件锚定到脚本所在目录：无论从哪个工作目录启动，读写都指向同一份档案
BASE_DIR = Path(__file__).resolve().parent
PROFILE_FILE = BASE_DIR / "agent_profile.md"
PROFILE_BACKUP_FILE = BASE_DIR / "agent_profile.bak.md"
SUMMARY_FILE = BASE_DIR / "个人总结.txt"  # 完整个人档案：不进常驻上下文，按需经 search_profile 检索
client = OpenAI(base_url=BASE_URL, api_key=API_KEY)

# 档案检索预算（由 NUM_CTX 推导，非硬编码）：单次检索返回总量不超过窗口的 1/4，为对话历史与输出留余量
PROFILE_SEARCH_BUDGET = NUM_CTX // 4

BASE_SYSTEM_PROMPT = f"""你是一个运行在 Windows 本地的轻量级智能助手，可以直接操作本地文件（支持纯文本、代码、Word、Excel、PDF）及执行命令。
工作准则：
1. 路径默认相对于当前工作目录，也支持 ~/Desktop 或完整绝对路径。
2. 探索陌生目录时，先调用 list_files 查看结构，再按需分批调用 read_file 阅读核心文档，切勿一次性盲目扫描无关系统目录。
3. 当用户要求了解其背景或整理资料时，分批阅读核心文件后，将提炼出的结构化个人/工作画像调用 update_profile 写入长期档案。
4. 工具执行完成后，用简洁清晰的中文汇报结果。
5. 持续进化：在日常对话中，留意用户的沟通偏好、技术习惯、工作流规则或新的长期项目信息。一旦发现值得长期记住的新特征，主动调用 update_profile 将其合并更新到画像档案中（保持档案精炼，合并重复项，控制在 {PROFILE_CHAR_LIMIT} 字以内），无需打断用户询问是否保存。
"""

# ================= 1b. 个人档案分块检索（个人总结.txt 按需加载，不占常驻上下文） =================
# 分块锚点：编号段落(1) 2) ...) 与具名小节(个人背景/当前关注/近期动态)，按文档自身结构切分，不按固定字符数硬切
_SECTION_ANCHOR = re.compile(r"^(\d+\)|个人背景|当前关注|近期动态|另有意向)")

def _bigrams(text: str) -> set:
    """字符 2-gram 集合：对中英文混排无需分词库，短查询也能匹配"""
    s = re.sub(r"\s+", "", text.lower())
    return {s[i:i + 2] for i in range(len(s) - 1)} if len(s) >= 2 else ({s} if s else set())

def load_summary_blocks() -> list[dict]:
    """把个人总结.txt 切为带标题的块；结果随文件变化实时重读，不缓存"""
    if not SUMMARY_FILE.exists():
        return []
    lines = SUMMARY_FILE.read_text(encoding="utf-8", errors="replace").splitlines()
    blocks: list[dict] = []
    # 每块 = (标题, 正文行列表)。锚点行本身既可能是纯标题("个人背景")，也可能标题+正文合一("1) 桌面…")
    cur_title, cur_lines = "档案总览", []

    def is_anchor(text: str) -> bool:
        return bool(re.match(r"^\d+\)", text)) or text in {"个人背景", "当前关注", "近期动态"} \
            or text.startswith("另有意向")

    def is_pure_heading(text: str) -> bool:
        # 纯标题行才不纳入正文；编号段落的整行本身就是正文
        return text in {"个人背景", "当前关注", "近期动态"}

    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        if is_anchor(stripped):
            if cur_lines:  # 有正文才成块，避免空块
                blocks.append({"title": cur_title, "text": "\n".join(cur_lines)})
            cur_title = stripped
            cur_lines = [] if is_pure_heading(stripped) else [stripped]  # 编号行正文自带
        else:
            cur_lines.append(stripped)
    if cur_lines:
        blocks.append({"title": cur_title, "text": "\n".join(cur_lines)})
    return blocks

def search_profile(query: str) -> str:
    """按关键词检索个人完整档案（个人总结.txt），返回最相关的若干原文块。
    打分 = 查询 2-gram 的逆文档频率加权覆盖率（稀有词权重高，抑制长块/常见词偏置），叠加标题命中。
    阈值取最高分的相对比例（非固定 magic number），返回总量受 PROFILE_SEARCH_BUDGET 约束。"""
    blocks = load_summary_blocks()
    if not blocks:
        return "错误：未找到个人档案文件 " + str(SUMMARY_FILE)
    if not query or not query.strip():
        return "个人档案目录（可按需检索）：\n" + "\n".join(f"- {short_title(b['title'])}" for b in blocks)

    q_grams = _bigrams(query)
    if not q_grams:
        return "关键词过短，请提供至少两个字符的关键词。"

    # IDF：某 gram 出现在越少块里，区分度越高。出现块数为0时给一个极小权重避免除零
    n = len(blocks)
    block_grams = [_bigrams(b["text"]) for b in blocks]
    import math
    idf = {g: math.log(n / (1 + sum(1 for bg in block_grams if g in bg))) + 1e-9 for g in q_grams}

    scored = []
    for b, bg in zip(blocks, block_grams):
        hit_grams = q_grams & bg
        weight = sum(idf[g] for g in hit_grams)
        max_weight = sum(idf.values())
        coverage = weight / max_weight if max_weight > 0 else 0.0
        # 长度归一：弱抑制超长块，指数由块长差异经验确定，避免长块因绝对命中多而霸榜
        length_penalty = 1 / (len(bg) ** 0.2) if bg else 0.0
        title_bonus = 0.1 if (q_grams & _bigrams(b["title"])) else 0.0
        scored.append((coverage * (0.7 + 0.3 * length_penalty) + title_bonus, b))
    scored = [(s, b) for s, b in scored if s > 0]
    if not scored:
        return f"档案中未检索到与“{query}”相关的内容，可尝试更宽泛的关键词。"

    scored.sort(key=lambda x: x[0], reverse=True)
    top_score = scored[0][0]
    relevant = [(s, b) for s, b in scored if s >= top_score * 0.4]

    parts, used = [], 0
    for s, b in relevant:
        chunk = f"【{short_title(b['title'])}】(相关度{s:.2f})\n{b['text']}"
        if used + len(chunk) > PROFILE_SEARCH_BUDGET:
            break
        parts.append(chunk)
        used += len(chunk)
    return "\n\n".join(parts) if parts else f"“{query}”相关块超出单次检索预算，请缩小关键词。"

def short_title(title: str, limit: int = 24) -> str:
    """编号段落的标题即整行正文，需截断为短标题用于目录展示"""
    return title if len(title) <= limit else title[:limit] + "…"

def get_profile_catalog() -> str:
    """生成档案目录（短标题），嵌入常驻 system prompt，让模型知道完整档案可检索"""
    blocks = load_summary_blocks()
    return "；".join(short_title(b["title"]) for b in blocks) if blocks else "（档案文件缺失）"

def get_system_prompt() -> str:
    """动态加载长期个人画像档案 + 完整档案目录"""
    catalog = get_profile_catalog()
    header = f"{BASE_SYSTEM_PROMPT}\n\n【可检索的完整个人档案目录】\n{catalog}\n"
    header += "需要了解用户在某主题上的详细背景时，调用 search_profile(query) 传入关键词检索原文（如：zimo、六爻、CRM、求职、修仙）。"
    if PROFILE_FILE.exists():
        profile_text = PROFILE_FILE.read_text(encoding="utf-8", errors="replace").strip()
        if profile_text:
            return f"{header}\n\n【已保存的用户背景与工作偏好档案】\n{profile_text}"
    return header


# ================= 2. 多格式文件解析器 =================
def _extract_docx(target: Path) -> str:
    from docx import Document
    doc = Document(str(target))
    parts = []
    for p in doc.paragraphs:
        if p.text.strip():
            parts.append(p.text.strip())
    for idx, table in enumerate(doc.tables, 1):
        parts.append(f"\n--- 表格 {idx} ---")
        for row in table.rows:
            cells = [c.text.strip().replace("\n", " ") for c in row.cells]
            parts.append(" | ".join(cells))
    return "\n".join(parts) if parts else "[Word 文档为空]"


def _extract_xlsx(target: Path) -> str:
    import openpyxl
    wb = openpyxl.load_workbook(str(target), data_only=True, read_only=True)
    parts = []
    for sheet_name in wb.sheetnames:
        ws = wb[sheet_name]
        parts.append(f"=== Sheet: {sheet_name} ===")
        row_count = 0
        for row in ws.iter_rows(values_only=True):
            if any(cell is not None for cell in row):
                row_str = " | ".join("" if c is None else str(c).strip() for c in row)
                parts.append(row_str)
                row_count += 1
                if row_count >= 120:  # 单表最多提取前 120 行，防止超大 Excel 撑爆上下文
                    parts.append("... [当前 Sheet 行数过多，已截取前 120 行]")
                    break
    wb.close()
    return "\n".join(parts) if parts else "[Excel 表格为空]"


def _extract_pdf(target: Path) -> str:
    from pypdf import PdfReader
    reader = PdfReader(str(target))
    total_pages = len(reader.pages)
    parts = [f"[PDF 总页数: {total_pages}]"]
    for i, page in enumerate(reader.pages[:30], 1):  # 最多读取前 30 页
        text = (page.extract_text() or "").strip()
        if text:
            parts.append(f"--- 第 {i} 页 ---\n{text}")
    if total_pages > 30:
        parts.append(f"... [PDF 共 {total_pages} 页，已截取前 30 页]")
    return "\n".join(parts) if len(parts) > 1 else "[PDF 未提取到可选中文本，可能是纯扫描图片版]"


# ================= 3. 本地工具实现 =================
def read_file(path: str) -> str:
    """统一读取本地文件（自动识别 txt/md/代码、.docx、.xlsx/.xlsm、.pdf）"""
    target = Path(path).expanduser()
    if not target.exists():
        return f"错误：文件不存在 -> {target}"
    if target.is_dir():
        return f"错误：目标是一个文件夹而非文件，请改用 list_files -> {target}"

    suffix = target.suffix.lower()
    try:
        if suffix == ".docx":
            content = _extract_docx(target)
        elif suffix in {".xlsx", ".xlsm"}:
            content = _extract_xlsx(target)
        elif suffix == ".pdf":
            content = _extract_pdf(target)
        elif suffix in {".doc", ".xls"}:
            return f"提示：暂不支持旧版二进制格式 {suffix}，请先另存为 .docx 或 .xlsx 后再读取。"
        else:
            content = target.read_text(encoding="utf-8", errors="replace")
    except ImportError as e:
        return f"缺少解析依赖库：{e}。请先运行 pip install python-docx openpyxl pypdf"
    except Exception as e:
        return f"读取文件失败（{target.name}）：{e}"

    if len(content) > MAX_TOOL_OUTPUT_CHARS:
        return content[:MAX_TOOL_OUTPUT_CHARS] + f"\n... [内容过长已截断，原始总字符数: {len(content)}]"
    return content

import base64
from io import BytesIO

def analyze_image(image_path: str = "clipboard", question: str = "请详细描述这张图片的内容，并提取其中所有关键文字或报错信息。") -> str:
    """读取本地图片文件或当前 Windows 剪贴板截图，调用多模态模型进行视觉解析"""
    from PIL import Image, ImageGrab

    try:
        if image_path.strip().lower() in {"clipboard", "剪贴板", ""}:
            img = ImageGrab.grabclipboard()
            if img is None:
                return "错误：当前剪贴板中没有图片。请先截图（Win+Shift+S）或直接传入图片文件路径。"
        else:
            # 自动去除拖入终端时自带的双引号或单引号
            clean_path = image_path.strip().strip('"').strip("'")
            target = Path(clean_path).expanduser()
            if not target.exists():
                return f"错误：找不到图片文件 -> {target}"
            img = Image.open(target)

        # 统一转为 RGB 并限制最大边长为 1280px，防止超清大图占用过多显存和 tokens
        img = img.convert("RGB")
        img.thumbnail((1280, 1280))
        buf = BytesIO()
        img.save(buf, format="JPEG", quality=85)
        b64_str = base64.b64encode(buf.getvalue()).decode("utf-8")

        # 发起多模态单轮视觉识别请求
        vision_res = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": question},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_str}"}},
                    ],
                }
            ],
            extra_body={"options": {"num_ctx": NUM_CTX}},
        )
        return vision_res.choices[0].message.content or "[未识别出有效内容]"
    except ImportError:
        return "缺少依赖库，请先运行 pip install pillow"
    except Exception as e:
        return f"图片解析失败：{e}"

def write_file(path: str, content: str) -> str:
    """创建或覆盖写入本地文本文件"""
    target = Path(path).expanduser()
    if CONFIRM_RISKY_ACTIONS and target.exists():
        ans = input(f"  [安全确认] 文件已存在，是否覆盖 {target}? [y/N]: ").strip().lower()
        if ans != "y":
            return "用户取消了文件覆盖操作。"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return f"成功写入文件：{target.resolve()}（共 {len(content)} 字符）"


def list_files(directory: str = ".") -> str:
    """列出指定目录下的文件和子文件夹"""
    target = Path(directory).expanduser()
    if not target.exists():
        return f"错误：目录不存在 -> {target}"
    if not target.is_dir():
        return f"错误：该路径不是文件夹 -> {target}"

    skip_dirs = {".git", ".venv", "venv", "node_modules", "__pycache__", "$RECYCLE.BIN", "System Volume Information"}
    items = []
    for p in sorted(target.iterdir()):
        if p.name in skip_dirs:
            continue
        if p.is_dir():
            items.append(f"[DIR]  {p.name}")
        else:
            size_kb = round(p.stat().st_size / 1024, 1)
            items.append(f"[FILE] {p.name} ({size_kb} KB)")
    return "\n".join(items[:120]) if items else "目录为空"


def update_profile(new_full_profile: str) -> str:
    """更新并覆盖写入整合后的完整长期个人画像档案 agent_profile.md"""
    if len(new_full_profile) > PROFILE_CHAR_LIMIT:
        return f"更新失败：画像内容超过 {PROFILE_CHAR_LIMIT} 字符上限，请精简合并旧条目后再保存。"
    if PROFILE_FILE.exists():
        PROFILE_BACKUP_FILE.write_text(PROFILE_FILE.read_text(encoding="utf-8"), encoding="utf-8")
    PROFILE_FILE.write_text(new_full_profile, encoding="utf-8")
    return f"已后台更新个人画像档案（当前 {len(new_full_profile)} 字符）"

def run_shell(command: str) -> str:
    """在本地 PowerShell 中执行命令并返回输出"""
    if CONFIRM_RISKY_ACTIONS:
        ans = input(f"  [安全确认] 允许执行命令 `{command}` ? [y/N]: ").strip().lower()
        if ans != "y":
            return "用户拒绝执行该 Shell 命令。"
    try:
        res = subprocess.run(
            ["powershell", "-NoProfile", "-Command", command],
            capture_output=True,
            text=True,
            timeout=30,
            encoding="utf-8",
            errors="replace",
        )
        output = (res.stdout + "\n" + res.stderr).strip()
        if not output:
            return f"命令执行完成（退出码: {res.returncode}，无文本输出）"
        if len(output) > MAX_TOOL_OUTPUT_CHARS:
            return output[:MAX_TOOL_OUTPUT_CHARS] + "\n... [输出过长已截断]"
        return output
    except Exception as e:
        return f"命令执行异常：{e}"


TOOL_MAP = {
    "read_file": read_file,
    "write_file": write_file,
    "list_files": list_files,
    "update_profile": update_profile,
    "search_profile": search_profile,
    "run_shell": run_shell,
    "analyze_image": analyze_image,
}

TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "读取本地文件内容，支持 txt/md/代码 以及 Word(.docx)、Excel(.xlsx/.xlsm)、PDF(.pdf)",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string", "description": "文件路径，如 ~/Desktop/方案.docx"}},
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "创建或写入本地文本/Markdown/代码文件",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "目标文件路径"},
                    "content": {"type": "string", "description": "要写入的文本内容"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "查看指定目录下的文件和子文件夹列表（自动跳过系统及虚拟环境冗余目录）",
            "parameters": {
                "type": "object",
                "properties": {"directory": {"type": "string", "description": "目录路径，默认为当前目录 ."}},
            },
        },
    },
{
    "type": "function",
    "function": {
        "name": "update_profile",
        "description": f"将整理或合并后的完整用户个人画像、项目背景、技术栈和工作偏好写入长期记忆文件 agent_profile.md（总长度控制在 {PROFILE_CHAR_LIMIT} 字符以内）",
        "parameters": {
            "type": "object",
            "properties": {
                "new_full_profile": {"type": "string", "description": "合并新旧信息后的完整 Markdown 格式用户画像内容"},
            },
            "required": ["new_full_profile"],
        },
    },
},
    {
        "type": "function",
        "function": {
            "name": "search_profile",
            "description": "检索用户完整个人档案（个人总结.txt）中与关键词相关的原文段落。涵盖五大项目、个人背景、当前关注、近期动态。当需要深入了解用户某方面背景/项目细节时调用，传入具体关键词；不传或传空则返回档案目录。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "检索关键词，如 zimo、六爻、CRM、求职、修仙、小红书"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_shell",
            "description": "执行本地 PowerShell 命令或 Python 脚本",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string", "description": "要执行的 PowerShell 命令"}},
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "analyze_image",
            "description": "查看并识别本地图片文件（jpg/png/webp等）或当前剪贴板截图的内容与文字",
            "parameters": {
                "type": "object",
                "properties": {
                    "image_path": {
                        "type": "string",
                        "description": "本地图片路径；如果用户说看刚截的图或剪贴板图片，传入 'clipboard'",
                    },
                    "question": {
                        "type": "string",
                        "description": "希望针对图片回答的具体问题或提取要求",
                    },
                },
                "required": ["image_path"],
            },
        },
    },
]


# ================= 4. 上下文裁剪与 Agent 主循环 =================
SUMMARY_TRIGGER_COUNT = 14  # 当历史消息（不含 system）超过 14 条时触发自动总结压缩
KEEP_RECENT_MESSAGES = 4    # 压缩时保留最近 4 条原始消息，确保当前对话衔接自然


def compress_history(messages: list) -> list:
    """当对话轮数达到阈值时，自动将早期对话总结为精简摘要，大幅降低 Token 消耗"""
    # messages[0] 是 system prompt，不计入对话历史条数
    history = messages[1:]
    if len(history) <= SUMMARY_TRIGGER_COUNT:
        return messages

    # 切分出需要被压缩的早期消息，以及需要原样保留的最近消息
    to_summarize = history[:-KEEP_RECENT_MESSAGES]
    recent = history[-KEEP_RECENT_MESSAGES:]

    # 避免 recent 开头恰好是孤立的 tool 消息（防止部分模型校验报错）
    while recent and recent[0].get("role") == "tool":
        to_summarize.append(recent.pop(0))

    # 把早期对话整理成纯文本（跳过冗余工具 Schema，只提炼核心事实）
    digest_lines = []
    for m in to_summarize:
        role = m.get("role", "")
        content = (m.get("content") or "").strip()
        if not content:
            continue
        if role == "tool":
            # 工具返回结果只取前 300 字参与总结，进一步省 Token
            digest_lines.append(f"[工具结果]: {content[:300]}")
        else:
            digest_lines.append(f"[{role}]: {content[:800]}")

    if not digest_lines:
        return [messages[0]] + recent

    print("  [上下文自动压缩] 历史对话较长，正在后台提炼阶段摘要以节省 Token...")
    try:
        sum_res = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {
                    "role": "system",
                    "content": "你是一个对话压缩助手。请将以下历史对话提炼为简明扼要的阶段摘要（控制在 300 字以内），"
                               "务必保留：1.用户的核心目标与约束；2.已修改/读取的关键文件路径及结论；3.尚未完成的待办事项。去掉寒暄与冗余过程。",
                },
                {"role": "user", "content": "\n".join(digest_lines)},
            ],
            extra_body={"options": {"num_ctx": 8192}},  # 总结任务用 8K 窗口即可，速度极快
        )
        summary_text = (sum_res.choices[0].message.content or "").strip()
    except Exception as e:
        print(f"  [自动压缩跳过] 总结调用异常（{e}），回退为普通窗口裁剪")
        return [messages[0]] + recent

    if not summary_text:
        return [messages[0]] + recent

    print(f"  [上下文自动压缩] 完成（已将 {len(to_summarize)} 条旧消息浓缩为 {len(summary_text)} 字摘要）")
    summary_msg = {
        "role": "system",
        "content": f"【早期对话阶段摘要】\n{summary_text}",
    }
    return [messages[0], summary_msg] + recent


def chat_loop():
    messages = [{"role": "system", "content": get_system_prompt()}]
    profile_status = "已加载 agent_profile.md" if PROFILE_FILE.exists() else "尚未建立 agent_profile.md"
    print(f"已连接本地模型: {MODEL_NAME} | 上下文上限: {NUM_CTX} tokens | 画像状态: {profile_status}")
    print("输入指令开始（输入 /new 清空当前对话并重新加载画像，输入 exit 退出）：\n")

    while True:
        try:
            user_input = input("你 > ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n已退出。")
            break

        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit"}:
            break
        if user_input.lower() == "/new":
            messages = [{"role": "system", "content": get_system_prompt()}]
            print("已开启新对话，当前对话上下文已清空（长期画像档案已自动保留）。\n")
            continue

        messages.append({"role": "user", "content": user_input})

        while True:
            messages[0]["content"] = get_system_prompt()
            messages = compress_history(messages)
            try:
                response = client.chat.completions.create(
                    model=MODEL_NAME,
                    messages=messages,
                    tools=TOOLS_SCHEMA,
                    extra_body={"options": {"num_ctx": NUM_CTX}},
                )
            except Exception as e:
                print(f"\n[请求异常] {e}\n")
                break

            msg = response.choices[0].message
            assistant_msg = {"role": "assistant", "content": msg.content or ""}
            if msg.tool_calls:
                assistant_msg["tool_calls"] = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments,
                        },
                    }
                    for tc in msg.tool_calls
                ]
            messages.append(assistant_msg)

            if msg.tool_calls:
                for tc in msg.tool_calls:
                    fn_name = tc.function.name
                    try:
                        args = json.loads(tc.function.arguments or "{}")
                    except json.JSONDecodeError:
                        args = {}

                    print(f"  [调用工具] {fn_name}({args})")
                    fn = TOOL_MAP.get(fn_name)
                    result = fn(**args) if fn else f"未知工具: {fn_name}"
                    preview = result.replace("\n", " ")[:120]
                    print(f"  [执行结果] {preview}{'...' if len(result) > 120 else ''}")

                    messages.append({
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": str(result),
                    })
                continue
            
            # 情况 B：模型无需再调工具，直接输出最终回答
            reply_text = (msg.content or "").strip()
            # 兼容部分推理模型把内容放在 reasoning / reasoning_content 字段的情况
            if not reply_text:
                extra = getattr(msg, "model_extra", {}) or {}
                reply_text = (extra.get("reasoning") or extra.get("reasoning_content") or "").strip()

            if not reply_text:
                print("\nAgent > [模型本次返回了空内容，建议输入 /new 清空长上下文后重试]\n")
            else:
                print(f"\nAgent > {reply_text}\n")
            break



if __name__ == "__main__":
    chat_loop()