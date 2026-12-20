"""运行时管理：llama 子进程统一托管 + 日志捕获 + 生命周期（关浏览器=关 LLM）。

设计要点（逻辑推导，非硬编码拍脑袋）：
- 无窗口：pythonw 启动本进程，llama 用 subprocess.CREATE_NO_WINDOW，全程无控制台终端。
- 日志：llama stdout/stderr 经管道由专用线程持续读走（缓冲区满会死锁，必须 drain），
        写入环形缓冲 + 落盘文件；本进程 print/traceback 经 Tee 一并收录（pythonw 无 stderr，
        不重定向则错误彻底丢失，这正是历史上"日志 0 字节"的根因）。
- 生命周期：前端心跳 + 页面卸载 sendBeacon 双信号。
    * 页面关闭 → bye → 15s 宽限；宽限内收到新心跳 ⇒ 其实是刷新，取消关闭。
    * 心跳兜底 90s：覆盖 Chrome 后台标签页对 setInterval 的最坏节流（约 60s）+ 冗余，
      专门对付"浏览器被强杀、bye 发不出"的场景。
    * 只有收到过至少一次心跳才启用兜底超时，避免"服务起了但用户还没开浏览器"被误关。
"""
import os
import sys
import time
import ctypes
import threading
import subprocess
import urllib.request
import psutil
from collections import deque
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
LLAMA_DIR = BASE_DIR / "_runtime" / "llama"
# 2026-12-17 最终切割：零 Ollama 依赖。
# 项目顶层 _runtime/llama/llama-server.exe 是 clang22 版，加载 qwen4exp 堆损坏；
# 故把 Ollama 附带的 clang18 版（1.1.1-dev，能加载 qwen4exp + qwen3vl_merger 视觉头）
# 及其全套配套 DLL + cuda_v13 后端【完整拷贝】进项目子目录，从此不依赖 Ollama 安装。
QWEN4_DIR = LLAMA_DIR / "qwen4-clang18"
LLAMA_EXE = QWEN4_DIR / "llama-server.exe"
QWEN4_CUDA_DIR = QWEN4_DIR / "cuda_v13"   # qwen4 专属 CUDA（clang18 配套）
CUDA_DIR = LLAMA_DIR / "cuda_v13"          # 项目 clang22 槽位（gemma4/inkling2）沿用
# Ollama 后端（2026-12-16）：clang22 llama-server 在本机堆损坏，Qwen4 改走 Ollama 引擎。
# Ollama 可执行文件探测：当前用户默认安装目录优先，其次系统目录。
# exe 路径多候选自动探测，不写死——portable(E盘) / 默认安装(C盘) / PATH 都兼容。
OLLAMA_PORT = 11434
# Ollama 模型名：实测 `qwen4-35b`（裸连字符）被判 invalid model name，合法格式是 name:tag。
OLLAMA_MODEL = "qwen4:35b"
# CLI/服务通信：服务端监听 [::]:11434，CLI 默认 localhost 偶发连不上 → 显式 IPv4 端点。
OLLAMA_HOST = f"http://127.0.0.1:{OLLAMA_PORT}"
_OLLAMA_CANDIDATES = (
    Path.home() / "AppData" / "Local" / "Programs" / "Ollama" / "ollama.exe",
    Path(r"C:\Program Files\Ollama\ollama.exe"),
    Path("/usr/local/bin/ollama"),
)
OLLAMA_EXE = next((p for p in _OLLAMA_CANDIDATES if p.exists()), _OLLAMA_CANDIDATES[0])
OLLAMA_DIR = OLLAMA_EXE.parent
# 模型库目录：优先环境变量 OLLAMA_MODELS，否则用项目内默认目录。
OLLAMA_MODELS_DIR = Path(os.environ.get("OLLAMA_MODELS", r"./ollama_models"))

# ==================== 单主力模型（2026-12-16 全量切换） ====================
# 主模型：Inkling 2 Mini（Thinking Machines Lab，looped-transformer MoE 26.4B/3.4B 激活）。
# 下载根目录 AGENT_MODEL_DIR\inkling2mini\，严禁放 Ollama 目录（2026-12-16 被孤儿清理误删事故）。
# 用 Mainline_Support 版 GGUF（mainline llama.cpp 的 inkling2_loop 布局，PR #32694/#32704）。
# 完整性锚点（ModelScope 官方）：主 sha256=e64276656f072e9b2197a61723667cbdb71da66a716ffd966e572c21088f3cd3
#                              mmproj-F16 sha256=3bff75ffeb2d6e0371ba7bd42e30d26a7d98aea681fa44b03b5a20891cfa2c5f
# 视觉组件是独立 mmproj 文件，不在主 GGUF 内，必须一起加载。
MODEL = Path(r"AGENT_MODEL_DIR\inkling2mini\Inkling-2-Mini-UD-Q4_K_XL.gguf")
MMPROJ = Path(r"AGENT_MODEL_DIR\inkling2mini\mmproj-F16.gguf")

# ==================== 单主力模型 + 备用回退槽（2026-12-16 全量切换） ====================
# 默认 = inkling2mini（单主力）。gemma4 保留为备用回退槽（用户要"清理旧路径"＝不做默认，
# 但不物理删除槽位定义，否则失去随时切回能力）。用 LOCAL_AGENT_MODEL=gemma4 可临时回退。
# 显存账本（16G 卡 + 64G 内存，KV 默认不量化）：
#   inkling2 : 16.42G 模型 + 0.6G mmproj + ~0.9G KV(16k) ≈ 17.9G → 超 16G 约 1.9G。
#              2026-12-16 性能事故：tg 掉到 3.6 t/s，根因=多 slot(id 0/1/2)并发抢卡 + 32K 上下文
#              触发 32G 物理内存磁盘 Swap（用户实测内存仍 31.9GB 非 64GB）。
#              针对性修复：① -np 1 单槽独占（禁止多 slot 切分算力）② ctx 16k（已完成，KV 减半）
#              ③ ngl 17→20（单槽后显存腾出，多塞 3 层进 GPU，留 ~600MB 余量）。
#   qwen4    : 35B-A3B MoE + 20.5B Engram。真实分片(2026-12-16 gguf 库核)：
#              00001 主计算层 19.10GiB / 41 层 / 每层 ~0.466G（qwen4exp 架构,256 experts）；
#              00002 只有 1 个张量 per_layer_token_embd.weight（Engram 表 10.73GiB）→ -ot ...=CPU
#              钉进 64G 系统内存，**不占显存**（README 权威做法）。mmproj 0.84G。
#              显存账本：16G 卡可用 ~14G；KV 因 Gated DeltaNet 线性注意力(固定状态)远小于传统模型，
#              仅少量 QSA 层吃 KV，32K 下估 ~2G。ngl=26 → 26*0.466=12.1G + mmproj0.84 + KV2 ≈ 15G
#              贴顶；先取 ngl=24（11.2G）留 ~1.5G buffer，按启动日志再上调。
#              禁 -ngl 99（会把 Engram 表也塞显存必 OOM）；禁 -ctk/-ctv q8_0（实测反优化）。
#              需 b13361+(PR#33626) 才认 qwen4exp 架构。
# 注：--flash-attn on 会被 llama.cpp 自动降级（日志：Inkling looped/hybrid attention 后端不支持 FA），
#     强制 on 不等于真启用；实测以日志 resolve_fused_ops 行为准。
#   gemma4   : 12.66G + 1.11G + ~2.2G KV(32k) ≈ 16G → 边界，备用时若 OOM 降 ctx/ngl。
# 未采用 --cache-type-k/v q8_0：本项目 2026-12-15 实测 tg 从 ~9.7 掉到 ~5.3 t/s（见 _build_cmd 注释）；
#   2026-12-16 用户确认先跑默认 KV 基准，若 OOM 再按实测决定是否加。
# Inkling 架构：mainline llama.cpp 需 b12611+（PR #32694/#32704）；当前 commit 52f6e0247(11-25) 满足。
# 采样：官方 README 推荐 temp=1.0 / top-p=1.0 / top-k=0 / min-p=0，且需 --jinja 模板。
MODEL_SLOTS = {
    "inkling2mini": {
        "model": MODEL, "mmproj": MMPROJ, "alias": "inkling2mini",
        # 2026-12-16 20:40：64GB 内存到位（45GB×3 轮压测零翻转），ctx 16k→32k 享受大上下文。
        # 显存账本：单槽 -np1 下 16k 实测余 3231MiB；32k KV 约翻倍(+~0.9G)→余仍 ~2.3G，安全。
        "ctx": 32768, "n_gpu_layers": 20,
        # 单槽独占：实测多 slot(id 0/1/2) 并发抢卡致 tg=3.6；-np 1 禁止切分算力。
        "single_slot": True,
        # FA 强制 on（用户要求）；注意 llama.cpp 对 looped/hybrid attention 可能自动 disabled，实测看日志。
        "flash_attn": "on",
        # 推理格式走 auto（从 jinja 模板检测）：实测 none 会把 <|content_thinking|> 混进正文。
        # 不设 reasoning_format 键 → _build_cmd 不加 --reasoning-format，llama.cpp 用默认 auto。
        "reasoning": "auto",
        "jinja": True, "sampling": {"temp": 1.0, "top_p": 1.0, "top_k": 0, "min_p": 0.0},
    },
    "gemma4": {   # 备用回退槽：默认不启用；需要时用 LOCAL_AGENT_MODEL=gemma4
        "model": Path(r"AGENT_MODEL_DIR\gemma4\gemma-4-26B-A4B-it-UD-IQ4_XS.gguf"),
        "mmproj": Path(r"AGENT_MODEL_DIR\gemma4\mmproj-BF16.gguf"),
        "alias": "gemma4:26b", "ctx": 16384, "n_gpu_layers": 27,
        "reasoning_format": "deepseek", "jinja": False,
    },
    "qwen4-35b": {   # 2026-12-16 上线：35B-A3B MoE + Engram
        # 2026-12-17 收官：永久锁定 llama.cpp 直连（抛弃 Ollama 黑盒）。
        # 用 Ollama 自带的 clang18 llama-server（见 LLAMA_EXE）——项目 clang22 版加载 qwen4exp 堆损坏。
        "backend": "direct",
        # -m 只指向 00001 主计算层；00002(Engram 表) 同目录自动按 split header 拼接加载。
        "model": Path(r"AGENT_MODEL_DIR\qwen4-35b-a3b\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"),
        # 试挂 qwen4 原装视觉头（2026-12-17）：若 clang18 llama-server 已合并 qwen3vl_merger 算子，
        # 加载成功则省掉 gemma4 辅助视觉进程；若加载失败（未合并算子），_build_cmd 会回退不挂，
        # agent_core 视觉分流照常兜底。启动日志确认 "loaded multimodal model" 即成功。
        "mmproj": Path(r"AGENT_MODEL_DIR\qwen4-35b-a3b\Qwen4-35B-A3B-mmproj-F16.gguf"),
        # ctx 16K→32K（2026-12-17 用户拍板要大上下文）：
        # 旧注"32K→16K 杜绝冷加载撞墙"是 n_cpu_moe 优化【之前】的结论——当时 ngl=99 全层进 GPU。
        # 现状：n_cpu_moe=23 已把前 23 层专家钉内存 + -ctk/-ctv q8_0 KV 减半，冷加载实测余 ~3GB。
        # 32K 相对 16K 的 KV 增量（q8_0 + GQA 少 kv_head）远小于该余量；若重启 OOM，回退本行到 16384。
        "alias": "qwen4-35b", "ctx": 32768, "n_gpu_layers": 99,
        # 线程数：实测 8 线程(默认)~30t/s > 16 线程~26t/s（Raptor Lake 16逻辑核=8物理核，
        # 16 线程触发超线程上下文切换反优化），故不覆盖，用 llama.cpp 默认 8。
        "single_slot": True,
        "flash_attn": "on",
        "fit": False,   # qwen4exp 新架构：禁 --fit（避免探测失败 code=5，显式 ngl/ctx 已定）
        "jinja": True, "reasoning": "auto",
        # KV 8-bit 量化：注意力/KV Cache 省一半显存，换取更多层进 GPU（qwen4 线性注意力实测待验）。
        "cache_type_k": "q8_0", "cache_type_v": "q8_0",
        # 精准分层（2026-12-17 显存吃满优化）：
        # 旧版 -ot .ffn_.*_exps.=CPU 把【全部 41 层】专家钉内存→显存仅 6.8G/16G 闲置 9G。
        # 改用官方 --n-cpu-moe N：仅前 N 层专家留 CPU，后段层专家进 GPU 吃满显存。
        # 模型 41 层(blk.0~40)。实测校准：N=27(后14层进GPU)→显存12.3G、tg均37t/s；
        # 实际每层专家约0.39G(非日志样本估算的0.52G)。N=23(后18层)→预计13.8G，逼近目标
        # 14G 且留 2.2G 安全余量；溢出则升 N。改后需重启生效。
        "n_cpu_moe": 23,
        "override_tensors": ["per_layer_token_embd=CPU"],  # 10.73G Engram 表仍钉内存
        # 不设 sampling：Qwen4 chat template 自带官方推荐采样，避免硬编码拍脑袋。
    },
}
# 2026-12-16 20:20 临时回退：b13361 加载 qwen4exp 触发 0xC0000374 堆损坏（已知 bug），
# Qwen4 槽位保留但默认回 inkling2mini，保证工作台随时可用；b13088 验证通过后再切回。
# 2026-12-16 21:45：Ollama 路线打通（qwen4:35b 已本地注册并推理成功），切默认主力。
# 旧内核 llama.cpp 处理 inkling 仍可用，如需回退设 LOCAL_AGENT_MODEL=inkling2mini。
DEFAULT_SLOT = "qwen4-35b"
ACTIVE_SLOT = os.environ.get("LOCAL_AGENT_MODEL", DEFAULT_SLOT)
if ACTIVE_SLOT not in MODEL_SLOTS:
    ACTIVE_SLOT = DEFAULT_SLOT   # 未知槽位回落单主力，避免拼写错误导致服务起不来
# 桥接 agent_core：它先于本模块导入，需从环境变量读到最终槽位，避免两份默认值漂移。
os.environ["LOCAL_AGENT_MODEL"] = ACTIVE_SLOT


def active_slot() -> dict:
    """返回当前生效的槽位配置（供 /api/status 展示，便于实测时确认用的是哪个模型）。"""
    return MODEL_SLOTS[ACTIVE_SLOT]

LLAMA_PORT = 8085
WEB_PORT = 8765
LLAMA_HEALTH = f"http://127.0.0.1:{LLAMA_PORT}/health"
WEB_STATUS = f"http://127.0.0.1:{WEB_PORT}/api/status"

# ==================== 日志环形缓冲 ====================
LOG_RING = deque(maxlen=3000)          # 约覆盖最近 3000 行，内存有界
LOG_FILE = BASE_DIR / "runtime.log"    # 落盘文件（替代失效的 start > log）
_log_seq = 0
_log_lock = threading.Lock()


def log(source: str, msg):
    """统一日志入口：环形缓冲 + 落盘。source ∈ web/llama/runtime。"""
    global _log_seq
    text = str(msg).rstrip()
    if not text:
        return
    line = f"[{time.strftime('%H:%M:%S')}][{source}] {text}"
    with _log_lock:
        _log_seq += 1
        LOG_RING.append((_log_seq, line))
    try:
        with open(LOG_FILE, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except Exception:
        pass


def get_logs(since: int = 0) -> dict:
    """返回 since 之后的新日志 + 当前最新序号（前端轮询用）。"""
    with _log_lock:
        items = [(n, line) for n, line in LOG_RING if n > since]
        return {"logs": [line for _, line in items], "seq": _log_seq}


class _Tee:
    """把 print/traceback 同时写回原流（若存在）、日志文件、环形缓冲。
    pythonw 下 sys.stdout/stderr 可能为 None，必须容忍。"""

    def __init__(self, *streams):
        self.streams = [s for s in streams if s is not None]
        self._buf = ""

    def write(self, s):
        if not s:
            return
        for st in self.streams:
            try:
                st.write(s)
                st.flush()
            except Exception:
                pass
        self._buf += s
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            if line.strip():
                log("web", line)

    def flush(self):
        for st in self.streams:
            try:
                st.flush()
            except Exception:
                pass

    def isatty(self):
        return False


def redirect_streams():
    """必须在任何业务代码 print 之前调用，否则 pythonw 下错误彻底丢失。"""
    try:
        sys.stdout = _Tee(getattr(sys, "__stdout__", None), sys.stdout)
        sys.stderr = _Tee(getattr(sys, "__stderr__", None), sys.stderr)
    except Exception:
        pass


# ==================== llama 子进程 ====================
_proc = None
_proc_lock = threading.Lock()


def _build_cmd() -> list:
    """启动参数与旧 bat 逐项一致，避免迁移引入行为差异。

    2026-12-15 实测记录（三项显存优化均已在真机验证为反效果，故全部回退）：
    - 去掉 --n-gpu-layers 99 让 --fit 自动分层 → Gemma4Assistant 架构下 fit 探测失败
      （failed to initialize context: requires ctx_other），llama 秒退 code=5，工作台起不来。
    - --cache-type-k/v q8_0 → KV 反量化开销大于省显存收益，同条件 tg 从 ~9.7 掉到 ~5.3 t/s。
    - --parallel 1 → kv_unified 本就是 4 槽共用单池，改单槽不省 KV；仅能修状态恢复失败，
      但代价是失去多槽，收益不抵风险。
    结论：该机器 16GB 卡 + Gemma4Assistant 架构下，原参数是实测最优，勿再照抄通用教程。

    2026-12-16 分案处理（不推翻上面 Gemma4 结论）：
    Inkling 槽位实测多 slot(id 0/1/2) 并发抢卡，tg 掉到 3.6；且 32K 上下文触发 32G 内存 Swap。
    故仅 Inkling 槽位启用 single_slot(-np 1) + ctx 16k + ngl 提层；Gemma4 备用槽保持原参数。
    """
    slot = active_slot()
    cmd = [
        str(LLAMA_EXE),
        "--model", str(slot["model"]),
        # mmproj 可选：gemma4/inkling2 槽位挂视觉头；qwen4 纯文本不挂（见槽位注释）。
        * (["--mmproj", str(slot["mmproj"])] if slot.get("mmproj") else []),
        # 正式配置：无 draft。原 c4-targeted 的 MTP 草稿头与 IQ4_XS 官方原版权重异源，
        # 接受率从 ~66% 崩到 ~4.6%，白占显存还倒拖慢，故不启用推测解码。
        "--alias", slot["alias"], "--ctx-size", str(slot["ctx"]),
        "--port", str(LLAMA_PORT), "--host", "127.0.0.1",
        # -ngl 显式层数：Gemma4 30 层留 3 层、Inkling 24 层留 4 层 offload 到内存。
        # 注意：仍是显式层数，--fit on 见 n_gpu_layers 已设定即 abort，不会触发"去掉 ngl → code=5"老坑。
        "--flash-attn", slot.get("flash_attn", "auto"),
        "--fit", "on" if slot.get("fit", True) else "off",
        "--n-gpu-layers", str(slot["n_gpu_layers"]),
    ]
    # KV 8-bit 量化（2026-12-17 qwen4 满血调优）：-ctk/-ctv q8_0 省一半 KV 显存。
    # 注意：Gemma4 传统 attention 实测反优化（tg 9.7→5.3），故只对显式声明的槽位生效。
    if slot.get("cache_type_k"):
        cmd += ["-ctk", slot["cache_type_k"], "-ctv", slot.get("cache_type_v", slot["cache_type_k"])]
    # MoE 专家分层（2026-12-17 吃满显存）：前 N 层专家留 CPU，其余进 GPU。
    # 与 -ot .ffn_.*_exps.=CPU 互斥（后者会把全部层钉回 CPU），故槽位二选一。
    if slot.get("n_cpu_moe"):
        cmd += ["--n-cpu-moe", str(slot["n_cpu_moe"])]
    # CPU 推理线程数：MoE 专家钉 CPU 后瓶颈在 CPU 侧，槽位显式声明才覆盖默认 8 线程。
    if slot.get("threads"):
        cmd += ["--threads", str(slot["threads"])]
    # 单槽独占（-np 1）：Inkling/Qwen4 槽位启用（实测多 slot 并发抢卡致 tg 3.6）。
    if slot.get("single_slot"):
        cmd += ["--parallel", "1"]
    # 张量设备覆写（-ot）：多条规则必须【逗号分隔在单条 -ot】里传！
    # 2026-12-17 实测铁证：分多次传 -ot 会报 "DEPRECATED: argument '-ot' specified multiple
    # times, only last value will be used"，导致 .ffn_.*_exps.=CPU 被静默丢弃、专家权重全压 GPU。
    ots = slot.get("override_tensors", [])
    if ots:
        cmd += ["-ot", ",".join(ots)]
    # 推理格式：只在槽位显式声明时加 --reasoning-format（Gemma4=deepseek）；
    # Inkling 不声明 → llama.cpp 用 auto（实测 none 会把 <|content_thinking|> 混进正文）。
    if slot.get("reasoning_format"):
        cmd += ["--reasoning-format", slot["reasoning_format"]]
    cmd += ["--reasoning", slot.get("reasoning", "on")]
    # Inkling 官方要求 jinja 模板 + 无截断采样（temp=1/top-p=1/top-k=0/min-p=0）
    if slot.get("jinja"):
        cmd.append("--jinja")
    s = slot.get("sampling") or {}
    if s:
        cmd += ["--temp", str(s["temp"]), "--top-p", str(s["top_p"]),
                "--top-k", str(s["top_k"]), "--min-p", str(s["min_p"])]
    return cmd


def _drain(pipe):
    """持续读走管道，防止缓冲区满导致子进程阻塞；进度条 \r 可能形成超长行，截断。"""
    try:
        for raw in pipe:
            line = raw.rstrip()
            if len(line) > 300:
                line = line[:300] + "…"
            if line:
                log("llama", line)
    except Exception as e:
        log("runtime", f"日志读取异常: {type(e).__name__}: {e}")


def _stale_llama_pids() -> list[tuple[int, float]]:
    """找出占用本项目推理端口、但不是本进程托管的 llama-server。

    根因背景（2026-12-18 内存拉爆）：web_server 被强杀/看门狗自杀时不会走 shutdown()，
    它 spawn 的 llama-server 变成孤儿并继续占住 8085 端口；llama.cpp 的 SO_REUSEADDR
    允许后来者重复 bind 同一端口，于是每次重启 Web 都多留一个 ~21GiB 的模型进程。
    判据必须来自「同名 exe + 同端口」，不能靠进程年龄或硬编码阈值——端口冲突说明
    同一逻辑槽位只能有一个 owner，非本进程 owner 即为残留。
    """
    keep = {os.getpid()}
    p = _proc
    if p is not None and p.poll() is None:
        keep.add(p.pid)
    stale: list[tuple[int, float]] = []
    try:
        for proc in psutil.process_iter(["pid", "name", "cmdline"]):
            try:
                info = proc.info
                pid = info.get("pid")
                if not pid or pid in keep:
                    continue
                if (info.get("name") or "").lower() != "llama-server.exe":
                    continue
                cmd = " ".join(str(x) for x in (info.get("cmdline") or []))
                if not (f"--port {LLAMA_PORT}" in cmd or f"--port={LLAMA_PORT}" in cmd):
                    continue
                try:
                    rss = proc.memory_info().rss
                except Exception:
                    rss = 0
                stale.append((pid, float(rss)))
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
    except Exception as e:
        log("runtime", f"扫描残留 llama 失败: {type(e).__name__}: {e}")
    return sorted(stale)


def _kill_stale_llama_servers() -> None:
    """启动前清掉残留实例，保证 8085 端口与 16G 显存上只有一个模型 owner。"""
    for pid, rss in _stale_llama_pids():
        log("runtime", f"单实例守卫：终止残留 llama-server PID={pid} RSS={rss / 2**30:.1f}GiB")
        try:
            proc = psutil.Process(pid)
            proc.terminate()
            try:
                proc.wait(timeout=8)
            except psutil.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
        except psutil.NoSuchProcess:
            pass
        except Exception as e:
            log("runtime", f"终止残留 llama PID={pid} 失败: {type(e).__name__}: {e}")


def start_llama() -> bool:
    """幂等启动：已就绪则不重复拉起。Qwen4 槽位走 Ollama serve，其余走 llama-server。"""
    global _proc
    with _proc_lock:
        _kill_stale_llama_servers()
        if _proc is not None and _proc.poll() is None:
            log("runtime", "推理服务已在运行，跳过启动")
            return True
        slot = active_slot()
        is_ollama = slot.get("backend") == "ollama"
        # 2026-12-17：env 继承 os.environ（勿用白名单——实测白名单导致冷加载 47.7s 反优化）。
        # 只剔除两个对 llama-server 明确有害的变量；真正的重启竞态由外部 worker 进程规避（见 restart-llm API）。
        env = os.environ.copy()
        env.pop("OLLAMA_HOST", None)
        env.pop("CUDA_VISIBLE_DEVICES", None)
        create_no_window = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
        try:
            if is_ollama:
                # Ollama 引擎：serve 常驻，模型由 ollama create qwen4-35b 预注册（Modelfile）。
                if not OLLAMA_EXE.exists():
                    log("runtime", f"找不到 ollama.exe: {OLLAMA_EXE}")
                    return False
                env["OLLAMA_MODELS"] = str(OLLAMA_MODELS_DIR)  # 模型库目录（可由 OLLAMA_MODELS 覆盖）
                env["OLLAMA_HOST"] = OLLAMA_HOST
                # 2026-12-16 21:56 性能调优：qwen4:35b 实测 95%CPU/5%GPU、显存仅用3.5G/16G，
                # 31GB 模型几乎全在内存跑 → 7.18 t/s。注入三项让更多层进 4070Ti 16G：
                #   FLASH_ATTENTION=1   省 KV 显存、加速注意力（变量名已查 Ollama 官方 FAQ 确认）
                #   KV_CACHE_TYPE=q8_0  KV 减半省显存换更多 GPU 层（⚠️本项目 llama.cpp 直连实测反优化，
                #                       但 Ollama 引擎版本不同，实测对比后决定保留与否）
                #   NUM_PARALLEL=1      单槽独占，避免 KV 池被多 slot 切分（同时确保思考/响应干脆）
                env["OLLAMA_FLASH_ATTENTION"] = os.environ.get("OLLAMA_FLASH_ATTENTION", "1")
                env["OLLAMA_KV_CACHE_TYPE"] = os.environ.get("OLLAMA_KV_CACHE_TYPE", "q8_0")
                env["OLLAMA_NUM_PARALLEL"] = os.environ.get("OLLAMA_NUM_PARALLEL", "1")
                cmd = [str(OLLAMA_EXE), "serve"]
                cwd = str(OLLAMA_DIR)
            else:
                if not LLAMA_EXE.exists():
                    log("runtime", f"找不到 llama-server.exe: {LLAMA_EXE}")
                    return False
                # 2026-12-17 修复：无条件注入 CUDA 后端路径。
                # 曾按 exe 路径含 "Ollama" 跳过注入，导致 qwen4 直连报 "no usable GPU found,
                # --gpu-layers ignored"，全 CPU 跑 11 t/s（实测铁证）。
                # qwen4 用项目内 clang18 副本专属 cuda_v13；其他槽位沿用项目 clang22 cuda_v13。
                _cuda = QWEN4_CUDA_DIR if active_slot().get("backend") == "direct" and "qwen4" in slot["alias"] else CUDA_DIR
                env["PATH"] = str(_cuda) + os.pathsep + str(_cuda.parent) + os.pathsep + env.get("PATH", "")
                env["GGML_BACKEND_PATH"] = str(_cuda / "ggml-cuda.dll")
                env["LLAMA_ARG_CHECKPOINT_MIN_SPACING_NT"] = "512"
                env["LLAMA_ARG_CTX_CHECKPOINTS"] = "64"
                cmd = _build_cmd()
                cwd = str(BASE_DIR)
            _proc = subprocess.Popen(
                cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, bufsize=1, creationflags=create_no_window, cwd=cwd,
            )
            threading.Thread(target=_drain, args=(_proc.stdout,), daemon=True, name="llama-log").start()
            log("runtime", f"{'Ollama' if is_ollama else 'llama'} 已启动 PID={_proc.pid}，等待模型加载…")
            return True
        except Exception as e:
            log("runtime", f"推理服务启动失败: {type(e).__name__}: {e}")
            return False


def llama_alive() -> bool:
    p = _proc
    if p is None or p.poll() is not None:
        return False
    # 按槽位后端选择健康端点：Ollama 无 /health，用 /api/tags（列出已注册模型）。
    if active_slot().get("backend") == "ollama":
        health = f"http://127.0.0.1:{OLLAMA_PORT}/api/tags"
    else:
        health = LLAMA_HEALTH
    try:
        with urllib.request.urlopen(health, timeout=2) as r:
            return r.status == 200
    except Exception:
        return False


LLAMA_READY_TIMEOUT = 180   # llama 冷加载预算（IQ4_XS 实测 ~20s，留 9x 余量覆盖 WDDM 抖动）


def wait_llama_ready(timeout: int = LLAMA_READY_TIMEOUT) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout:
        if llama_alive():
            log("runtime", f"llama ready in {time.time() - t0:.1f}s")
            return True
        if _proc is not None and _proc.poll() is not None:
            log("runtime", f"llama 进程提前退出 code={_proc.returncode}")
            return False
        time.sleep(1)
    log("runtime", f"llama 在 {timeout}s 内未就绪")
    return False


# ==================== 生命周期：心跳 + 宽限 + watchdog ====================
BYE_GRACE = 15      # 用户选定：页面关闭后 15 秒宽限；期内新心跳 ⇒ 是刷新，取消关闭
HB_TIMEOUT = 90     # 兜底：覆盖 Chrome 后台标签页最坏节流(~60s)+冗余，防强杀浏览器时 bye 发不出

_boot_time = time.time()
_last_hb = _boot_time
_bye_at = None
_ever_hb = False
_shutting_down = False
_server = None
_life_lock = threading.Lock()
# 当前活跃页面实例 id：刷新会产生新 id，旧页面迟到的 bye 与之不符 → 忽略，避免刷新误关后台
_active_page_id: str | None = None

# 就绪门禁：uvicorn 先监听、浏览器先打开后，embedding 预热和 llama 加载在后台进行。
# 两者都完成前，前端状态灯显示"模型加载中"、发送按钮禁用，避免首条消息卡在冷启动。
_embed_ready = False
_embed_lock = threading.Lock()


def mark_embed_ready():
    global _embed_ready
    with _embed_lock:
        _embed_ready = True
    log("runtime", "embedding 预热完成，就绪门禁已放开")


def is_embed_ready() -> bool:
    with _embed_lock:
        return _embed_ready


def set_server(server):
    global _server
    _server = server


def heartbeat(page_id: str | None = None):
    """前端定时心跳。关键：收到当前页面的心跳即确认该页面仍开着，并取消 pending 的 bye。
    page_id 用于区分页面实例：刷新后新页面带新 id 发心跳，旧页面迟到的 bye 会被 bye() 忽略。"""
    global _last_hb, _bye_at, _ever_hb, _active_page_id
    with _life_lock:
        _last_hb = time.time()
        _ever_hb = True
        if page_id:
            _active_page_id = page_id
        _bye_at = None   # 活跃心跳 = 有页面活着，取消任何待执行的关闭


def bye(page_id: str | None = None):
    """页面卸载信号（sendBeacon）。不立即关闭，进入宽限期。
    刷新保护：若 bye 来自非当前活跃页面（旧实例迟到的信号），直接忽略——
    因为新页面已发心跳接管，此时关闭会误杀后台。真正关闭时没有新心跳，page_id 仍匹配，照常进入宽限。"""
    global _bye_at
    with _life_lock:
        if _shutting_down:
            return
        if page_id and _active_page_id and page_id != _active_page_id:
            log("runtime", f"忽略旧页面 bye（当前实例 {_active_page_id[:8]}，收到 {page_id[:8]}）——系刷新，不关后台")
            return
        _bye_at = time.time()


def get_life() -> dict:
    with _life_lock:
        return {
            "shutting_down": _shutting_down,
            "bye_pending": _bye_at is not None,
            "bye_grace": BYE_GRACE,
            "hb_timeout": HB_TIMEOUT,
            "last_hb_ago": round(time.time() - _last_hb, 1),
            "ever_hb": _ever_hb,
            "active_page_id": _active_page_id,
            "uptime": round(time.time() - _boot_time, 1),
            "llama_alive": llama_alive(),
            "llama_pid": _proc.pid if (_proc is not None and _proc.poll() is None) else None,
            "embed_ready": _embed_ready,
            # ready = 首条消息可安全发出：llama 已就绪且 embedding 已预热
            "ready": (_embed_ready and llama_alive() and not _shutting_down),
        }


def shutdown(reason: str = "manual"):
    """优雅关闭：先终止 llama 子进程，再停 uvicorn。幂等。"""
    global _shutting_down
    with _life_lock:
        if _shutting_down:
            return
        _shutting_down = True
    log("runtime", f"开始关闭（原因: {reason}）")
    p = _proc
    if p is not None and p.poll() is None:
        try:
            p.terminate()
            try:
                p.wait(timeout=8)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait(timeout=5)
            log("runtime", "llama 子进程已终止")
        except Exception as e:
            log("runtime", f"终止 llama 异常: {type(e).__name__}: {e}")
    s = _server
    if s is not None:
        s.should_exit = True
    else:
        # watchdog 线程内触发、尚无 server 引用时的兜底自退
        threading.Timer(1.5, lambda: os._exit(0)).start()


def restart_llm() -> bool:
    """重启推理服务（Web 仍活、LLM 子进程崩溃/被手动关掉后的自愈入口）。

    关键：shutdown() 把 _shutting_down 置为 True 且 ready 计算含 `not _shutting_down`，
    所以必须先重置该标志，否则即便 LLM 重新起来，ready 永远 False、发送门禁不放开。
    仅在 Web 服务仍在监听时可达（前端能发请求）；Web 全 DOWN 时前端无法调用本接口。
    """
    global _shutting_down, _embed_ready
    with _life_lock:
        _shutting_down = False
        _bye_at = None
    log("runtime", "restart_llm: 已重置关闭标志，重新拉起推理服务")
    ok = start_llama()
    if not ok:
        log("runtime", "restart_llm: start_llama 返回 False")
        return False
    if not wait_llama_ready(timeout=LLAMA_READY_TIMEOUT):
        log("runtime", "restart_llm: 等待就绪超时")
        return False
    # embedding 若已预热过无需重来；未预热则同步补上（与 __main__ 后台链同口径）。
    if not _embed_ready:
        try:
            import agent_core as _ac
            t0 = __import__("time").time()
            if _ac._get_embed_model() is not None:
                _ac._get_block_vectors(_ac.load_summary_blocks())
            mark_embed_ready()
            log("runtime", f"restart_llm: embedding 预热完成 {__import__('time').time()-t0:.1f}s")
        except Exception as e:
            log("runtime", f"restart_llm: embedding 预热失败（降级关键词检索）: {type(e).__name__}: {e}")
            mark_embed_ready()   # 不因 embedding 失败阻塞对话
    log("runtime", "restart_llm: 完成，ready 已恢复")
    return True


def restart_llm_full() -> bool:
    """2026-12-17 顶栏「重启 LLM」专用：优雅终止当前 llama 子进程后重新拉起，
    【保留 Web 服务】——前端全程存活，可持续显示进度/Toast。
    与 restart_llm() 区别：后者只重置标志+起进程，若旧进程还活着 start_llama 会跳过（无效）；
    本函数显式先停旧进程，实现真正的"重启"。shutdown() 会连 Web 一起关，故不复用它。
    """
    global _shutting_down, _bye_at
    # 1) 先终止旧 llama 子进程（仅进程，不碰 _server / should_exit）
    p = _proc
    if p is not None and p.poll() is None:
        log("runtime", "restart_llm_full: 终止旧 llama 子进程")
        try:
            p.terminate()
            try:
                p.wait(timeout=8)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait(timeout=5)
        except Exception as e:
            log("runtime", f"restart_llm_full: 终止异常 {type(e).__name__}: {e}")
    # 2) 最小缓冲（端口/显存轮询实测无效，code=5 与资源释放无关，已撤销）
    time.sleep(2)
    # 3) 重置关闭标志（ready 计算含 not _shutting_down）
    with _life_lock:
        _shutting_down = False
        _bye_at = None
    return restart_llm()


def watchdog_loop():
    log("runtime", f"生命周期看门狗启动: bye宽限={BYE_GRACE}s, 心跳兜底={HB_TIMEOUT}s")
    while True:
        time.sleep(2)
        with _life_lock:
            if _shutting_down:
                return
            now = time.time()
            trigger = None
            if _bye_at is not None and now - _bye_at >= BYE_GRACE:
                trigger = f"页面关闭超过 {BYE_GRACE}s 无新心跳"
            elif _ever_hb and _bye_at is None and now - _last_hb > HB_TIMEOUT:
                trigger = f"心跳丢失超过 {HB_TIMEOUT}s"
        if trigger:
            log("runtime", f"触发自动关闭：{trigger}")
            shutdown(reason=trigger)
            return


# ==================== 浏览器 ====================
def open_browser_when_ready(timeout: int | None = None):
    """web 与 llama 都就绪后才打开 Chrome --app 窗口；由独立线程调用，不阻塞 uvicorn。

    2026-12-15 时序修复：旧逻辑只等 web 监听（~1s）就开浏览器，此时 llama 仍在加载，
    浏览器抢先初始化 CUDA context，导致 llama 的 --fit on 探测失败、code=5 秒退
    （日志实证：12:03:14 开浏览器 → 12:03:15 llama code=5）。改为等 llama_alive() 为真
    再开，让 llama 先占住干净 CUDA context。超时沿用 wait_llama_ready 的 180s 口径，
    由加载预算推导而非拍脑袋。llama 若提前退出则放弃开浏览器，不再干等。
    """
    # 2026-12-16：桌面壳模式（pywebview）自带 WebView 窗口，不要再弹浏览器窗口。
    # desktop_app.py 拉起本服务时注入 LOCAL_AGENT_NO_BROWSER=1；直接 python web_server.py
    # 启动时无此变量 → 行为不变，仍弹 Chrome --app 窗口。单一真源，默认行为零改动。
    if os.environ.get("LOCAL_AGENT_NO_BROWSER") == "1":
        log("runtime", "LOCAL_AGENT_NO_BROWSER=1，跳过自动打开浏览器（桌面壳模式）")
        return
    if timeout is None:
        timeout = LLAMA_READY_TIMEOUT   # 与 wait_llama_ready 同一口径
    t0 = time.time()
    while time.time() - t0 < timeout:
        p = _proc
        if p is not None and p.poll() is not None:
            log("runtime", f"llama 已退出(code={p.returncode})，跳过自动打开浏览器")
            return
        web_ok = False
        try:
            with urllib.request.urlopen(WEB_STATUS, timeout=2) as r:
                web_ok = (r.status == 200)
        except Exception:
            pass
        if web_ok and llama_alive():
            break
        time.sleep(1)
    else:
        log("runtime", "web/llama 未在超时内就绪，跳过自动打开浏览器")
        return
    exe = None
    for cand in (
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        os.path.expandvars(r"%LOCALAPPDATA%\Google\Chrome\Application\chrome.exe"),
    ):
        if os.path.exists(cand):
            exe = cand
            break
    target = f"http://127.0.0.1:{WEB_PORT}/"
    try:
        if exe:
            subprocess.Popen([exe, "--app=" + target, "--window-size=1280,820"])
        else:
            import webbrowser
            webbrowser.open(target)
        log("runtime", f"已打开浏览器: {target}")
    except Exception as e:
        log("runtime", f"打开浏览器失败: {type(e).__name__}: {e}")


# ==================== 跨进程单例（命名互斥体）====================
# 为什么不用端口检测做单例：端口要等 uvicorn 绑定才 LISTENING，而启动后到绑定之间
# 有 1~3s 窗口，此时重复双击会穿透端口检测、拉起第二个 pythonw → 两个 llama 抢 GPU。
# 命名互斥体由内核持有，进程一启动即可检测，且进程退出自动释放，无窗口期。
_INSTANCE_MUTEX = None
_MUTEX_NAME = r"Local\LocalAgentWorkbench_8765_Singleton"


def acquire_instance_lock() -> bool:
    """返回 True=拿到锁（本进程可继续启动）；False=已有实例在运行（本进程应立即退出）。
    句柄必须由全局变量持有，否则对象被 GC 回收会释放锁。"""
    global _INSTANCE_MUTEX
    try:
        kernel32 = ctypes.windll.kernel32
        kernel32.CreateMutexW.argtypes = [ctypes.c_void_p, ctypes.c_bool, ctypes.c_wchar_p]
        kernel32.CreateMutexW.restype = ctypes.c_void_p
        _INSTANCE_MUTEX = kernel32.CreateMutexW(None, True, _MUTEX_NAME)
        # ERROR_ALREADY_EXISTS = 183：互斥体已被另一进程持有
        if kernel32.GetLastError() == 183:
            return False
        return True
    except Exception as e:
        # 单例锁失败不应阻断启动（宁可极小概率重复，也不能让程序起不来）
        log("runtime", f"单例锁检测异常（放行启动）: {type(e).__name__}: {e}")
        return True