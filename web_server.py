import base64
import sys
import time
import threading
import uuid
import tkinter as tk
from tkinter import filedialog
from pathlib import Path
from fastapi import FastAPI
import json
import subprocess
from fastapi.responses import HTMLResponse, FileResponse, StreamingResponse, JSONResponse
from pydantic import BaseModel
import uvicorn

from agent_core import (
    AgentSession, BASE_DIR, PROFILE_FILE, PROFILE_BACKUP_FILE,
    MODEL_NAME, NUM_CTX, PROFILE_CHAR_LIMIT, TEMP_IMG_DIR,
    get_capabilities_catalog, DIRECT_BASE_URL, GenerationCancel, native_chat,
    _get_embed_model, _get_block_vectors, load_summary_blocks,
)

import runtime_manager as _rt
import terminal_manager as _term
import agent_core as _agent_core

# pythonw 无控制台：必须在任何 print/异常之前把输出收进日志，否则错误彻底丢失
_rt.redirect_streams()
_rt.log("web", "web_server 启动，日志系统已就绪")


def _shell_mirror_hook(ev: dict):
    """把 agent_core 的 shell 执行事件桥接到终端镜像会话。
    kind=create 创建会话回传 sid；其余按 sid 写入带 ANSI 的输出行。"""
    kind = ev.get("kind")
    if kind == "create":
        cmd = (ev.get("command") or "").strip()
        label = ("LLM: " + cmd[:42] + ("…" if len(cmd) > 42 else "")) if cmd else "LLM 命令"
        return _term.create_mirror(label=label)
    sid = ev.get("sid")
    if not sid:
        return None
    if kind == "start":
        _term.emit_mirror(sid, "\x1b[36m$ " + (ev.get("command") or "") + "\x1b[0m\r\n")
    elif kind == "line":
        text = ev.get("text") or ""
        _term.emit_mirror(sid, text if text.endswith("\n") else text + "\r\n")
    elif kind == "end":
        tail = ev.get("text") or ""
        rc = ev.get("rc")
        timed = ev.get("timed_out")
        mark = "\x1b[31m■ 已终止\x1b[0m" if timed else ("\x1b[32m■ 完成\x1b[0m" if rc in (0, None) else f"\x1b[31m■ 退出码 {rc}\x1b[0m")
        _term.emit_mirror(sid, "\r\n" + mark + tail + "\r\n")
    elif kind == "error":
        _term.emit_mirror(sid, "\x1b[31m" + (ev.get("text") or "") + "\x1b[0m\r\n")
    return None


_agent_core.set_shell_mirror_hook(_shell_mirror_hook)

app = FastAPI()

# 当前在跑的生成任务：job_id -> 取消令牌。前端“停止”只停对应任务，不动队列里其他消息。
_active_jobs: dict[str, GenerationCancel] = {}
_active_jobs_lock = threading.Lock()

# ---- job 事件流：落盘 + 断点重放（2026-12-17 方案A）----
# 设计：emit 双写（① 推给当前连接队列 ② 追加到 job 事件文件 JSONL）；
# 刷新后新连接调 /api/job/events 拿历史事件重放，再调 /api/job/subscribe?after_seq=N
# 补发 gap 并续订阅实时增量——不依赖旧连接，无丢事件。
import queue as _queue
_JOB_EVENTS_DIR = BASE_DIR / ".job_events"
_JOB_TTL_SEC = 3600          # 完成后事件文件保留 1 小时（供刷新重放），超时清理
_JOB_SUBSCRIBERS: dict[str, set] = {}   # job_id -> 订阅队列集合（支持刷新后新连接接管）
_JOB_SUB_LOCK = threading.Lock()
_JOB_SEQ: dict[str, int] = {}           # job_id -> 当前事件序号（线程内递增，无锁因单 drive 线程写）
_JOB_SENTINEL = object()                # 全局唯一终止哨兵：drive 广播与 subscribe 判断必须用同一对象，否则 is 判断失效


def _job_file(job_id: str) -> Path:
    return _JOB_EVENTS_DIR / f"{job_id}.jsonl"


def _job_append(job_id: str, event: dict) -> None:
    """落盘单条事件（带序号 seq，用于新连接 gap 补发）。失败不影响主流程。"""
    try:
        _JOB_EVENTS_DIR.mkdir(parents=True, exist_ok=True)
        seq = _JOB_SEQ.get(job_id, 0) + 1
        _JOB_SEQ[job_id] = seq
        rec = dict(event); rec["_seq"] = seq; rec["_ts"] = time.time()
        with _job_file(job_id).open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    except Exception as e:
        _rt.log("web", f"[job-events] 落盘失败 job={job_id}: {type(e).__name__}: {e}")


def _job_publish(job_id: str, event: dict) -> None:
    """emit 核心：落盘 + 推给该 job 的所有订阅队列（含刷新后新连接）。"""
    _job_append(job_id, event)
    with _JOB_SUB_LOCK:
        subs = list(_JOB_SUBSCRIBERS.get(job_id, ()))
    for q in subs:
        try:
            q.put(event)
        except Exception:
            pass


def _job_cleanup_expired() -> int:
    """清理过期 job 事件文件：完成(文件末尾有 _terminal 事件)且超过 TTL，或文件 mtime 超 TTL×2。
    启动与每次新 job 创建时调用，避免临时文件无限堆积。"""
    n = 0
    try:
        if not _JOB_EVENTS_DIR.exists():
            return 0
        now = time.time()
        for p in _JOB_EVENTS_DIR.glob("*.jsonl"):
            try:
                age = now - p.stat().st_mtime
                terminal = False
                # 读末尾一行判断是否已终态（done/stopped/error/action_required 都算流结束）
                with p.open("r", encoding="utf-8") as f:
                    tail = f.readlines()[-1:]  # 小文件，可接受
                if tail:
                    last = json.loads(tail[0])
                    terminal = last.get("type") in ("done", "stopped", "error", "action_required", "loop_guard")
                if age > _JOB_TTL_SEC and terminal:
                    p.unlink(); n += 1
                elif age > _JOB_TTL_SEC * 3:   # 防僵尸：无终态也强制清理（如进程崩溃残留）
                    p.unlink(); n += 1
            except Exception:
                continue
    except Exception:
        pass
    return n


_job_cleanup_expired()   # 启动即清理上次崩溃/过期残留


def _is_busy() -> bool:
    """会话切换/删除的前置守卫：有正在生成的任务时拒绝，避免上下文串台。"""
    with _active_jobs_lock:
        return bool(_active_jobs)


# 多会话管理器：session -> manager.current（同一 active_id 内恒为同一实例，内存态不丢）。
# AgentSession 的长期记忆仍来自 get_system_prompt()（现有账本），新会话自动继承，无双真相源。
from session_manager import SessionManager, SESSIONS_DIR, _safe_id
manager = SessionManager(busy_check=_is_busy)


class ChatRequest(BaseModel):
    message: str = ""
    images_base64: list[str] = []
    image_paths: list[str] = []      # 选中的本地图片文件：后端读成图喂给主对话（不靠模型主动调工具）
    deep_think: bool | None = None  # None=自动分级；True/False=前端强制覆盖
    show_think: bool = True          # True=开启原生 thinking 并回传思考过程；False=关闭
    job_id: str | None = None        # 前端消息队列 id，用于定向停止
    queued_tasks: list[str] = []     # 前端待办队列文本（不含执行中项），供模型对比"补全 vs 放行队列"收益


# 本地文件能当作图片喂给主对话的扩展名；含中文/全角逗号的文件名直接按原样处理
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".gif", ".webp", ".bmp"}


def _load_image_b64(path_str: str) -> str | None:
    """把本地图片读成 JPEG base64（缩到 1280、质量 85），失败返回 None 并写日志。
    路径可能含中文、空格、全角逗号——统一用 Path 原样打开，不做任何字符清洗。"""
    try:
        from PIL import Image
        import io
        target = Path(path_str).expanduser()
        if not target.is_file() or target.suffix.lower() not in IMAGE_EXTS:
            return None
        with Image.open(target) as img:
            img = img.convert("RGB")
            img.thumbnail((1280, 1280))
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=85)
        return base64.b64encode(buf.getvalue()).decode("utf-8")
    except Exception as e:
        _rt.log("image", f"本地图片读取失败 {path_str}: {e}")
        return None


class StopRequest(BaseModel):
    job_id: str | None = None
    stop_all: bool = False


class HeartbeatRequest(BaseModel):
    page_id: str | None = None


class ByeRequest(BaseModel):
    page_id: str | None = None


class ActionRequest(BaseModel):
    selected: list[str] = []
    confirmed: bool = False
    job_id: str | None = None   # 前端传入以便"停止"按钮精确取消该 action 流
    queued_tasks: list[str] = []  # 待办队列文本（卡片续跑时同样需要队列视野）


class SteerRequest(BaseModel):
    text: str   # 运行中实时插话指引（Mid-Turn Steering）


class EditRollbackRequest(BaseModel):
    user_turn_index: int


class FeedbackRequest(BaseModel):
    rating: str                  # "up" 点赞 / "down" 点踩
    reason: str = ""             # 点踩原因（可选填）
    raw_reply: str = ""          # 被评价回复的原文（前端 row.dataset.raw）


class TerminalStartRequest(BaseModel):
    shell: str = "cmd"           # cmd / powershell
    cwd: str | None = None
    cols: int = 100
    rows: int = 30


class TerminalInputRequest(BaseModel):
    sid: str
    text: str                    # 调用方在命令末尾加 \r\n


class TerminalOpRequest(BaseModel):
    sid: str
    cols: int = 100
    rows: int = 30


class ProfileRequest(BaseModel):
    content: str


class CapabilityRequest(BaseModel):
    kind: str   # skill / expert
    name: str


class SettingsRequest(BaseModel):
    confirm_risk_threshold: str


class CopilotToggleRequest(BaseModel):
    enabled: bool
    active_advisors: list[str] = []


class DesktopToggleRequest(BaseModel):
    enabled: bool


# 本地图片安全读取：目录白名单 + 路径穿越防护（来源 code_artifact (8)，按用户拍板加严）
_ALLOWED_IMG_SUFFIXES = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp"}
# 图片目录白名单：工作台目录 + 桌面 + 系统临时目录。
# 临时目录必须加入——用户 Ctrl+V 粘贴的截图会落盘为 %LOCALAPPDATA%\Temp\ScreenShot_*.png，
# 历史快照里存的是这个落盘路径；旧版白名单不含 Temp → 缩略图/灯箱请求被 403 拒绝 = 点击裂图。
# 安全边界不变：仍需图片后缀 + 禁止 .. 穿越 + resolve 后落在以下根之内，其他系统/用户目录仍拒绝。
_IMG_ROOTS = (
    BASE_DIR.resolve(),
    (Path.home() / "Desktop").resolve(),
    Path(__import__('tempfile').gettempdir()).resolve(),
)


@app.get("/api/local_image")
def serve_local_image(path: str = ""):
    """安全返回本地图片供缩略图/灯箱预览。

    三重校验（任一不过即拒绝）：
      1. 后缀必须在图片白名单内；
      2. 原始串不得含 .. 路径穿越；
      3. resolve 后必须落在目录白名单内（工作台目录含 .temp_images、用户桌面、系统临时目录）。
    系统临时目录放行是为粘贴截图（ScreenShot_*.png）——用户 Ctrl+V 的图会落盘在此，
    历史快照存其路径，不放行则灯箱 403 裂图。仍限图片后缀 + 禁穿越，其他敏感目录照拒。
    """
    from fastapi import HTTPException
    if not path:
        raise HTTPException(status_code=400, detail="缺少路径参数")
    if ".." in Path(path).parts:
        raise HTTPException(status_code=403, detail="禁止路径穿越")
    target = Path(path).expanduser()
    try:
        resolved = target.resolve()
    except Exception:
        raise HTTPException(status_code=404, detail="路径无效")
    if not target.is_file() or resolved.suffix.lower() not in _ALLOWED_IMG_SUFFIXES:
        raise HTTPException(status_code=404, detail="图片不存在或格式不支持")
    # 目录白名单：resolve 后必须是工作台目录或桌面目录的子路径（大小写不敏感）
    in_whitelist = False
    res_low = str(resolved).lower()
    for root in _IMG_ROOTS:
        root_low = str(root).lower()
        if res_low == root_low or res_low.startswith(root_low + "\\") or res_low.startswith(root_low + "/"):
            in_whitelist = True
            break
    if not in_whitelist:
        raise HTTPException(status_code=403, detail="路径不在允许的目录内")
    return FileResponse(str(resolved))


@app.get("/", response_class=HTMLResponse)
def get_index():
    # 锚定到脚本目录：从任意工作目录启动都能找到界面文件
    html_file = BASE_DIR / "index.html"
    if not html_file.exists():
        return HTMLResponse("<h3>缺少 index.html 文件，请确认它与 web_server.py 在同一目录下。</h3>",
                            headers={"Cache-Control": "no-store, max-age=0"})
    # 前端改动必须刷新即生效：禁止浏览器缓存旧版 HTML，避免"后端数据已对、表盘仍显示旧 0"的假故障。
    return HTMLResponse(html_file.read_text(encoding="utf-8"),
                        headers={"Cache-Control": "no-store, max-age=0"})


# ---- 资源监控：GPU 利用率/显存 + 物理内存（只读，失败降级为 null，绝不影响 status 主链路） ----
_RESOURCE_TTL = 1.5      # 秒：复用前端 3s 轮询，半周期缓存避免多标签页重复拉 nvidia-smi
_resource_cache = {"ts": 0.0, "data": None}

def _collect_resources() -> dict:
    """采 GPU 利用率/显存与系统内存。任何异常都降级为 null，status 接口永不因监控失败而报错。"""
    now = time.monotonic()
    cached = _resource_cache
    # 生成速率来自流式 token 打点（8s 滑动窗口 + 四阶段状态机），每次轮询都重算——
    # 不跟 GPU/RAM 一起 TTL 缓存，否则仪表盘滞后 1.5s 且空闲时不能及时归零。
    # rate = {phase: prefill/thinking/decode/idle, tps, name: 吞字/思考/吐字, sub}
    try:
        rate = _agent_core.current_rate()
    except Exception:
        rate = None
    tps = rate.get("tps") if isinstance(rate, dict) else None
    if cached["data"] is not None and now - cached["ts"] < _RESOURCE_TTL:
        fresh = dict(cached["data"])
        fresh["tps"] = tps
        fresh["rate"] = rate
        return fresh
    data = {"gpu": None, "ram": None}

    # GPU：nvidia-smi 整体查询（按进程查询在本机 WDDM 下返回 N/A，不用）
    try:
        cp = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=2,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if cp.returncode == 0 and cp.stdout.strip():
            parts = [p.strip() for p in cp.stdout.strip().splitlines()[0].split(",")]
            used, total = float(parts[2]), float(parts[3])
            data["gpu"] = {
                "name": parts[0],
                "util": round(float(parts[1]), 1),
                "used_mib": int(used),
                "total_mib": int(total),
                "pct": round(used / total * 100, 1) if total > 0 else None,
            }
    except Exception:
        pass

    # 物理内存：psutil（used/total/percent 与 Windows 任务管理器同口径）
    try:
        import psutil
        m = psutil.virtual_memory()
        data["ram"] = {
            "used_gib": round(m.used / 1024 ** 3, 1),
            "total_gib": round(m.total / 1024 ** 3, 1),
            "pct": round(m.percent, 1),
        }
    except Exception:
        pass

    data["tps"] = tps      # 兼容旧前端：纯数值
    data["rate"] = rate    # 新前端：{phase, tps, name, sub}，驱动第 4 表盘动态标签

    cached["data"] = data
    cached["ts"] = now
    return data


@app.get("/api/rate")
def get_rate():
    """轻量高频端点：只返回第 4 表盘所需速率状态，供前端 0.5s 轮询（避免拉完整 /api/status 的大 profile 文本）。"""
    try:
        return {"rate": _agent_core.current_rate()}
    except Exception:
        return {"rate": {"phase": "idle", "tps": None, "name": "吐字", "sub": "token/s"}}


@app.get("/api/status")
def get_status():
    profile_text = PROFILE_FILE.read_text(encoding="utf-8", errors="replace") if PROFILE_FILE.exists() else ""
    # 模型/上下文取自 runtime_manager 当前槽位（默认 gemma4 与原值一致；切 Inkling 时如实反映）
    _slot = _rt.active_slot()
    _usage_today = _agent_core.get_cloud_usage_today()
    _resources = _collect_resources()   # GPU 利用率/显存 + 物理内存，监控失败为 null
    # 表盘渲染函数 paintResources(r) 只读 r.resources 内的字段（r = data.resources），
    # 故 cloud_usage_today 必须挂进 resources 才能让第5表盘取到；顶层保留一份向后兼容。
    _resources["cloud_usage_today"] = _usage_today
    return JSONResponse(content={
        "model": _slot.get("alias") or MODEL_NAME,
        "num_ctx": _slot.get("ctx") or NUM_CTX,
        "model_slot": _rt.ACTIVE_SLOT,
        "backend": "ollama" if _slot.get("backend") == "ollama" else "direct",
        "backend_url": DIRECT_BASE_URL,
        "profile_char_limit": PROFILE_CHAR_LIMIT,
        "profile": profile_text,
        "runtime": _rt.get_life(),   # llama 存活/PID/uptime/关闭倒计时等
        "active_jobs": list(_active_jobs.keys()),
        "resources": _resources,
        # 云端 token 今日账本（副驾表盘数据源）：零额外轮询，随 3s 状态刷新顺带带出
        "cloud_usage_today": _usage_today,
    }, headers={"Cache-Control": "no-store, max-age=0"})


@app.get("/api/cloud/usage")
def cloud_usage():
    """云端 token 今日账本明细（表盘悬浮/明细用）；满量程来自配置，不硬编码。"""
    usage = _agent_core.get_cloud_usage_today()
    try:
        metering = dict((_agent_core._load_company_agents().get("token_metering") or {}))
    except Exception:
        metering = {}
    return {"ok": True, "usage": usage,
            "currency_symbol": str(metering.get("currency_symbol") or "¥"),
            "daily_warn_tokens": usage.get("daily_warn_tokens", 200000)}


@app.post("/api/profile")
def save_profile_api(req: ProfileRequest):
    # 与 update_profile / prompt / 前端统一字数口径
    if len(req.content) > PROFILE_CHAR_LIMIT:
        return {"ok": False, "error": f"画像内容超过 {PROFILE_CHAR_LIMIT} 字符上限，请精简后再保存。", "length": len(req.content)}
    if PROFILE_FILE.exists():
        PROFILE_BACKUP_FILE.write_text(PROFILE_FILE.read_text(encoding="utf-8"), encoding="utf-8")
    PROFILE_FILE.write_text(req.content, encoding="utf-8")
    return {"ok": True, "length": len(req.content)}


@app.get("/api/history")
def get_history():
    """拉取上次会话的展示记录，供前端刷新/重开后还原聊天气泡。
    pending_action_id：当前真正待拍板卡片的 tool_call_id（权威真值）——
    前端据此区分『已处理的历史卡片』(禁用防重复) 与『还没点过的待拍板卡片』(保持可点)。"""
    log = manager.current.history()
    return {"ok": True, "history": log, "count": len(log),
            "pending_action_id": manager.current.pending_action_id()}


# ---- 任务队列持久化（2026-12-17）：排队消息跨刷新/重启不丢 ----
# 独立小文件 sessions/<sid>.queue.json（不写进会话大 JSON，避免每次队列变动重写 messages）。
# 按 manager.active_id 隔离——多会话切换后各会话队列互不串台。
def _queue_file(sid: str) -> Path:
    return SESSIONS_DIR / f"{sid}.queue.json"


class QueueRequest(BaseModel):
    jobs: list[dict] = []


@app.get("/api/queue")
def get_queue():
    """拉取当前会话的排队任务（供前端刷新后恢复队列面板）。"""
    sid = manager.active_id
    if not _safe_id(sid):
        return {"ok": True, "jobs": []}
    p = _queue_file(sid)
    if not p.exists():
        return {"ok": True, "jobs": []}
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        jobs = data.get("jobs", []) if isinstance(data, dict) else []
        return {"ok": True, "jobs": jobs if isinstance(jobs, list) else []}
    except Exception:
        return {"ok": True, "jobs": []}


@app.post("/api/queue")
def save_queue(req: QueueRequest):
    """持久化当前会话的排队任务（前端入队/出队/移动/删除/置顶后调用）。原子写。"""
    sid = manager.active_id
    if not _safe_id(sid):
        return {"ok": False, "error": "无效会话"}
    try:
        p = _queue_file(sid)
        SESSIONS_DIR.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".json.tmp")
        tmp.write_text(json.dumps({"jobs": req.jobs}, ensure_ascii=False), encoding="utf-8")
        tmp.replace(p)
        return {"ok": True, "count": len(req.jobs)}
    except Exception as e:
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}


# ---- 多会话 REST 接口（短期会话层；长期记忆仍走现有账本，不在此处）----
class SessionSwitchRequest(BaseModel):
    session_id: str = ""


class SessionRenameRequest(BaseModel):
    session_id: str = ""
    title: str = ""


@app.get("/api/sessions")
def list_sessions():
    """会话列表：按 updated_at 倒序，供前端胶囊下拉渲染。"""
    items = manager.list_ids()
    return {"ok": True, "sessions": items, "active_id": manager.active_id, "count": len(items)}


@app.post("/api/sessions/new")
def new_session():
    """新建空会话并切为活跃；长期记忆由 get_system_prompt 自动继承。
    有运行中推理时拒绝（与 switch/delete 一致），避免运行中任务输出丢到游离 DOM。"""
    with _active_jobs_lock:
        if _active_jobs:
            return {"ok": False, "error": "助手正在生成，请等待完成后再新建对话"}
    sid = manager.new_session()
    return {"ok": True, "session_id": sid, "active_id": manager.active_id}


@app.post("/api/sessions/switch")
def switch_session(req: SessionSwitchRequest):
    """切换会话：有运行中推理时拒绝（防串台），成功返回该会话的展示记录供前端重绘。"""
    ok, reason, history = manager.switch(req.session_id)
    if not ok:
        return {"ok": False, "error": reason}
    return {"ok": True, "active_id": manager.active_id, "history": history or [],
            "pending_action_id": manager.current.pending_action_id()}


@app.patch("/api/sessions/{session_id}")
def rename_session(session_id: str, req: SessionRenameRequest):
    """重命名会话标题；空标题拒绝。"""
    if req.session_id and req.session_id != session_id:
        return {"ok": False, "error": "session_id 不一致"}
    ok = manager.rename(session_id, req.title)
    return {"ok": ok, "title": req.title if ok else ""}


@app.delete("/api/sessions/{session_id}")
def delete_session(session_id: str):
    """删除会话；删当前活跃会话时自动新建兜底，返回新 active_id。"""
    if session_id == manager.active_id and _is_busy():
        return {"ok": False, "error": "助手正在生成，请等待完成后再删除当前会话"}
    deleted, switched = manager.delete(session_id)
    if not deleted:
        return {"ok": False, "error": "会话不存在或删除失败"}
    return {"ok": True, "deleted_id": session_id, "active_id": manager.active_id,
            "switched_to_new": switched}


@app.get("/api/learned-auth")
def list_learned_auth():
    """查看已授权的「命令族免确认」清单（2026-12-17 自我学习功能）。
    授权必须可回收——这是用户拍板的撤销入口。"""
    records = _agent_core._load_learned_auth()
    # 附全自动风险分级（确定性规则，来源见 agent_core.auth_risk_level）
    enriched = []
    for r in records:
        level, reason = _agent_core.auth_risk_level(r.get("sig", ""))
        enriched.append({**r, "risk": level, "risk_reason": reason})
    return {"ok": True, "count": len(records), "records": enriched}


@app.delete("/api/learned-auth")
def delete_learned_auth(sig: str = "", all: bool = False):
    """撤销命令族授权：?sig=<签名> 删单条；?all=1 清空全部。"""
    records = _agent_core._load_learned_auth()
    if all:
        removed = len(records)
        _agent_core._save_learned_auth([])
        return {"ok": True, "removed": removed, "remaining": 0}
    before = len(records)
    kept = [r for r in records if r.get("sig") != sig]
    if len(kept) == before:
        return {"ok": False, "error": "未找到该签名", "sig": sig}
    _agent_core._save_learned_auth(kept)
    return {"ok": True, "removed": before - len(kept), "remaining": len(kept)}


@app.post("/api/steer")
def steer_current_run(req: SteerRequest):
    """Mid-Turn Steering：Agent 正在运行期间实时注入一条指引，不中断当前生成。
    指引进入 session 的线程安全缓冲区，下一次推理请求前由 step_stream 消费。"""
    from fastapi import HTTPException
    clean_text = (req.text or "").strip()
    if not clean_text:
        raise HTTPException(status_code=400, detail="插话内容不能为空")
    ok = manager.current.push_steer_hint(clean_text)
    return {"ok": ok, "queued_hints": len(manager.current.steer_hints)}


@app.post("/api/reset")
def reset_chat():
    manager.current.reset(clear_disk=True)
    return {"ok": True}


@app.post("/api/stop")
def stop_generation(req: StopRequest):
    """停止思考：只取消指定 job 的生成，不断服务、不清队列、不刷新页面。
    令牌 cancel() 会关掉到 llama-server 的 socket，llama-server 随即停止 decode 并释放 slot。"""
    with _active_jobs_lock:
        if req.stop_all:
            targets = list(_active_jobs.items())
        elif req.job_id and req.job_id in _active_jobs:
            targets = [(req.job_id, _active_jobs[req.job_id])]
        else:
            targets = []
    cancelled = sum(1 for _, token in targets if token.cancel())
    _rt.log("web", f"收到停止请求 job={req.job_id or 'all'}：命中 {len(targets)}，实际取消 {cancelled}")
    return {"ok": True, "matched": len(targets), "cancelled": cancelled,
            "job_ids": [jid for jid, _ in targets]}


# ---------- 运行时生命周期：心跳 / 页面卸载 / 手动关闭 / 日志 ----------
@app.post("/api/heartbeat")
def heartbeat(req: HeartbeatRequest = HeartbeatRequest()):
    """前端定时心跳（约5s）。收到当前页面的心跳即视为浏览器仍开着，取消 pending 的关闭。"""
    _rt.heartbeat(req.page_id)
    return {"ok": True}


@app.post("/api/bye")
def bye(req: ByeRequest = ByeRequest()):
    """页面卸载信号（sendBeacon）。刷新时旧页面的 bye 因 page_id 不匹配被忽略，后台不重启。"""
    _rt.bye(req.page_id)
    return {"ok": True}


@app.post("/api/shutdown")
def shutdown():
    """顶栏「关闭 LLM」按钮：优雅关闭 llama 子进程并停止服务。"""
    _term.stop_all()   # 先关所有终端 PTY，杜绝僵尸进程
    _rt.shutdown(reason="manual-button")
    return {"ok": True}


@app.post("/api/start-llm")
def start_llm():
    """顶栏「启动 LLM」按钮：Web 服务仍在、但 LLM 子进程已停时重新拉起。

    注意边界：/api/shutdown 会连 Web 服务一起关，那种情况前端根本发不到这里，
    只能重新双击启动器。此接口只覆盖「Web 活、LLM 意外停止」的场景。
    """
    ok = _rt.restart_llm() if hasattr(_rt, "restart_llm") else False
    return {"ok": ok}


@app.post("/api/restart-llm")
def restart_llm_full():
    """顶栏「重启 LLM」按钮（2026-12-17）：停旧 llama 进程后重新拉起，保留 Web 服务。
    与 /api/shutdown（连 Web 一起关）不同，前端全程存活可持续显示进度。

    2026-12-17 实测修正：restart_llm_full() 同步执行需 20~60s（停进程+重载模型），
    HTTP 同步等待会超时（前端 fetch 挂死）。改为【后台线程异步下发】：立即返回 ok，
    前端 restartLLM() 本就靠轮询 /api/status 等 ready，与此完全契合。
    """
    if not hasattr(_rt, "restart_llm_full"):
        return {"ok": False, "error": "运行时不支持重启"}
    def _do_restart():
        try:
            _rt.restart_llm_full()
        except Exception as e:
            _rt.log("runtime", f"后台重启 LLM 异常: {type(e).__name__}: {e}")
    threading.Thread(target=_do_restart, daemon=True, name="restart-llm-bg").start()
    return {"ok": True}


@app.get("/api/logs")
def get_logs(since: int = 0):
    """日志轮询：返回 since 之后的新行 + 最新序号。落盘见 runtime.log。"""
    return _rt.get_logs(since)


# ---- 交互式终端（ConPTY）：页面内黑底彩色终端，支持 next dev 等常驻进程 ----
@app.post("/api/terminal/start")
def terminal_start(req: TerminalStartRequest = TerminalStartRequest()):
    try:
        sid = _term.start(shell=req.shell, cwd=req.cwd, cols=req.cols, rows=req.rows)
        return {"ok": True, "sid": sid}
    except Exception as e:
        _rt.log("shell", f"终端启动失败: {type(e).__name__}: {e}")
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}


@app.get("/api/terminal/list")
def terminal_list():
    return {"sessions": _term.list_sessions()}


@app.get("/api/terminal/stream")
def terminal_stream(sid: str, since: int = 0):
    """增量拉取 PTY 输出（含原始 ANSI）。since=上次序号，返回新块与最新序号。"""
    items, seq = _term.since(sid, since)
    if items is None:
        return {"ok": False, "error": "会话不存在或已关闭", "seq": -1, "chunks": []}
    return {"ok": True, "seq": seq, "chunks": [{"seq": n, "text": t} for n, t in items]}


@app.post("/api/terminal/input")
def terminal_input(req: TerminalInputRequest):
    ok = _term.write(req.sid, req.text)
    return {"ok": ok}


@app.post("/api/terminal/resize")
def terminal_resize(req: TerminalOpRequest):
    ok = _term.resize(req.sid, req.cols, req.rows)
    return {"ok": ok}


@app.post("/api/terminal/stop")
def terminal_stop(req: TerminalOpRequest):
    return {"ok": _term.stop(req.sid)}


@app.get("/api/capabilities")
def get_capabilities():
    """能力目录 + 当前激活态 + 完整上下文占用明细（system/画像/工具/能力/历史，实测非硬编码）。"""
    catalog = get_capabilities_catalog()
    active = manager.current.list_capabilities()
    usage = manager.current.context_usage()
    return {
        **catalog,
        "active": active,
        "active_chars": usage["capability"],   # 兼容旧字段：仅能力字数
        "usage": usage,                         # 新增：完整占用明细
        "budget_chars": NUM_CTX * 2,            # 按每 token≈2 字符折算的可读预算（随 NUM_CTX 联动）
    }


@app.get("/api/skills")
def list_skills_api():
    """技能书库：扫描 skills/<slug>/SKILL.md 返回 slug/name/display_zh/triggers/更新时间/字数。
    供前端技能库面板展示；与自动召回共用 SKILLS_DIR 单一真相源。"""
    items = []
    root = _agent_core.SKILLS_DIR
    if root.exists():
        for p in sorted(root.iterdir()):
            sf = p / "SKILL.md"
            if not (p.is_dir() and sf.exists()):
                continue
            raw = sf.read_text(encoding="utf-8", errors="replace")
            meta = _agent_core._parse_frontmatter(sf)
            items.append({
                "slug": p.name,
                "name": meta.get("display_zh") or meta.get("name") or p.name,
                "display_zh": meta.get("display_zh") or "",
                "description": meta.get("description") or "",
                "triggers": _agent_core._parse_skill_triggers(raw),
                "chars": len(raw),
                "updated_at": time.strftime("%Y-%m-%d", time.localtime(sf.stat().st_mtime)),
            })
    return {"skills": items, "count": len(items)}


@app.delete("/api/skills/{slug}")
def delete_skill_api(slug: str):
    """安全删除指定技能目录：slug 须严格合法（防路径穿越），且仅限 skills/ 下一级子目录。"""
    raw = str(slug or "").strip()
    key = _agent_core._safe_resource_name(raw)
    if not key or key != raw or not __import__("re").match(r"^[A-Za-z0-9][A-Za-z0-9_-]*$", raw):
        return JSONResponse(status_code=400, content={"ok": False, "error": "非法 slug"})
    target = _agent_core.SKILLS_DIR / key
    if not target.is_dir():
        return JSONResponse(status_code=404, content={"ok": False, "error": "技能不存在"})
    import shutil
    shutil.rmtree(target, ignore_errors=False)
    return {"ok": True, "deleted": key}


@app.get("/api/settings")
def get_settings():
    """全局设置：确认阈值等。前端据此渲染配置 UI 与决定高风险是否二次确认。"""
    return {
        "confirm_risk_threshold": _agent_core.get_confirm_threshold(),
        "thresholds": list(_agent_core.CONFIRM_THRESHOLDS),
        "risk_rank": dict(_agent_core._RISK_RANK),
    }


@app.post("/api/settings")
def save_settings(req: SettingsRequest):
    ok, msg = _agent_core.set_confirm_threshold(req.confirm_risk_threshold)
    return {"ok": ok, "value": msg if ok else "", "error": "" if ok else msg}


@app.get("/api/mentionables")
def get_mentionables():
    """@点名浮层的候选列表：本地分身 + 所有云端顾问（含未启用，置灰显示）。
    安全：只回 id/name/badge/model/enabled，绝不返回 api_key/base_url/system_prompt（脱敏硬红线）。
    """
    out = [{
        "id": "embodied_local", "name": "本地分身", "badge": "具身中枢 · 眼与双手",
        "model": _agent_core.MODEL_NAME, "enabled": True, "is_local": True,
    }]
    cfg = _agent_core._load_company_agents()
    for aid, adv in cfg.get("advisors", {}).items():
        out.append({
            "id": aid,
            "name": str(adv.get("name", aid)),
            "badge": str(adv.get("badge", "")),
            "model": str(adv.get("model", "")),
            "enabled": bool(adv.get("enabled", False)),
            "is_local": False,
        })
    return {"mentionables": out}


@app.get("/api/copilot/state")
def get_copilot_state():
    """副驾监工状态：开关 + 已选参谋 + 可配置顾问名单 + 全部可配阈值。
    安全：只回 id/name/badge/model，绝不返回 api_key（沿用 /api/mentionables 脱敏口径）。"""
    cfg = _agent_core.get_copilot_config()
    return {
        "enabled": cfg["enabled"],
        "active_advisors": cfg["active_advisors"],
        "advisors": _agent_core.list_available_copilot_advisors(),
        "max_rejects_per_task": cfg["max_rejects_per_task"],
        "stuck_retry_threshold": cfg["stuck_retry_threshold"],
        "repeat_reject_window": cfg["repeat_reject_window"],
        "repeat_similarity_threshold": cfg["repeat_similarity_threshold"],
    }


@app.post("/api/copilot/toggle")
def toggle_copilot(req: CopilotToggleRequest):
    """切换副驾开关并持久化。开启但无可用参谋时拒绝，守 Default-Off 红线。"""
    ok, msg = _agent_core.set_copilot_config(req.enabled, req.active_advisors)
    return {"ok": ok, "message": msg, "error": "" if ok else msg}


@app.get("/api/desktop/state")
def get_desktop_state():
    """桌面全自动托管开关状态（默认开启；配置实时读盘）。"""
    return {"enabled": _agent_core.get_desktop_auto_approve()}


@app.post("/api/desktop/toggle")
def toggle_desktop(req: DesktopToggleRequest):
    """一键切换桌面托管：开启后常规桌面点击/输入/回车免弹卡，毁灭性动作仍硬拦截。"""
    ok, msg = _agent_core.set_desktop_auto_approve(req.enabled)
    return {"ok": ok, "enabled": bool(req.enabled) if ok else _agent_core.get_desktop_auto_approve(),
            "message": msg, "error": "" if ok else msg}


@app.post("/api/capability/activate")
def activate_capability(req: CapabilityRequest):
    return manager.current.activate_capability(req.kind, req.name)


@app.post("/api/capability/deactivate")
def deactivate_capability(req: CapabilityRequest):
    return manager.current.deactivate_capability(req.kind, req.name)


@app.post("/api/pick_files")
def pick_local_files():
    """调用 Windows 原生资源管理器弹窗，直接返回真实本地文件绝对路径"""
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    paths = filedialog.askopenfilenames(title="选择本地文件（直接获取真实路径）")
    root.destroy()
    return {"paths": list(paths)}


@app.post("/api/pick_folder")
def pick_local_folder():
    """调用 Windows 原生文件夹选择弹窗"""
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    folder = filedialog.askdirectory(title="选择本地文件夹")
    root.destroy()
    return {"path": folder}


def _prepare_user_text(req: ChatRequest):
    """返回 (user_text, images_b64, archive_paths)。图片双通道：
    ① 剪贴板粘贴的 images_base64 —— 落盘留档 + 直接作为图喂给主对话；
    ② 选中的本地文件 image_paths —— 后端读成图喂给主对话。
    两条都附加[图片路径:]文字便于模型引用，但关键是把真实像素交给它，而不是只给路径。
    archive_paths 是本轮成功落盘/校验的图片路径，交给 AgentSession 登记进图片档案，
    供后续轮次围绕旧图追问时自动复用（方案A）。"""
    user_text = req.message.strip()
    images_b64: list[str] = []
    saved_img_paths = []
    for idx, b64_str in enumerate(req.images_base64):
        raw_b64 = b64_str.split(",", 1)[1] if "," in b64_str else b64_str
        img_path = TEMP_IMG_DIR / f"paste_{len(manager.current.messages)}_{idx}.jpg"
        img_path.write_bytes(base64.b64decode(raw_b64))
        saved_img_paths.append(str(img_path.resolve()))
        images_b64.append(raw_b64)
    for p in req.image_paths:
        loaded = _load_image_b64(p)
        if loaded:
            images_b64.append(loaded)
            saved_img_paths.append(str(Path(p).resolve()))
        else:
            # 读不到就明确告诉模型，避免它假装看见了图
            user_text = f"{user_text}\n\n[提示：本地图片读取失败或不是图片文件 -> {p}]".strip()
    if saved_img_paths:
        paths_note = "\n".join(f"[图片路径: {p}]" for p in saved_img_paths)
        user_text = f"{user_text}\n\n{paths_note}".strip()
    return user_text, images_b64, saved_img_paths


def _readiness_hint() -> str:
    """未就绪时给前端的友好提示；就绪返回空串。首条消息只在 llama+embedding 都就绪后放行。"""
    if not _rt.llama_alive():
        return "模型正在加载中（17GB，约需 15-30 秒），请稍候再发消息。"
    if not _rt.is_embed_ready():
        return "记忆索引正在预热中，请稍候几秒再发消息。"
    return ""


@app.post("/api/edit_rollback")
def edit_rollback_api(req: EditRollbackRequest):
    """就地编辑回滚：裁掉指定用户轮次及其后的全部消息/展示记录并落盘，供前端用新文案重发。"""
    from fastapi import HTTPException
    # 后端兜底守卫：有活跃生成任务时禁止改会话状态（前端 isBusy 是首道门，这里是第二道）
    with _active_jobs_lock:
        if _active_jobs:
            raise HTTPException(status_code=409, detail="助手正在生成，请等待完成后再修改历史消息")
    ok = manager.current.truncate_to_user_turn(req.user_turn_index)
    if not ok:
        raise HTTPException(status_code=400, detail="无法定位该条历史消息，回滚失败")
    return {"ok": True}


@app.post("/api/chat")
def chat_endpoint(req: ChatRequest):
    hint = _readiness_hint()
    if hint:
        return {"status": "loading", "reply": hint}
    user_text, _images, _paths = _prepare_user_text(req)
    if not user_text:
        return {"status": "error", "reply": "请输入内容或附带文件/图片。"}
    return manager.current.step(user_input=user_text, deep_think=req.deep_think, show_think=req.show_think,
                        images_b64=_images or None, image_paths=_paths or None, queued_tasks=req.queued_tasks)


# ---- SSE 活性心跳：让前端能区分"模型长思考"和"服务已断" ----
# 阈值推导（非拍脑袋）：
#   本地 26B 模型正常 decode 的 token 间隔典型 0.1~3s，取 4s 作心跳周期，
#   既覆盖正常吐字间隙，又不至于让真断线发现得太晚。
#   静默提示 8s = 2 拍：连续两拍无真实 token 才提示"模型在长思考、服务正常"。
#   断联判定 12s = 3 拍：容忍连丢 2 拍（网络抖动 / 后台标签节流）再报警，压低误报。
SSE_HEARTBEAT_SEC = 4.0
SSE_SILENT_HINT_SEC = 8.0
SSE_DEAD_SEC = 12.0


@app.post("/api/chat/stream")
def chat_stream_endpoint(req: ChatRequest):
    """DeepSeek 式两阶段流式：SSE 逐块推送 thinking / content / tool / done / stopped 事件"""
    user_text, _images, _paths = _prepare_user_text(req)
    job_id = req.job_id or ("s" + uuid.uuid4().hex[:8])
    if not user_text:
        def empty_gen():
            yield "data: " + json.dumps({"type": "error", "result": {"status": "error", "reply": "请输入内容或附带文件/图片。"}}, ensure_ascii=False) + "\n\n"
        return StreamingResponse(empty_gen(), media_type="text/event-stream")

    def event_gen():
        # 就绪门禁：模型/记忆未加载完时，直接推一条 loading 提示并结束，避免打到未就绪的 llama
        hint = _readiness_hint()
        if hint:
            yield "data: " + json.dumps({"type": "done", "result": {"status": "loading", "reply": hint}}, ensure_ascii=False) + "\n\n"
            return

        # 用队列桥接：step_stream 用 emit 推事件到队列，生成器逐一取出 yield 给前端
        import queue
        q: queue.Queue = queue.Queue()
        _job_cleanup_expired()   # 每次新 job 顺带清理过期事件文件
        _JOB_SEQ.pop(job_id, None)
        # 新 job 从空事件文件开始（同名 job_id 复用时避免混入旧事件）
        try:
            _job_file(job_id).write_text("", encoding="utf-8")
        except Exception:
            pass
        # 写 job_start（带 user 文本）：刷新重放时前端据此补上当前 user 气泡——
        # user 消息在任务结束 finalize() 才入 display_log，执行中途历史里没有它。
        _job_append(job_id, {"type": "job_start", "user_text": user_text})

        # 本连接的队列注册为该 job 的订阅者——emit 落盘后统一推给所有订阅者（含刷新后的新连接）
        with _JOB_SUB_LOCK:
            _JOB_SUBSCRIBERS.setdefault(job_id, set()).add(q)

        def emit(event: dict):
            # 落盘 + 推送给所有订阅队列（含本连接 q，已注册）。
            # heartbeat 仅本地活性用，不落盘不广播（否则重放刷屏、其他连接收到无意义心跳）。
            if event.get("type") != "heartbeat":
                _job_publish(job_id, event)
            else:
                q.put(event)   # 心跳只给本连接，用于活性判定

        cancel_token = GenerationCancel()
        with _active_jobs_lock:
            _active_jobs[job_id] = cancel_token

        def drive():
            try:
                manager.current.step_stream(emit, user_input=user_text,
                                    deep_think=req.deep_think, show_think=req.show_think,
                                    cancel_token=cancel_token, images_b64=_images or None,
                                    image_paths=_paths or None, queued_tasks=req.queued_tasks)
            except Exception as e:
                if cancel_token.is_set():
                    emit({"type": "stopped", "result": {"status": "stopped", "reply": "", "stopped": True}})
                else:
                    emit({"type": "error", "result": {"status": "error", "reply": f"流式生成异常：{e}"}})
            finally:
                with _active_jobs_lock:
                    _active_jobs.pop(job_id, None)
                # job 结束：广播终止信号给所有订阅队列（含刷新后接管的新连接），
                # 否则新连接只能靠心跳空等到超时。终态事件已在 emit 时落盘。
                with _JOB_SUB_LOCK:
                    for _sq in list(_JOB_SUBSCRIBERS.get(job_id, ())):
                        _sq.put(_JOB_SENTINEL)
                q.put(_JOB_SENTINEL)

        import threading
        threading.Thread(target=drive, daemon=True).start()
        started_at = time.monotonic()
        last_token_at = started_at
        try:
            while True:
                try:
                    item = q.get(timeout=SSE_HEARTBEAT_SEC)
                except queue.Empty:
                    # 模型长思考时可能几十秒不吐 token。这里仍定期发包，让前端能证明
                    # "服务和连接都活着，只是模型还没出字"，而不是让用户干等猜是不是崩了。
                    now = time.monotonic()
                    yield "data: " + json.dumps({
                        "type": "heartbeat",
                        "elapsed": round(now - started_at, 1),
                        "silent": round(now - last_token_at, 1),
                        "silent_after": SSE_SILENT_HINT_SEC,
                        "dead_after": SSE_DEAD_SEC,
                    }, ensure_ascii=False) + "\n\n"
                    continue
                if item is _JOB_SENTINEL:
                    break
                if isinstance(item, dict) and item.get("type") in ("thinking", "content", "tool"):
                    last_token_at = time.monotonic()
                yield "data: " + json.dumps(item, ensure_ascii=False) + "\n\n"
        finally:
            # 连接断开(含刷新)或任务结束：移除本连接的订阅队列，避免注册表泄漏。
            # drive 线程不受影响——它仍落盘+推给其他(刷新后的)订阅者。
            with _JOB_SUB_LOCK:
                subs = _JOB_SUBSCRIBERS.get(job_id)
                if subs:
                    subs.discard(q)
                    if not subs:
                        _JOB_SUBSCRIBERS.pop(job_id, None)

    return StreamingResponse(
        event_gen(), media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/api/job/events")
def job_events(job_id: str):
    """断点重放：拉取该 job 已落盘的全部事件（带 seq）与运行状态。
    前端刷新后先调此端点重放历史事件，再用最后 seq 调 /api/job/subscribe 续订阅。
    status: running(线程仍在跑) / done(流已结束，事件文件含终态) / missing(无事件文件)。
    """
    if not job_id or ".." in job_id or "/" in job_id or "\\" in job_id:
        return {"events": [], "status": "missing", "running": False}
    p = _job_file(job_id)
    events = []
    if p.exists():
        try:
            for line in p.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    events.append(json.loads(line))
        except Exception as e:
            _rt.log("web", f"[job-events] 读取失败 job={job_id}: {e}")
    with _active_jobs_lock:
        running = job_id in _active_jobs
    terminal = bool(events) and events[-1].get("type") in (
        "done", "stopped", "error", "action_required", "loop_guard")
    status = "running" if running else ("done" if terminal else ("missing" if not events else "incomplete"))
    return {"events": events, "status": status, "running": running,
            "last_seq": events[-1].get("_seq", 0) if events else 0}


@app.get("/api/job/subscribe")
def job_subscribe(job_id: str, after_seq: int = 0):
    """断点续订阅：先补发文件中 seq>after_seq 的事件(填补重放到订阅的 gap)，
    再把本连接注册为订阅者实时收后续事件。不依赖旧连接——刷新后旧 q 已移除，新 q 接管。
    """
    def gen():
        import queue
        q: queue.Queue = queue.Queue()
        # ① 补 gap：文件中 seq > after_seq 的事件（可能重放后又发生了几条）
        p = _job_file(job_id)
        last_seq = after_seq
        if p.exists():
            try:
                for line in p.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    ev = json.loads(line)
                    if ev.get("_seq", 0) > after_seq:
                        yield "data: " + json.dumps(ev, ensure_ascii=False) + "\n\n"
                        last_seq = max(last_seq, ev.get("_seq", 0))
            except Exception:
                pass
        # ② 若已终态 → 直接结束（无需注册订阅）
        with _active_jobs_lock:
            still_running = job_id in _active_jobs
        if not still_running:
            q.put(_JOB_SENTINEL)
        # ③ 注册订阅者（race：注册与 job 结束之间可能漏一条；用 active_jobs 二次校验兜底）
        with _JOB_SUB_LOCK:
            _JOB_SUBSCRIBERS.setdefault(job_id, set()).add(q)
        with _active_jobs_lock:
            ended = job_id not in _active_jobs
        if ended:
            q.put(_JOB_SENTINEL)   # 注册瞬间 job 已结束 → 立即收尾，避免挂死
        try:
            started = time.monotonic()
            while True:
                try:
                    item = q.get(timeout=SSE_HEARTBEAT_SEC)
                except queue.Empty:
                    yield "data: " + json.dumps({
                        "type": "heartbeat", "elapsed": round(time.monotonic() - started, 1),
                        "silent": 0, "silent_after": SSE_SILENT_HINT_SEC, "dead_after": SSE_DEAD_SEC,
                    }, ensure_ascii=False) + "\n\n"
                    continue
                if item is _JOB_SENTINEL:
                    break
                yield "data: " + json.dumps(item, ensure_ascii=False) + "\n\n"
        finally:
            with _JOB_SUB_LOCK:
                subs = _JOB_SUBSCRIBERS.get(job_id)
                if subs:
                    subs.discard(q)
                    if not subs:
                        _JOB_SUBSCRIBERS.pop(job_id, None)
    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.post("/api/action/stream")
def action_stream_endpoint(req: ActionRequest):
    """卡片提交走 SSE 流式：与 /api/chat/stream 同机制，只是把 user_input 换成 action_response。

    完整保留就绪门禁、心跳、静默计时、active_jobs+cancel_token（停止按钮）、stopped 分支——
    否则确认后的长推理/多轮接力会没有心跳、停止按钮失效，退回死等。
    """
    job_id = req.job_id or ("a" + uuid.uuid4().hex[:8])

    def event_gen():
        hint = _readiness_hint()
        if hint:
            yield "data: " + json.dumps({"type": "done", "result": {"status": "loading", "reply": hint}}, ensure_ascii=False) + "\n\n"
            return

        import queue
        q: queue.Queue = queue.Queue()
        _job_cleanup_expired()   # 每次新 job 顺带清理过期事件文件
        _JOB_SEQ.pop(job_id, None)
        # 新 job 从空事件文件开始（同名 job_id 复用时避免混入旧事件）
        try:
            _job_file(job_id).write_text("", encoding="utf-8")
        except Exception:
            pass

        # 本连接的队列注册为该 job 的订阅者——emit 落盘后统一推给所有订阅者（含刷新后的新连接）
        with _JOB_SUB_LOCK:
            _JOB_SUBSCRIBERS.setdefault(job_id, set()).add(q)

        def emit(event: dict):
            # 落盘 + 推送给所有订阅队列（含本连接 q，已注册）。
            # heartbeat 仅本地活性用，不落盘不广播（否则重放刷屏、其他连接收到无意义心跳）。
            if event.get("type") != "heartbeat":
                _job_publish(job_id, event)
            else:
                q.put(event)   # 心跳只给本连接，用于活性判定

        cancel_token = GenerationCancel()
        with _active_jobs_lock:
            _active_jobs[job_id] = cancel_token

        def drive():
            try:
                manager.current.step_stream(emit, action_response={"selected": req.selected, "confirmed": req.confirmed},
                                    cancel_token=cancel_token, queued_tasks=req.queued_tasks)
            except Exception as e:
                if cancel_token.is_set():
                    emit({"type": "stopped", "result": {"status": "stopped", "reply": "", "stopped": True}})
                else:
                    emit({"type": "error", "result": {"status": "error", "reply": f"流式执行异常：{e}"}})
            finally:
                with _active_jobs_lock:
                    _active_jobs.pop(job_id, None)
                # job 结束：广播终止信号给所有订阅队列（含刷新后接管的新连接），
                # 否则新连接只能靠心跳空等到超时。终态事件已在 emit 时落盘。
                with _JOB_SUB_LOCK:
                    for _sq in list(_JOB_SUBSCRIBERS.get(job_id, ())):
                        _sq.put(_JOB_SENTINEL)
                q.put(_JOB_SENTINEL)

        import threading
        threading.Thread(target=drive, daemon=True).start()
        started_at = time.monotonic()
        last_token_at = started_at
        while True:
            try:
                item = q.get(timeout=SSE_HEARTBEAT_SEC)
            except queue.Empty:
                now = time.monotonic()
                yield "data: " + json.dumps({
                    "type": "heartbeat", "elapsed": round(now - started_at, 1),
                    "silent": round(now - last_token_at, 1),
                    "silent_after": SSE_SILENT_HINT_SEC, "dead_after": SSE_DEAD_SEC,
                }, ensure_ascii=False) + "\n\n"
                continue
            if item is _JOB_SENTINEL:
                break
            if isinstance(item, dict) and item.get("type") in ("thinking", "content", "tool"):
                last_token_at = time.monotonic()
            yield "data: " + json.dumps(item, ensure_ascii=False) + "\n\n"

    return StreamingResponse(
        event_gen(), media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/api/action")
def action_endpoint(req: ActionRequest):
    """同步兼容接口：保留给旧调用方；前端卡片已改走 /api/action/stream。"""
    return manager.current.step(action_response={"selected": req.selected, "confirmed": req.confirmed},
                        queued_tasks=req.queued_tasks)


# ---------- 回复评价闭环：赞只做本地统计；踩+原因→主模型提炼规则→确认卡片→写账本 ----------
@app.post("/api/feedback")
def feedback_endpoint(req: FeedbackRequest):
    raw = req.raw_reply or ""
    reason = (req.reason or "").strip()
    # 入参校验：必须带被评价的回复原文，防止空评价/误触污染统计
    if not raw:
        return {"status": "error", "reply": "评价失败：缺少被评价的回复内容。"}
    # reason 长度上限从 PROFILE_CHAR_LIMIT 推导（不硬编码魔数），与提炼侧口径一致
    reason_cap = _agent_core.FEEDBACK_REASON_LIMIT
    if len(reason) > reason_cap:
        reason = reason[:reason_cap]
    rating = "up" if req.rating == "up" else "down"

    # 1. 原始信号一律记本地日志（仅观察，不写账本、不进模型上下文）
    _agent_core.log_feedback(rating, reason, raw)

    # 1b. 优先级校准闭环：点踩（无论是否带原因）都记一条偏差信号，交由下次推理惰性蒸馏进画像。
    #     点踩本身就是"这次判断标尺不对"的强信号；带原因时纳入蒸馏文本，无原因则记一条弱信号。
    if rating == "down":
        calib_reason = reason if reason else f"对以下答复点了踩（未填原因）：{raw[:60]}"
        _agent_core.log_calibration_signal("thumb_down", calib_reason, raw)

    # 2. 点赞：按用户拍板，只统计不生成规则、不写账本
    if rating == "up":
        return {"status": "ok", "reply": "已收到你的点赞，谢谢反馈。"}

    # 3. 点踩但没写原因：明确告知无法学习，不强行提炼（防噪声入账本）
    if not reason:
        return {"status": "ok", "reply": "已记录这次差评。若想让我真正学会改进，请补一句具体原因（如“太啰嗦”“要先给依据”），下次点踩时填上即可生成规则。"}

    # 4. 就绪门禁：提炼要调用主模型，未就绪时如实告知，避免打到未加载的 llama
    hint = _readiness_hint()
    if hint:
        return {"status": "loading", "reply": "规则提炼需要主模型，当前" + hint}

    # 5. 主模型提炼「条件→行为」规则；不足则拒绝，不入账本
    result = _agent_core.distill_feedback_rule(reason, raw)
    if not result.get("ok"):
        return {"status": "ok", "reply": result.get("message") or "原因不足以形成通用规则，本次不写入。"}

    # 6. 包装成确认卡片挂起：用户点「是」才真正写入，全程无静默写入
    pa = _agent_core.build_feedback_confirm(result["fact"], result["category"])
    return manager.current.stage_feedback_confirm(pa)


# 前端本地库静态资源：白名单放行，禁止用目录挂载暴露画像/账本等敏感文件
_FRONTEND_ASSETS = {"marked.umd.js", "highlight.min.js", "highlight-theme.css"}


@app.get("/{asset_name}")
def serve_frontend_asset(asset_name: str):
    if asset_name in _FRONTEND_ASSETS:
        asset_path = BASE_DIR / asset_name
        if asset_path.is_file():
            return FileResponse(asset_path)
    return HTMLResponse("Not found", status_code=404)


def _warm_embedding_sync():
    """同步预热 embedding 模型（bge-small ~13s），必须在 uvicorn 绑定端口前完成。
    原因：uvicorn 先绑端口再跑 startup 钩子，若在 startup 里预热，页面已开但模型未热，
    用户首条消息会卡在"思考前"13s。放在 __main__ 的 uvicorn.run 之前同步执行，
    bat 的 :waitweb 等端口时自然等到预热完成。此 13s 与 llama-server 加载 17GB 并行。"""
    try:
        t0 = __import__("time").time()
        if _get_embed_model() is not None:
            _get_block_vectors(load_summary_blocks())
        print(f"[warmup] embedding ready in {__import__('time').time()-t0:.1f}s")
    except Exception as e:
        print(f"[warmup] embedding 预热失败（将降级关键词检索）：{type(e).__name__}: {e}")


if __name__ == "__main__":
    import threading as _threading

    # 0) 跨进程单例：重复双击时第二个进程在这里立即退出，杜绝两个 llama 抢 GPU。
    #    必须在启动 llama 之前判断；命名互斥体无"端口尚未监听"的窗口期盲区。
    if not _rt.acquire_instance_lock():
        _rt.log("web", "检测到已有工作台实例在运行，本进程退出（避免重复启动 LLM）")
        sys.exit(0)

    # 1) 先启动 llama-server 子进程（无窗口），让它第一时间抢到干净的 CUDA context。
    #    顺序至关重要：若先预热 embedding（torch 会初始化 CUDA），llama 的 --fit on
    #    会因显存探测被干扰而 code=5 秒退。旧 bat 架构也是 llama 先于 embedding。
    _rt.log("web", "启动 llama-server 子进程…")
    _llama_ok = _rt.start_llama()
    if not _llama_ok:
        _rt.log("web", "[FATAL] llama-server 启动失败")

    def _background_ready():
        """后台完成等 llama + embedding 预热；两者都好后放开就绪门禁。
        放在 uvicorn 之后的线程里，让端口/浏览器先起来（首屏不再等 20s）。"""
        if _llama_ok:
            _rt.wait_llama_ready(timeout=180)
        _warm_embedding_sync()          # CPU 预热；此时 llama 已加载完，无 CUDA 冲突
        _rt.mark_embed_ready()
        _rt.log("web", f"后台就绪完成：llama_alive={_rt.llama_alive()}")

    _threading.Thread(target=_background_ready, daemon=True, name="background-ready").start()

    # 2) 生命周期看门狗：关浏览器 → 宽限后自动关 LLM；心跳丢失兜底
    _threading.Thread(target=_rt.watchdog_loop, daemon=True, name="lifecycle-watchdog").start()

    # 3) web 一监听就打开浏览器 --app 窗口（独立线程）。此时 llama 可能还在加载，
    #    前端状态灯显示"模型加载中"、发送禁用，用户能立刻看到界面而非干等黑屏。
    _threading.Thread(target=_rt.open_browser_when_ready, daemon=True, name="browser-opener").start()

    # 4) 持有 Server 引用，让 shutdown() 能设置 should_exit 优雅自停
    _config = uvicorn.Config(app, host="127.0.0.1", port=8765, log_level="warning")
    _server = uvicorn.Server(_config)
    _rt.set_server(_server)
    _rt.log("web", "uvicorn 开始监听 127.0.0.1:8765（首屏已可打开，模型后台加载中）")
    _server.run()
    _rt.log("web", "uvicorn 已退出，清理 llama 与终端会话")
    _term.stop_all()
    _rt.shutdown(reason="uvicorn-exit")
