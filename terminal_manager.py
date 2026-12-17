"""
交互式终端管理（Windows ConPTY via pywinpty）

设计要点：
- 每个 PTY 会话一个读线程，持续 drain 输出（不读会死锁），追加到带序号的 deque。
- 输出保留原始 ANSI 转义序列（next dev 等程序的颜色），前端负责着色渲染。
- 会话隔离：session_id -> TerminalSession；输入按 sid 写入对应 PTY。
- 生命周期：stop(sid) 强杀进程树；stop_all() 供页面关闭/服务关闭时清理，杜绝僵尸。
- cwd 默认项目目录，可启动 cmd / powershell。
- 全部日志经 runtime_manager.log 收集，source="shell"。
"""
import threading
import time
import uuid
from collections import deque
from pathlib import Path

import runtime_manager as _rt

BASE_DIR = Path(__file__).resolve().parent
MAX_LINES = 4000          # 内存有界：每个会话最多保留 4000 段输出
IDLE_TTL = 3600           # 空闲 1 小时自动回收（秒），防止忘记关闭的会话堆积

_SHELLS = {
    "cmd": ("cmd.exe", []),
    "powershell": ("powershell.exe", ["-NoProfile"]),
}


class TerminalSession:
    def __init__(self, shell="cmd", cwd=None, cols=100, rows=30):
        from winpty import PtyProcess  # 延迟导入：缺依赖时不影响主服务启动
        exe, extra = _SHELLS.get(shell, _SHELLS["cmd"])
        self.id = uuid.uuid4().hex[:12]
        self.shell = shell
        self.source = "shell"     # 会话来源：shell=用户手动 ConPTY；llm=命令输出镜像
        self.label = shell        # 标签栏显示名
        self.lock = threading.RLock()
        self.chunks = deque(maxlen=MAX_LINES)   # [(seq, text), ...] text 含 ANSI
        self.seq = 0
        self.alive = True
        self.last_active = time.time()
        self._stop = threading.Event()
        self._proc = PtyProcess.spawn(
            [exe] + extra,
            cwd=str(cwd or BASE_DIR),
            dimensions=(rows, cols),
        )
        self._reader = threading.Thread(target=self._drain, daemon=True, name=f"pty-{self.id}")
        self._reader.start()
        _rt.log("shell", f"终端会话启动 sid={self.id} shell={shell} cwd={cwd or BASE_DIR}")

    def _drain(self):
        while not self._stop.is_set():
            try:
                data = self._proc.read(4096)   # 阻塞读；terminate 后抛异常/返回空
            except Exception:
                break
            if not data:
                break
            with self.lock:
                self.seq += 1
                self.chunks.append((self.seq, data))
                self.last_active = time.time()

    def write(self, text):
        """写入输入（调用方负责在命令末尾加 \r\n）。"""
        if not self.alive:
            return False
        try:
            self._proc.write(text)
            with self.lock:
                self.last_active = time.time()
            return True
        except Exception as e:
            _rt.log("shell", f"终端写入失败 sid={self.id}: {type(e).__name__}: {e}")
            return False

    def resize(self, cols, rows):
        try:
            self._proc.setwinsize(rows, cols)   # pywinpty 签名是 (rows, cols)
            return True
        except Exception as e:
            _rt.log("shell", f"终端 resize 失败 sid={self.id}: {type(e).__name__}: {e}")
            return False

    def since(self, n):
        """返回 seq>n 的增量 [(seq,text),...] 与当前最新 seq。"""
        with self.lock:
            items = [(s, t) for s, t in self.chunks if s > n]
            return items, self.seq

    def terminate(self):
        if not self.alive:
            return
        self.alive = False
        self._stop.set()
        try:
            self._proc.terminate(force=True)
        except Exception:
            pass
        _rt.log("shell", f"终端会话关闭 sid={self.id}")


class MirrorSession:
    """LLM 命令输出镜像：纯内存缓冲，无 PTY，不可写入，只供前端只读查看。
    与 TerminalSession 共享 since(seq) 增量拉取接口，故前端可复用同一套轮询逻辑。"""
    def __init__(self, label=""):
        self.id = "llm-" + uuid.uuid4().hex[:10]
        self.shell = "llm"
        self.source = "llm"
        self.label = label or "LLM 命令"
        self.lock = threading.RLock()
        self.chunks = deque(maxlen=MAX_LINES)
        self.seq = 0
        self.alive = True
        self.last_active = time.time()

    def emit(self, text):
        if not self.alive:
            return False
        with self.lock:
            self.seq += 1
            self.chunks.append((self.seq, text))
            self.last_active = time.time()
            return True

    def since(self, n):
        with self.lock:
            items = [(s, t) for s, t in self.chunks if s > n]
            return items, self.seq

    def write(self, text):
        return False   # 镜像只读

    def resize(self, cols, rows):
        return False   # 镜像无窗口

    def terminate(self):
        if not self.alive:
            return
        self.alive = False
        _rt.log("shell", f"LLM 镜像会话关闭 sid={self.id}")


_sessions = {}
_sessions_lock = threading.RLock()


def create_mirror(label=""):
    """创建一个 LLM 输出镜像会话，返回 sid。无 PTY 进程，仅缓冲。"""
    s = MirrorSession(label=label)
    with _sessions_lock:
        _sessions[s.id] = s
    _rt.log("shell", f"LLM 镜像会话创建 sid={s.id} label={s.label}")
    return s.id


def emit_mirror(sid, text):
    """向镜像会话写入一段输出（含原始 ANSI）。供 agent_core 的 shell hook 调用。"""
    s = get(sid)
    return bool(s and s.source == "llm" and s.emit(text))


def start(shell="cmd", cwd=None, cols=100, rows=30):
    s = TerminalSession(shell=shell, cwd=cwd, cols=cols, rows=rows)
    with _sessions_lock:
        _sessions[s.id] = s
    return s.id


def get(sid):
    with _sessions_lock:
        return _sessions.get(sid)


def write(sid, text):
    s = get(sid)
    return bool(s and s.write(text))


def resize(sid, cols, rows):
    s = get(sid)
    return bool(s and s.resize(cols, rows))


def since(sid, n):
    s = get(sid)
    if not s:
        return None, -1
    return s.since(n)


def stop(sid):
    with _sessions_lock:
        s = _sessions.pop(sid, None)
    if s:
        s.terminate()
        return True
    return False


def stop_all():
    with _sessions_lock:
        all_s = list(_sessions.values())
        _sessions.clear()
    for s in all_s:
        s.terminate()
    if all_s:
        _rt.log("shell", f"批量关闭终端会话 {len(all_s)} 个")


def list_sessions():
    with _sessions_lock:
        return [
            {"id": s.id, "shell": s.shell, "source": getattr(s, "source", "shell"),
             "label": getattr(s, "label", s.shell), "alive": s.alive}
            for s in _sessions.values()
        ]


def reap_idle():
    """清理空闲超时或读线程已死的会话（由生命周期看门狗周期性调用）。"""
    now = time.time()
    stale = []
    with _sessions_lock:
        for sid, s in list(_sessions.items()):
            if not s.alive or (now - s.last_active > IDLE_TTL):
                stale.append(sid)
    for sid in stale:
        stop(sid)
