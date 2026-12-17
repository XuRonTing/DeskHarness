"""Agent 本地智能工作台 —— pywebview 原生桌面壳（2026-12-16）。

架构决策（为什么不是指南里的 uvicorn.run("web_server:app")）：
  web_server.py 的 __main__ 藏着完整启动链——跨进程单例锁、启动 Ollama/llama 子进程、
  embedding 预热、生命周期看门狗、uvicorn.Server 引用（供 /api/shutdown 优雅自停）。
  直接 uvicorn.run("web_server:app") 会全部跳过：窗口开着但模型永远不加载、无看门狗、
  关闭接口失效。所以本壳只负责弹窗，后端一律用 subprocess 拉起 web_server.py 本体。

端口：8765（runtime_manager.WEB_PORT），不是指南臆造的 8000。
窗口关闭后不主动杀后端——工作台自带的「页面关闭 15s 无心跳」看门狗会优雅释放显存，
避免两套生命周期管理互相打架。
"""

import json
import os
# 2026-12-16：系统可能存在 HTTP_PROXY 环境变量，WebView2 的 Chromium 内核可能
# 绕过 Python 侧 NO_PROXY 把本地回环 8765 也走代理 → 前端连不上、卡"连接中"。
# 必须在 import webview（WebView2 初始化）之前强制写入，三道保险：
#   1) NO_PROXY/no_proxy：标准的 Python/urllib 代理豁免；
#   2) WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS=--no-proxy-server：WebView2 运行时读的
#      Chromium flag，强制内核完全不用代理（微软官方机制，pywebview 只负责透传环境）。
os.environ["NO_PROXY"] = "127.0.0.1,localhost,::1"
os.environ["no_proxy"] = "127.0.0.1,localhost,::1"
os.environ["WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS"] = "--no-proxy-server"

import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import webview

BASE_DIR = Path(__file__).resolve().parent
HOST = "127.0.0.1"
PORT = 8765                      # = runtime_manager.WEB_PORT
URL = f"http://{HOST}:{PORT}"
STATUS_URL = f"{URL}/api/status"
PYTHONW = Path(sys.executable).with_name("pythonw.exe")   # 无黑框
SERVER_SCRIPT = BASE_DIR / "web_server.py"
READY_TIMEOUT = 180              # 冷加载：Ollama qwen4:35b 30GB + embedding 预热，留足预算


def _port_open() -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        return s.connect_ex((HOST, PORT)) == 0


def _server_ready() -> bool:
    try:
        with urllib.request.urlopen(STATUS_URL, timeout=2) as r:
            if r.status != 200:
                return False
            data = json.loads(r.read().decode("utf-8"))
            return bool(data.get("runtime", {}).get("ready"))
    except Exception:
        return False


def _ensure_backend() -> None:
    """服务未就绪则拉起完整 web_server.py；已就绪则复用（不重复起 LLM）。"""
    if _server_ready():
        return
    if _port_open():
        # 端口在监听但还没 ready：模型正在加载，等它，不再起第二个进程（单例锁也会拦）。
        pass
    else:
        exe = str(PYTHONW) if PYTHONW.exists() else sys.executable
        # 关键：告诉后端"我已自带 WebView 窗口"，禁止它再弹 Chrome 窗口——
        # 否则桌面壳 + 浏览器双窗口（2026-12-16 用户实测反馈）。
        env = os.environ.copy()
        env["LOCAL_AGENT_NO_BROWSER"] = "1"
        subprocess.Popen([exe, str(SERVER_SCRIPT)], cwd=str(BASE_DIR), env=env,
                         creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000))
    deadline = time.time() + READY_TIMEOUT
    while time.time() < deadline:
        if _server_ready():
            return
        time.sleep(1.0)
    raise RuntimeError(f"工作台后端 {READY_TIMEOUT}s 内未就绪，请查看 runtime.log")


ICON_FILE = BASE_DIR / "agent.ico"
WINDOW_TITLE = "Agent 本地智能工作台"


def _apply_window_icon():
    """用 Windows 原生 API 把 agent.ico 设为 APP 图标（pywebview 6.x 无 icon 参数）。

    三层覆盖（缺一层就会出现"标题栏换了但任务栏还是默认"）：
      1) WM_SETICON(ICON_BIG/SMALL) —— 标题栏 + 系统菜单；
      2) SetClassLongPtr(GCLP_HICON) —— 任务栏/Alt-Tab（读窗口类图标，非窗口级）；
      3) 分别加载 32px(小图标) 与 256px(大图标) 两个尺寸，避免任务栏模糊。
    纯 ctypes，零依赖；找不到窗口就静默退出（不影响主流程）。
    """
    if not ICON_FILE.exists():
        return
    try:
        import ctypes
        from ctypes import wintypes
        u = ctypes.windll.user32
        k = ctypes.windll.kernel32
        u.FindWindowW.argtypes = [wintypes.LPCWSTR, wintypes.LPCWSTR]
        u.FindWindowW.restype = wintypes.HWND
        deadline = time.time() + 30
        hwnd = None
        while time.time() < deadline:
            hwnd = u.FindWindowW(None, WINDOW_TITLE)
            if hwnd:
                break
            time.sleep(0.3)
        if not hwnd:
            return
        IMAGE_ICON = 1
        LR_LOADFROMFILE = 0x0008
        k.LoadImageW.argtypes = [wintypes.HINSTANCE, wintypes.LPCWSTR, wintypes.UINT,
                                 ctypes.c_int, ctypes.c_int, wintypes.UINT]
        k.LoadImageW.restype = wintypes.HICON
        hicon_big = k.LoadImageW(None, str(ICON_FILE), IMAGE_ICON, 256, 256, LR_LOADFROMFILE)
        hicon_small = k.LoadImageW(None, str(ICON_FILE), IMAGE_ICON, 32, 32, LR_LOADFROMFILE)
        hicon = hicon_big or hicon_small
        if not hicon:
            return
        # 1) 窗口级：标题栏 + 系统菜单
        WM_SETICON = 0x0080
        ICON_SMALL, ICON_BIG = 0, 1
        u.SendMessageW(hwnd, WM_SETICON, ICON_BIG, hicon_big or hicon)
        u.SendMessageW(hwnd, WM_SETICON, ICON_SMALL, hicon_small or hicon)
        # 2) 类级：任务栏 / Alt-Tab 读的是窗口类图标（GCLP_HICON / HICONSM）。
        #    SetClassLongPtrW 仅 64 位存在；32 位回退 SetClassLongW。
        GCLP_HICON, GCLP_HICONSM = -14, -34
        is64 = ctypes.sizeof(ctypes.c_void_p) == 8
        setter_name = "SetClassLongPtrW" if is64 else "SetClassLongW"
        setter = getattr(u, setter_name, None)
        if setter:
            # wintypes 无 LONG_PTR（实测 AttributeError 被 try 吞掉→任务栏图标静默失败）
            # c_ssize_t 即 LONG_PTR 的跨平台等价（32位=4字节/64位=8字节）。
            ptr_t = ctypes.c_ssize_t
            setter.argtypes = [wintypes.HWND, ctypes.c_int, ptr_t]
            setter.restype = ptr_t
            setter(hwnd, GCLP_HICON, hicon_big or hicon)
            if hicon_small:
                setter(hwnd, GCLP_HICONSM, hicon_small)
        # 3) 通知系统重绘非客户区图标
        REDRAW_FRAME = 0x0020
        u.RedrawWindow(hwnd, None, None, REDRAW_FRAME)
    except Exception:
        pass  # 图标是锦上添花，失败绝不影响窗口与主流程


class DesktopApi:
    """暴露给前端 JS 的原生桥：window.pywebview.api.reload_app()。

    注意时序：create_window(js_api=DesktopApi()) 求值时 window 尚未赋值，
    所以 reload_app 不能捕获局部 window，必须每次从模块全局取（调用时早已就绪）。
    """
    def reload_app(self):
        import glob as _glob
        base = f"{URL}/?t={int(time.time())}"
        if _WINDOW[0] is not None:
            _WINDOW[0].load_url(base)
        return True

    def restart_backend(self):
        """前端「重启应用」按钮：后端 8765 已 DOWN 时，经原生桥重新拉起（js_api
        独立于 8765，Web 服务死了这条通道仍可用）。重启 ~20s 放后台线程，
        本方法立即返回，避免阻塞 UI 线程；完成后自动 load_url 回主界面。
        """
        def _do():
            try:
                _ensure_backend()   # 完整启动链；端口在监听但未 ready 时复用等待
                time.sleep(1.0)
                self.reload_app()   # 回到主界面（带防缓存时间戳）
            except Exception as e:
                # 失败时给个可见错误页，而不是让用户对着空白发呆
                if _WINDOW[0] is not None:
                    _WINDOW[0].load_html(
                        "<meta charset='utf-8'><div style='font:16px sans-serif;padding:48px;color:#a33'>"
                        f"后端重启失败：{e}<br>请查看 runtime.log</div>")
        import threading
        threading.Thread(target=_do, daemon=True, name="backend-restart-bridge").start()
        return True


_WINDOW = [None]   # 延迟持有 window 引用（绕过 create_window 求值期的时序问题）


# ---- 桌面壳单实例锁（2026-12-16）----
# 与 web_server 的 mutex 分开命名：web_server 锁拦的是"两个 LLM"，本锁拦的是"两个 WebView 窗口"。
_DESKTOP_MUTEX_NAME = r"Local\LocalAgentDesktopApp_Singleton"
_DESKTOP_MUTEX = None   # 必须全局持有，GC 回收会释放锁


def _acquire_desktop_lock() -> bool:
    """True=本进程是唯一实例；False=已有实例，本进程应退出并把已有窗口前置。"""
    global _DESKTOP_MUTEX
    try:
        import ctypes
        k = ctypes.windll.kernel32
        k.CreateMutexW.argtypes = [ctypes.c_void_p, ctypes.c_bool, ctypes.c_wchar_p]
        k.CreateMutexW.restype = ctypes.c_void_p
        _DESKTOP_MUTEX = k.CreateMutexW(None, True, _DESKTOP_MUTEX_NAME)
        return k.GetLastError() != 183   # ERROR_ALREADY_EXISTS
    except Exception:
        return True   # 锁失败不阻断启动（宁可极小概率重复，也不能起不来）


def _focus_existing_window() -> None:
    """重复双击时：把已存在的那个窗口前置，给用户'已响应'的反馈，不再开新窗口。"""
    try:
        import ctypes
        from ctypes import wintypes
        u = ctypes.windll.user32
        u.FindWindowW.argtypes = [wintypes.LPCWSTR, wintypes.LPCWSTR]
        u.FindWindowW.restype = wintypes.HWND
        hwnd = u.FindWindowW(None, WINDOW_TITLE)
        if hwnd:
            u.ShowWindow(hwnd, 9)          # SW_RESTORE
            u.SetForegroundWindow(hwnd)
    except Exception:
        pass


def _loading_html() -> str:
    """启动期 loading 页：真实进度条（Python 轮询后端阶段后 evaluate_js 推送）。

    进度来自可观测的 /api/status 三态（llama_alive / embed_ready / ready），
    不是假动画；window.updateProgress(pct,label) 由 _push_boot_progress 调用。
    """
    return """<!doctype html><meta charset="utf-8">
<style>
  html,body{height:100%;margin:0;background:#F7F5F0;color:#6b4f2a;
    font-family:'PingFang SC','Microsoft YaHei',sans-serif;display:flex;
    flex-direction:column;align-items:center;justify-content:center;gap:14px}
  .ring{width:46px;height:46px;border-radius:50%;border:3px solid #e8dcc4;
    border-top-color:#8b5a2b;animation:spin 1s linear infinite}
  @keyframes spin{to{transform:rotate(360deg)}}
  .t{font-size:17px;letter-spacing:2px;font-family:'Songti SC',serif}
  .bar{width:320px;height:8px;border-radius:8px;background:#e8dcc4;overflow:hidden}
  .fill{height:100%;width:0%;border-radius:8px;
    background:linear-gradient(90deg,#b98a4b,#8b5a2b);transition:width .5s ease}
  .s{font-size:12px;color:#9c8563;min-height:18px}
  .pct{font-size:13px;color:#8b5a2b;font-family:Consolas,monospace}
</style>
<div class="ring"></div>
<div class="t">本地智能工作台 · 启动中</div>
<div class="bar"><div class="fill" id="f"></div></div>
<div class="pct" id="p">0%</div>
<div class="s" id="s">正在连接后端服务…</div>
<script>
  window.updateProgress = function(pct, label){
    var f=document.getElementById('f'), p=document.getElementById('p'), s=document.getElementById('s');
    if(f) f.style.width = pct + '%';
    if(p) p.textContent = pct + '%';
    if(s && label) s.textContent = label;
  };
</script>"""


def _boot_progress() -> tuple:
    """按 /api/status 的可观测三态算真实进度 (pct, 阶段文案)。

    阶段边界来自启动链的真实环节（拉服务→加载模型→预热记忆→就绪），
    不是拍脑袋的百分比；阶段内按已等待秒数小步平滑，避免长时间钉在整数。
    """
    elapsed = time.time() - _BOOT_START[0]
    st = None
    try:
        with urllib.request.urlopen(STATUS_URL, timeout=1) as r:
            st = (json.loads(r.read().decode("utf-8")) or {}).get("runtime") or {}
    except Exception:
        pass
    if not st:
        return (min(18, 5 + int(elapsed)), "正在拉起后端服务…")
    if not st.get("llama_alive"):
        # 模型加载是最耗时阶段（17GB/30GB），15→70 之间按秒缓慢推进
        return (min(70, 25 + int(elapsed * 2)), "正在加载大模型（约需 20 秒）…")
    if not st.get("embed_ready"):
        return (min(95, 75 + int(elapsed % 10)), "模型已就绪，正在预热记忆索引…")
    if st.get("ready"):
        return (100, "全部就绪，正在进入工作台…")
    return (92, "即将完成…")


def _push_boot_progress(stop_evt):
    """后台轮询：把真实阶段进度推给 loading 页的 window.updateProgress()。"""
    while not stop_evt.is_set():
        pct, label = _boot_progress()
        if _WINDOW[0] is not None:
            try:
                # json.dumps 保证标签里的引号/中文安全转义进 JS 字符串
                _WINDOW[0].evaluate_js(
                    f"window.updateProgress && window.updateProgress({int(pct)}, {json.dumps(label)})")
            except Exception:
                pass   # 窗口还没建好 JS 上下文，下一轮再推
        if pct >= 100:
            return
        stop_evt.wait(1.0)


_BOOT_START = [0.0]   # 延迟初始化（main 里置 time.time()）


def main() -> None:
    global _WINDOW
    # 1) 单实例：重复双击只前置已有窗口，立即退出，绝不第二个 WebView。
    if not _acquire_desktop_lock():
        _focus_existing_window()
        return
    # 2) 热启动判定（2026-12-16）：服务已 ready 时直接开主界面——
    #    否则 loading 页只闪 1.2s 就切走，WebView2 切换留下撕裂帧（截图现象），观感很差。
    #    只有冷启动（服务没起）才值得显示 loading+进度条（那时真的要等 20 秒）。
    _BOOT_START[0] = time.time()
    hot_start = _server_ready()
    boot_url = f"{URL}/?t={int(time.time())}"   # 防缓存时间戳
    window = webview.create_window(
        title=WINDOW_TITLE,
        url=boot_url if hot_start else None,
        html=None if hot_start else _loading_html(),
        js_api=DesktopApi(),
        width=1360,
        height=880,
        min_size=(980, 680),
        background_color="#F7F5F0" if not hot_start else "#FFFFFF",
        text_select=True,
    )
    _WINDOW[0] = window

    import threading
    _progress_stop = threading.Event()

    def _boot_then_load():
        try:
            started = time.time()
            _ensure_backend()   # 完整启动链（拉起 web_server → Ollama → ready）
            # 推到 100% 让用户看到"完成"再切界面
            if _WINDOW[0] is not None:
                try:
                    _WINDOW[0].evaluate_js("window.updateProgress && window.updateProgress(100,'全部就绪，正在进入工作台…')")
                except Exception:
                    pass
            # 最短 loading 展示 1.2s（2026-12-16）：服务已就绪时 _ensure_backend 瞬间返回，
            # 若立刻 load_url，loading 页一闪而过、主界面 HTTP 加载期白屏——用户误以为卡死。
            remain = 1.2 - (time.time() - started)
            if remain > 0:
                time.sleep(remain)
            _progress_stop.set()                        # 停进度轮询
            boot_url = f"{URL}/?t={int(time.time())}"   # 防缓存时间戳
            _WINDOW[0].load_url(boot_url)               # loading → 主界面
        except Exception:
            _progress_stop.set()
            _WINDOW[0].load_html(
                "<meta charset='utf-8'><div style='font:16px sans-serif;padding:40px;color:#a33'>"
                "后端启动失败，请查看 runtime.log</div>")

    if not hot_start:
        # 只有冷启动才跑"等后端 + 推进度"两条线程；热启动直接开主界面，无 loading/撕裂。
        threading.Thread(target=_boot_then_load, daemon=True, name="backend-boot").start()
        threading.Thread(target=_push_boot_progress, args=(_progress_stop,),
                         daemon=True, name="boot-progress").start()
    threading.Thread(target=_apply_window_icon, daemon=True, name="window-icon").start()
    # 关窗即退出壳进程；后端由工作台自己的心跳看门狗释放（15s 无心跳自动关 LLM）。
    webview.start()


if __name__ == "__main__":
    main()
