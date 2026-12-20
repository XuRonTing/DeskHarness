# -*- coding: utf-8 -*-
"""拟人化浏览器自动化工具（Playwright + Set-of-Mark）。

为本地智能工作台赋予操作真实 Chrome 的能力：自动打开网页、滚动阅读、
可交互元素自动编号（DOM 精简清单 + 截图红色角标）、拟人鼠标/打字、
下拉选择、快捷键，以及持久化保存登录状态。

【关键工程约束】Playwright 的 sync API 是线程绑定的：sync_playwright().start()
与后续所有 page/context 操作必须在同一个线程，否则报
'PlaywrightContextManager' object has no attribute '_playwright'。
web_server 的 FastAPI 在线程池里调用工具，每次调用可能是不同线程，
因此本模块用一个常驻专用 worker 线程执行全部 Playwright 操作，
外部工具函数只负责把任务提交到队列并等待结果。

安全设计：
- 独立持久化配置目录 .chrome_agent_profile，不与日常 Chrome 冲突；
- 反检测伪装（隐藏 navigator.webdriver、去自动化横幅）；
- 高危按钮由 agent_core.py 侧 get_element_description 读取元素文本做硬拦截审批。

设计约束：懒加载——import 本模块不启动 worker/浏览器，首次调用工具才启动。
"""
import time
import random
import queue
import threading
from pathlib import Path
from urllib.parse import urlparse

# 独立持久化配置目录：首次手动扫码/登录后，Cookie 和登录态会永久保留在这里，不与日常 Chrome 冲突
USER_DATA_DIR = Path(".chrome_agent_profile").resolve()
SCREENSHOT_PATH = Path(".temp_images/browser_latest.jpg").resolve()

# ---- CDP 端口独占守卫 ----
def _find_chrome_exe() -> str:
    """定位本机 Chrome 可执行文件（优先 Program Files，其次 Program Files(x86)）。"""
    import os
    for base in (os.environ.get("ProgramFiles", ""), os.environ.get("ProgramFiles(x86)", "")):
        if not base:
            continue
        p = os.path.join(base, "Google", "Chrome", "Application", "chrome.exe")
        if os.path.isfile(p):
            return p
    return "chrome.exe"


CDP_PORT = 9223
# 统一原则：9223 只能由本 worker 的 Playwright Chrome（USER_DATA_DIR，有登录态）持有。
# opencli 通过 OPENCLI_CDP_ENDPOINT=http://127.0.0.1:9223 attach 到同一个浏览器。
# 严禁按进程名强杀 chrome（会杀掉用户主浏览器）；只按 PID 精确清理"别的调试 Chrome"。
def _clear_stale_cdp_owner(port: int = CDP_PORT) -> None:
    try:
        import psutil
        me = str(USER_DATA_DIR).lower()
        for conn in psutil.net_connections(kind="inet"):
            if conn.laddr.port != port or conn.status != psutil.CONN_LISTEN or not conn.pid:
                continue
            try:
                p = psutil.Process(conn.pid)
                cmd = " ".join(p.cmdline()).lower()
                if "chrome" not in p.name().lower() and "chrome" not in cmd:
                    continue
                if "--remote-debugging-port" not in cmd:
                    continue
                if me in cmd:
                    continue  # 本 worker 自己的实例，保留
                p.terminate()
                try:
                    p.wait(timeout=4)
                except Exception:
                    p.kill()
                print(f"[browser-cdp] 精确清理占用 {port} 的残留调试 Chrome PID={conn.pid}（未触碰用户主浏览器）")
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
    except Exception as e:
        print(f"[browser-cdp] 端口守卫跳过：{type(e).__name__}: {e}")


# ---- 单线程 worker：所有 Playwright 操作在此线程内执行 ----
_task_q: queue.Queue = queue.Queue()
_worker_thread: threading.Thread | None = None
_worker_lock = threading.Lock()


def _worker_loop():
    """常驻 worker：独占持有 playwright/context/page，串行执行提交的任务。"""
    from playwright.sync_api import sync_playwright
    pw = None
    ctx = None
    page = None

    def ensure_browser():
        nonlocal pw, ctx, page
        if page is not None and not page.is_closed():
            return page
        # 启动前先清理占用 9223 的残留调试 Chrome（按 PID 精确，绝不按名强杀）
        _clear_stale_cdp_owner()
        USER_DATA_DIR.mkdir(parents=True, exist_ok=True)
        SCREENSHOT_PATH.parent.mkdir(parents=True, exist_ok=True)
        import subprocess, urllib.request
        # 关键：Playwright 的 launch_persistent_context 用 --remote-debugging-pipe，
        # 传 --remote-debugging-port 会被忽略，导致 opencli 永远连不上 9223。
        # 改为先独立启动带 9223 的 Chrome（同一 profile 保留登录态），再让 Playwright connect_over_cdp。
        chrome = _find_chrome_exe()
        cdp_args = [
            chrome, f"--remote-debugging-port={CDP_PORT}",
            f"--user-data-dir={USER_DATA_DIR}",
            "--no-first-run", "--no-default-browser-check",
            "--disable-blink-features=AutomationControlled",
            "--no-default-browser-check",
        ]
        subprocess.Popen(cdp_args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        # 等 CDP 端口就绪（最多 15s）
        for _ in range(30):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{CDP_PORT}/json/version", timeout=1)
                break
            except Exception:
                time.sleep(0.5)
        if pw is None:
            pw = sync_playwright().start()
        browser = pw.chromium.connect_over_cdp(f"http://127.0.0.1:{CDP_PORT}")
        ctx = browser.contexts[0] if browser.contexts else browser.new_context()
        try:
            ctx.add_init_script(
                "Object.defineProperty(navigator, 'webdriver', {get: () => undefined});"
            )
        except Exception:
            pass
        # 选当前活动页（browser context 的 pages 顺序不等于视觉顺序），
        # 避免默认拿 pages[0] 这个空白 newtab 导致后续操作全打到空白页。
        page = None
        for pg in ctx.pages:
            try:
                if pg.evaluate("() => document.visibilityState") == "visible":
                    page = pg
                    break
            except Exception:
                continue
        if page is None:
            page = ctx.pages[-1] if ctx.pages else ctx.new_page()
        return page

    def do(task: str, params: dict):
        nonlocal pw, ctx, page
        if task == "ping":
            return True
        if task == "close":
            try:
                if ctx:
                    ctx.close()
                if pw:
                    pw.stop()
            except Exception:
                pass
            pw, ctx, page = None, None, None
            return "已安全关闭浏览器（当前账号登录状态已自动保存）。"

        p = ensure_browser()
        # 标签漂移兜底：任何任务执行前，若当前 page 是空白标签而 ctx 里有内容页，
        # 自动切回内容页。根因：点话题/链接会开 newtab，worker 的 page 漂过去后
        # 后续操作全打到空白页（ensure_browser 只检查 page.is_closed，不检查 url）。
        try:
            cur = (p.url or "").lower()
            if cur.startswith("chrome://newtab") or cur.startswith("chrome://new-tab") or cur == "about:blank":
                for pg in ctx.pages:
                    u = (pg.url or "").lower()
                    if (u.startswith("http://") or u.startswith("https://")) and not pg.is_closed():
                        p = pg
                        page = pg
                        pg.bring_to_front()
                        break
        except Exception:
            pass

        if task == "get_desc":
            eid = params["element_id"]
            try:
                loc = p.locator(f'[data-ai-id="{eid}"]').first
                if loc.count() == 0:
                    return f"编号 [{eid}] 未知元素"
                desc = loc.evaluate(
                    """el => {
                        const txt = (el.innerText || el.value || el.getAttribute('aria-label') || '').replace(/\\s+/g, ' ').trim();
                        return `<${el.tagName.toLowerCase()}> ${txt.slice(0, 60)}`;
                    }"""
                )
                return desc
            except Exception:
                return f"编号 [{eid}] 元素"

        if task == "open":
            url = params["url"]
            p.goto(url, wait_until="domcontentloaded", timeout=25000)
            _human_delay(1.2, 2.2)
            return _scan_and_mark_elements(p)

        if task == "click":
            eid = params["element_id"]
            loc = p.locator(f'[data-ai-id="{eid}"]').first
            if loc.count() == 0:
                return f"错误：未找到编号 [{eid}] 的元素，可能页面已刷新，请先重新查看页面。"
            loc.scroll_into_view_if_needed(timeout=5000)
            _human_delay(0.3, 0.7)
            box = loc.bounding_box()
            if box:
                tx = box["x"] + box["width"] * random.uniform(0.3, 0.7)
                ty = box["y"] + box["height"] * random.uniform(0.3, 0.7)
                p.mouse.move(tx, ty, steps=random.randint(8, 16))
                _human_delay(0.15, 0.35)
                p.mouse.click(tx, ty)
            else:
                loc.click(timeout=5000)
            _human_delay(1.2, 2.0)
            # 只在"新开的是真实内容页"时才切过去；chrome://newtab 等空白标签不切，
            # 否则点小红书话题按钮开新标签后，后续操作全打到空白页上。
            if ctx and len(ctx.pages) > 1:
                latest = ctx.pages[-1]
                if (latest != p and not latest.is_closed()
                        and latest.url.startswith(("http://", "https://"))):
                    page = latest
                    page.bring_to_front()
                    page.wait_for_load_state("domcontentloaded", timeout=15000)
            return _scan_and_mark_elements(p)

        if task == "type":
            eid = params["element_id"]
            text = params["text"]
            append = bool(params.get("append", False))
            loc = p.locator(f'[data-ai-id="{eid}"]').first
            if loc.count() == 0:
                return f"错误：未找到编号 [{eid}] 的输入框。"
            loc.scroll_into_view_if_needed(timeout=5000)
            loc.click(timeout=5000)
            _human_delay(0.2, 0.5)
            if not append:
                p.keyboard.press("Control+A")
                p.keyboard.press("Backspace")
                _human_delay(0.1, 0.3)
            else:
                p.keyboard.press("Control+End")
                _human_delay(0.1, 0.2)
            for ch in text:
                p.keyboard.type(ch, delay=random.randint(45, 110))
            if params.get("press_enter"):
                _human_delay(0.3, 0.6)
                p.keyboard.press("Enter")
                _human_delay(1.2, 2.0)
            return _scan_and_mark_elements(p)

        if task == "select":
            eid = params["element_id"]
            opt = params["option_text"]
            loc = p.locator(f'[data-ai-id="{eid}"]').first
            if loc.count() == 0:
                return f"错误：未找到编号 [{eid}] 的下拉框。"
            loc.scroll_into_view_if_needed(timeout=5000)
            _human_delay(0.3, 0.6)
            loc.select_option(label=opt, timeout=5000)
            _human_delay(0.6, 1.2)
            return _scan_and_mark_elements(p)

        if task == "scroll":
            direction = params.get("direction", "down")
            pixels = params.get("pixels", 600)
            delta = abs(pixels) if direction.lower() == "down" else -abs(pixels)
            step = delta / 4
            for _ in range(4):
                p.mouse.wheel(0, step)
                time.sleep(random.uniform(0.12, 0.25))
            _human_delay(0.6, 1.2)
            return _scan_and_mark_elements(p)

        if task == "press_key":
            key = params["key"]
            _human_delay(0.2, 0.4)
            p.keyboard.press(key)
            _human_delay(0.8, 1.5)
            return _scan_and_mark_elements(p)

        if task == "click_text":
            # 按可见文本点击元素，绕过编号（小红书底部发布键、原创声明等动态控件）
            text = params.get("text", "")
            nth = int(params.get("nth", 0))
            loc = p.get_by_text(text, exact=False).nth(nth)
            if loc.count() == 0:
                return f"错误：未找到文本为 [{text}] 的元素。"
            loc.scroll_into_view_if_needed(timeout=8000)
            _human_delay(0.3, 0.6)
            loc.click(timeout=8000)
            _human_delay(1.0, 1.8)
            if ctx and len(ctx.pages) > 1:
                latest = ctx.pages[-1]
                if (latest != p and not latest.is_closed()
                        and latest.url.startswith(("http://", "https://"))):
                    page = latest
            return _scan_and_mark_elements(page)

        if task == "tab_list":
            pages = ctx.pages if ctx else []
            return "\n".join(
                f"[{i}] {pg.url} | {pg.title()}" for i, pg in enumerate(pages)
            ) or "(无标签页)"

        if task == "eval":
            # 在页面执行 JS 并返回结果（用于精确定位动态控件、读取状态）
            js = params.get("js", "")
            result = p.evaluate(js)
            return result if isinstance(result, str) else str(result)

        if task == "normalize":
            # 关闭所有空白标签（chrome://newtab / about:blank），把 page 锁定到内容页。
            # 根因：点话题按钮等会开 newtab，worker 的 page 漂到空白页，后续操作全失效。
            pages = list(ctx.pages) if ctx else []
            content = []
            closed = 0
            for pg in pages:
                u = (pg.url or "").lower()
                if u.startswith("chrome://newtab") or u == "about:blank" or u.startswith("chrome://new-tab"):
                    try:
                        pg.close()
                        closed += 1
                    except Exception:
                        pass
                else:
                    content.append(pg)
            if content:
                page = content[0]
                try:
                    page.bring_to_front()
                except Exception:
                    pass
            else:
                page = ctx.new_page()
            return f"已关闭 {closed} 个空白标签；保留 {len(content)} 个内容页；当前：{page.url}\n" + _scan_and_mark_elements(page)

        if task == "tab_select":
            idx = int(params.get("index", 0))
            pages = ctx.pages if ctx else []
            if idx >= len(pages):
                return f"错误：标签序号 {idx} 越界（共 {len(pages)} 个）。"
            target = pages[idx]
            page = target
            target.bring_to_front()
            _human_delay(0.4, 0.8)
            return f"已切换到标签 [{idx}]：{target.url}\n" + _scan_and_mark_elements(target)

        if task == "upload":
            # 用 Playwright 原生 set_input_files 直接给 file input 塞本地文件，
            # 不经过系统文件选择框，也不需要窗口焦点（小红书话题联想需要真窗口，故走这条）。
            selector = params.get("selector", "input[type=file]")
            files = params.get("files") or []
            if not files:
                return "错误：未提供要上传的本地文件路径。"
            loc = p.locator(selector).first
            if loc.count() == 0:
                return f"错误：未找到文件上传控件 [{selector}]。"
            loc.set_input_files([str(f) for f in files], timeout=15000)
            _human_delay(2.0, 3.5)
            return _scan_and_mark_elements(p)

        return f"未知浏览器任务：{task}"

    while True:
        task, params, result_q = _task_q.get()
        try:
            result = do(task, params)
            result_q.put((True, result))
        except Exception as e:
            import traceback
            result_q.put((False, f"{type(e).__name__}: {e}\n{traceback.format_exc()}"))
        finally:
            _task_q.task_done()


def _call(task: str, timeout: int = 120, **params):
    """主线程提交任务到 worker 并等待结果（异常转为字符串返回，不打断对话）。"""
    global _worker_thread
    with _worker_lock:
        if _worker_thread is None or not _worker_thread.is_alive():
            _worker_thread = threading.Thread(
                target=_worker_loop, daemon=True, name="browser-worker"
            )
            _worker_thread.start()
    rq: queue.Queue = queue.Queue()
    _task_q.put((task, params, rq))
    try:
        ok, result = rq.get(timeout=timeout)
    except queue.Empty:
        return f"浏览器操作超时（{timeout}s）：{task}"
    if not ok:
        return f"浏览器操作失败：{result}"
    return result


def _human_delay(min_s: float = 0.6, max_s: float = 1.6):
    """模拟真人思考与操作停顿"""
    time.sleep(random.uniform(min_s, max_s))


def _scan_and_mark_elements(page) -> str:
    """扫描当前视口内所有可交互元素，注入序号属性、绘制临时视觉编号截图，并返回精简操作清单"""
    js_scan = """
    () => {
        document.querySelectorAll('[data-ai-id]').forEach(el => el.removeAttribute('data-ai-id'));
        document.querySelectorAll('.ai-som-badge').forEach(el => el.remove());

        const selectors = 'a, button, input, textarea, select, [role="button"], [role="link"], [role="tab"], [contenteditable="true"]';
        const nodes = Array.from(document.querySelectorAll(selectors));
        const results = [];
        let idx = 1;

        for (const el of nodes) {
            const rect = el.getBoundingClientRect();
            const style = window.getComputedStyle(el);
            if (
                rect.width < 6 || rect.height < 6 ||
                style.visibility === 'hidden' || style.display === 'none' ||
                rect.bottom < 0 || rect.top > window.innerHeight
            ) continue;

            el.setAttribute('data-ai-id', String(idx));
            const tag = el.tagName.toLowerCase();
            const type = el.getAttribute('type') || '';
            const role = el.getAttribute('role') || '';
            const placeholder = el.getAttribute('placeholder') || '';
            const aria = el.getAttribute('aria-label') || '';
            let text = (el.innerText || el.value || '').replace(/\\s+/g, ' ').trim();
            if (text.length > 45) text = text.slice(0, 45) + '...';

            let selectOpts = '';
            if (tag === 'select') {
                const opts = Array.from(el.options).slice(0, 8).map(o => o.text.trim()).filter(Boolean);
                if (opts.length) selectOpts = `可选:[${opts.join('/')}]`;
            }

            const labelParts = [
                text,
                placeholder ? `占位:${placeholder}` : '',
                aria ? `标签:${aria}` : '',
                selectOpts
            ].filter(Boolean);
            const desc = labelParts.join(' | ') || '(无文字图标)';
            results.push(`[${idx}] <${tag}${type ? ':' + type : ''}${role ? ' role=' + role : ''}> ${desc}`);

            const badge = document.createElement('div');
            badge.className = 'ai-som-badge';
            badge.textContent = String(idx);
            Object.assign(badge.style, {
                position: 'fixed',
                left: Math.max(0, rect.left) + 'px',
                top: Math.max(0, rect.top) + 'px',
                background: 'rgba(220, 38, 38, 0.9)',
                color: '#ffffff',
                fontSize: '11px',
                fontWeight: 'bold',
                padding: '1px 4px',
                borderRadius: '3px',
                zIndex: '2147483647',
                pointerEvents: 'none',
                lineHeight: '1.2',
                boxShadow: '0 1px 2px rgba(0,0,0,0.4)'
            });
            document.body.appendChild(badge);

            idx++;
            if (idx > 80) break;
        }
        return results.join('\\n');
    }
    """
    elements_text = page.evaluate(js_scan)

    try:
        page.screenshot(path=str(SCREENSHOT_PATH), type="jpeg", quality=80)
    finally:
        page.evaluate("() => document.querySelectorAll('.ai-som-badge').forEach(el => el.remove())")

    body_text = page.evaluate("() => (document.body.innerText || '').replace(/\\n{3,}/g, '\\n\\n').trim()")
    if len(body_text) > 1200:
        body_text = body_text[:1200] + "\n... [页面正文较长，可调用 browser_scroll 向下滚动阅读]"

    return (
        f"当前页面标题：{page.title()}\n"
        f"当前网址：{page.url}\n"
        f"带编号实时截图已保存至：{SCREENSHOT_PATH}\n\n"
        f"【当前视口可交互元素编号（可直接用于 click / type / select）】\n{elements_text or '(未检测到可交互元素)'}\n\n"
        f"【当前页面可见文本摘要】\n{body_text}"
    )


# ---- 对外工具函数：全部转调 _call，由 worker 线程执行 ----
def get_element_description(element_id: int) -> str:
    """查询指定编号元素的标签与文本描述（供高危点击安全拦截使用）"""
    return _call("get_desc", timeout=30, element_id=element_id)


def browser_open(url: str) -> str:
    """打开指定网址并返回页面文本摘要与可交互元素编号列表"""
    target_url = url.strip()
    parsed = urlparse(target_url)
    if not parsed.scheme:
        host = parsed.netloc or parsed.path.split("/")[0]
        local_hosts = ("localhost", "127.0.0.1", "0.0.0.0")
        is_local = host in local_hosts or host.startswith("192.168.") or host.startswith("10.")
        target_url = ("http://" if is_local else "https://") + target_url
    try:
        return _call("open", timeout=60, url=target_url)
    except Exception as e:
        return f"打开网页失败：{e}"


def browser_click(element_id: int) -> str:
    """模拟真人鼠标移动并点击指定编号的页面元素"""
    return _call("click", timeout=60, element_id=element_id)


def browser_type(element_id: int, text: str, press_enter: bool = False, append: bool = False) -> str:
    """模拟真人在指定编号的输入框中逐字打字输入；append=True 时在末尾追加而非清空重写"""
    return _call("type", timeout=180, element_id=element_id, text=text,
                 press_enter=press_enter, append=append)


def browser_select(element_id: int, option_text: str) -> str:
    """在指定编号的原生 <select> 下拉框中选择对应文本选项"""
    return _call("select", timeout=60, element_id=element_id, option_text=option_text)


def browser_scroll(direction: str = "down", pixels: int = 600) -> str:
    """模拟真人平滑滚动浏览网页"""
    return _call("scroll", timeout=60, direction=direction, pixels=pixels)


def browser_press_key(key: str) -> str:
    """模拟按下键盘按键（如 Enter、Escape、Tab、ArrowDown）"""
    return _call("press_key", timeout=60, key=key)


def browser_click_text(text: str, nth: int = 0) -> str:
    """按可见文本点击元素（如"发布笔记"、"原创声明"），nth 用于同名元素择一。"""
    return _call("click_text", timeout=60, text=text, nth=nth)


def browser_eval(js: str) -> str:
    """在当前页面执行 JavaScript 并返回结果（精确读取/操作动态控件）。"""
    return _call("eval", timeout=60, js=js)


def browser_normalize() -> str:
    """清理空白标签并把操作焦点锁定到内容页（多标签漂移兜底）。"""
    return _call("normalize", timeout=60)


def browser_tab_list() -> str:
    """列出当前浏览器所有标签页及序号。"""
    return _call("tab_list", timeout=30)


def browser_tab_select(index: int = 0) -> str:
    """按序号切换到一个已存在的标签页（序号来自 browser_tab_list）。"""
    return _call("tab_select", timeout=30, index=index)


def browser_upload(selector: str, files: list[str]) -> str:
    """给页面文件上传控件直接注入本地文件（Playwright set_input_files，不弹系统文件框）。"""
    return _call("upload", timeout=60, selector=selector, files=files)


def browser_close() -> str:
    """关闭浏览器窗口（登录 Cookie 会自动保存在本地目录中）；worker 线程随之退出便于下次重启。"""
    global _worker_thread
    res = _call("close", timeout=30)
    with _worker_lock:
        _worker_thread = None
    return res
