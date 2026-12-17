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
        USER_DATA_DIR.mkdir(parents=True, exist_ok=True)
        SCREENSHOT_PATH.parent.mkdir(parents=True, exist_ok=True)
        if pw is None:
            pw = sync_playwright().start()
        launch_kwargs = dict(
            user_data_dir=str(USER_DATA_DIR),
            headless=False,  # 保持可见窗口，方便随时观察或接管验证码/扫码
            viewport={"width": 1280, "height": 840},
            args=[
                "--disable-blink-features=AutomationControlled",
                "--no-first-run",
                "--no-default-browser-check",
            ],
            ignore_default_args=["--enable-automation"],
        )
        try:
            ctx = pw.chromium.launch_persistent_context(channel="chrome", **launch_kwargs)
        except Exception:
            ctx = pw.chromium.launch_persistent_context(**launch_kwargs)
        ctx.add_init_script(
            "Object.defineProperty(navigator, 'webdriver', {get: () => undefined});"
        )
        page = ctx.pages[0] if ctx.pages else ctx.new_page()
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
            if ctx and len(ctx.pages) > 1:
                latest = ctx.pages[-1]
                if latest != p and not latest.is_closed():
                    page = latest
                    page.bring_to_front()
                    page.wait_for_load_state("domcontentloaded", timeout=15000)
            return _scan_and_mark_elements(page)

        if task == "type":
            eid = params["element_id"]
            text = params["text"]
            loc = p.locator(f'[data-ai-id="{eid}"]').first
            if loc.count() == 0:
                return f"错误：未找到编号 [{eid}] 的输入框。"
            loc.scroll_into_view_if_needed(timeout=5000)
            loc.click(timeout=5000)
            _human_delay(0.2, 0.5)
            p.keyboard.press("Control+A")
            p.keyboard.press("Backspace")
            _human_delay(0.1, 0.3)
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


def browser_type(element_id: int, text: str, press_enter: bool = False) -> str:
    """模拟真人在指定编号的输入框中逐字打字输入"""
    return _call("type", timeout=180, element_id=element_id, text=text, press_enter=press_enter)


def browser_select(element_id: int, option_text: str) -> str:
    """在指定编号的原生 <select> 下拉框中选择对应文本选项"""
    return _call("select", timeout=60, element_id=element_id, option_text=option_text)


def browser_scroll(direction: str = "down", pixels: int = 600) -> str:
    """模拟真人平滑滚动浏览网页"""
    return _call("scroll", timeout=60, direction=direction, pixels=pixels)


def browser_press_key(key: str) -> str:
    """模拟按下键盘按键（如 Enter、Escape、Tab、ArrowDown）"""
    return _call("press_key", timeout=60, key=key)


def browser_close() -> str:
    """关闭浏览器窗口（登录 Cookie 会自动保存在本地目录中）；worker 线程随之退出便于下次重启。"""
    global _worker_thread
    res = _call("close", timeout=30)
    with _worker_lock:
        _worker_thread = None
    return res
