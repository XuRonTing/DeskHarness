import time
import random
import json
import ctypes
import threading
from pathlib import Path
import mss
import pyautogui
import pyperclip
from PIL import Image, ImageDraw, ImageFont, ImageChops, ImageStat

try:
    import uiautomation as auto
except ImportError:
    auto = None

# 开启 PyAutoGUI 物理急停保护：随时将鼠标甩向屏幕左上角 (0, 0) 可立即中断操作
pyautogui.FAILSAFE = True
pyautogui.PAUSE = 0.05

DESKTOP_SCREENSHOT_PATH = Path(".temp_images/desktop_latest.jpg").resolve()

# 缓存最近一次扫描的桌面控件映射：{element_id: {"name": str, "type": str, "rect": (l, t, r, b), "ctrl_obj": ...}}
_LAST_CONTROLS: dict[int, dict] = {}
# 最近一次 snapshot 锁定的目标窗口（供审批弹卡后把焦点还给 Chrome/雀魂，防按键打进工作台）
_LAST_TARGET_WIN = None
_LAST_TARGET_TITLE = ""

# uiautomation 的 COM 初始化是线程绑定的：FastAPI 线程池里每次调用可能换线程，
# 不先 CoInitialize 会报 [WinError -2147221008] 尚未调用 CoInitialize，UIA 控件树直接失效。
_tls = threading.local()


def _ensure_com() -> None:
    """每个执行桌面操控的线程首次进入时初始化 COM，幂等且失败不阻塞。"""
    if getattr(_tls, "com_ready", False):
        return
    try:
        ctypes.windll.ole32.CoInitialize(None)
        _tls.com_ready = True
    except Exception:
        pass

# ---- Agent S 机制：软件操作经验笔记（Procedural Memory）+ 帧差分缓存 ----
APP_PLAYBOOKS_PATH = Path("app_playbooks.json").resolve()
_PREV_FRAME_THUMB: Image.Image | None = None

# ---- 双擎自动分流：必须走视觉看图模式的自绘/游戏窗口关键词（vs.md 指南）----
VISUAL_APP_KEYWORDS = (
    "雀魂", "天凤", "麻将", "mahjong", "炉石", "hearthstone",
    "steam", "模拟器", "bluestacks", "mumu", "雷电", "game", "unity", "unreal",
)


def _human_delay(min_s: float = 0.35, max_s: float = 0.85):
    time.sleep(random.uniform(min_s, max_s))


def _detect_optimal_mode(window_title: str, controls_count: int, force_mode: str = "") -> str:
    """全自动判定操控模式：'vision'（看图）或 'tree_only'（无截图纯树）。
    优先级：显式 force_mode > 游戏/自绘标题词 > 控件树 <2 > 默认纯树。
    """
    m = (force_mode or "").strip().lower()
    if m in {"tree_only", "vision"}:
        return m
    title_l = (window_title or "").lower()
    if any(kw in title_l for kw in VISUAL_APP_KEYWORDS):
        return "vision"
    if controls_count < 2:
        return "vision"
    return "tree_only"


def _compute_screen_diff_ratio(prev_img: Image.Image | None, curr_img: Image.Image) -> float:
    """点击前后两帧缩略图平均像素变化百分比（0~100）；无前帧返回 -1.0。"""
    if prev_img is None:
        return -1.0
    try:
        a = prev_img.resize((320, 180)).convert("L")
        b = curr_img.resize((320, 180)).convert("L")
        mean_diff = ImageStat.Stat(ImageChops.difference(a, b)).mean[0]
        return round((mean_diff / 255.0) * 100.0, 2)
    except Exception:
        return -1.0


def _load_matching_playbooks(window_title: str) -> str:
    """按当前前景窗口标题唤醒历史操作经验笔记（最多 6 条）。"""
    if not window_title or not APP_PLAYBOOKS_PATH.exists():
        return ""
    try:
        data = json.loads(APP_PLAYBOOKS_PATH.read_text(encoding="utf-8"))
        title_lower = window_title.lower()
        matched = [
            f"- [{it.get('app_keyword', '')}] {it.get('tip', '')}"
            for it in data.get("playbooks", [])
            if it.get("app_keyword") and it["app_keyword"].lower() in title_lower
        ]
        return ("\n【本机历史操作经验笔记（Procedural Memory，已自动唤醒）】\n"
                + "\n".join(matched[-6:]) + "\n") if matched else ""
    except Exception:
        return ""


def save_app_playbook(app_keyword: str, tip: str) -> str:
    """记录某款桌面软件/网页的独家操作诀窍、自绘按钮坐标规律或避坑提示，供后续窗口自动唤醒。"""
    kw = (app_keyword or "").strip()
    clean_tip = (tip or "").strip()
    if not kw or not clean_tip:
        return "保存失败：app_keyword（窗口关键词）和 tip（操作经验）均不能为空。"
    try:
        data = {"playbooks": []}
        if APP_PLAYBOOKS_PATH.exists():
            try:
                data = json.loads(APP_PLAYBOOKS_PATH.read_text(encoding="utf-8"))
            except Exception:
                data = {"playbooks": []}
        playbooks = data.setdefault("playbooks", [])
        for it in playbooks:
            if it.get("app_keyword", "").lower() == kw.lower() and it.get("tip") == clean_tip:
                return f"该条针对【{kw}】的操作经验已存在，无需重复保存。"
        playbooks.append({"app_keyword": kw, "tip": clean_tip,
                          "updated_at": time.strftime("%Y-%m-%d %H:%M:%S")})
        APP_PLAYBOOKS_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        return f"✅ 已将针对【{kw}】的操作经验写入本地档案（共 {len(playbooks)} 条），下次进入该窗口将自动唤醒！"
    except Exception as e:
        return f"保存软件操作经验失败：{e}"


def _pick_target_monitor(sct, fg_win=None, monitor_index: int = -1) -> tuple[dict, int]:
    """
    智能选择要截取的显示器区域：
    - monitor_index == 0: 截取所有显示器拼接的虚拟全景桌面 (sct.monitors[0])
    - monitor_index >= 1: 截取指定的第 N 块物理显示器
    - monitor_index == -1 (默认): 自动识别前景窗口所在显示器；若未命中则回退到主显示器(origin=(0,0))
    返回: (monitor_dict, chosen_idx)
    """
    monitors = sct.monitors
    if monitor_index == 0:
        return monitors[0], 0
    if 1 <= monitor_index < len(monitors):
        return monitors[monitor_index], monitor_index

    # 1. 若有锁定窗口，按窗口中心点匹配其所在的物理显示器
    if fg_win is not None:
        try:
            r = fg_win.BoundingRectangle
            cx, cy = (r.left + r.right) // 2, (r.top + r.bottom) // 2
            for idx in range(1, len(monitors)):
                m = monitors[idx]
                if m["left"] <= cx < m["left"] + m["width"] and m["top"] <= cy < m["top"] + m["height"]:
                    return m, idx
        except Exception:
            pass

    # 2. 若未匹配到或只有 1 块屏，回退到主显示器（origin=(0,0)）
    for idx in range(1, len(monitors)):
        m = monitors[idx]
        if m["left"] == 0 and m["top"] == 0:
            return m, idx

    return monitors[1], 1


def _capture_and_mark_desktop(target_window_title: str = "", monitor_index: int = -1,
                              mode: str = "", reset_diff: bool = False) -> str:
    """
    截取指定或前景窗口所在 Windows 显示器画面，扫描可交互 UI 控件，
    在控件左上角绘制红色数字角标保存截图，返回显示器信息、窗口列表与控件清单。
    - mode: 'auto'(默认自动判定) / 'tree_only'(纯树) / 'vision'(看图)
    - reset_diff: True=主动查询（重置帧缓存，不做差分）；False=动作后截屏（做前后差分核验）
    """
    global _LAST_CONTROLS, _PREV_FRAME_THUMB, _LAST_TARGET_WIN, _LAST_TARGET_TITLE
    DESKTOP_SCREENSHOT_PATH.parent.mkdir(parents=True, exist_ok=True)
    _LAST_CONTROLS = {}

    # 1. 枚举可见顶层窗口并锁定目标窗口（包含所在显示器定位）
    visible_windows = []
    fg_win = None
    if auto is not None:
        try:
            root = auto.GetRootControl()
            for win in root.GetChildren():
                title = (win.Name or "").strip()
                if not title or win.IsOffscreen:
                    continue
                rect = win.BoundingRectangle
                if rect.width() < 80 or rect.height() < 60:
                    continue
                cx, cy = (rect.left + rect.right) // 2, (rect.top + rect.bottom) // 2
                visible_windows.append(f"{title[:38]} @({cx},{cy})")
                if target_window_title and target_window_title.lower() in title.lower():
                    fg_win = win
            if fg_win is None:
                fg_win = auto.GetForegroundControl()
        except Exception:
            fg_win = None

    # 2. 智能匹配并截取目标显示器（避免双屏环境下误截空副屏壁纸）
    with mss.MSS() as sct:
        total_screens = len(sct.monitors) - 1
        mon, chosen_idx = _pick_target_monitor(sct, fg_win=fg_win, monitor_index=monitor_index)
        sct_img = sct.grab(mon)
        img = Image.frombytes("RGB", sct_img.size, sct_img.bgra, "raw", "BGRX")

    mon_left, mon_top = mon["left"], mon["top"]
    img_w, img_h = img.size
    draw = ImageDraw.Draw(img, "RGBA")
    try:
        font = ImageFont.truetype("msyh.ttc", 14)
    except Exception:
        font = ImageFont.load_default()

    fg_title = "(未知前景窗口)"
    controls_lines = []

    # 3. 扫描目标窗口内的可交互控件（坐标自动换算为当前截图局部坐标绘图 + 全局坐标点击）
    if fg_win is not None and auto is not None:
        try:
            fg_title = (fg_win.Name or "").strip() or fg_title
            win_rect = fg_win.BoundingRectangle
            wl, wt = max(0, win_rect.left - mon_left), max(0, win_rect.top - mon_top)
            wr, wb = min(img_w - 1, win_rect.right - mon_left), min(img_h - 1, win_rect.bottom - mon_top)
            if wr > wl and wb > wt:
                draw.rectangle([wl, wt, wr, wb], outline=(37, 99, 235, 220), width=3)

            interactive_types = {
                "ButtonControl", "EditControl", "DocumentControl", "ListItemControl",
                "TabItemControl", "MenuItemControl", "CheckBoxControl", "RadioButtonControl",
                "ComboBoxControl", "HyperlinkControl", "TreeItemControl",
            }
            idx = 1
            queue = [(fg_win, 0)]
            visited = 0
            while queue and idx <= 75 and visited < 600:
                ctrl, depth = queue.pop(0)
                visited += 1
                if depth > 9:
                    continue
                try:
                    for ch in ctrl.GetChildren():
                        queue.append((ch, depth + 1))
                except Exception:
                    pass

                ctrl_type = getattr(ctrl, "ControlTypeName", "")
                if ctrl_type not in interactive_types:
                    continue
                try:
                    if ctrl.IsOffscreen or not ctrl.IsEnabled:
                        continue
                    r = ctrl.BoundingRectangle
                    w, h = r.width(), r.height()
                    if w < 8 or h < 8 or w > img_w * 0.95 or h > img_h * 0.9:
                        continue
                    # 全局屏幕中心坐标（供 PyAutoGUI 点击）
                    gx, gy = (r.left + r.right) // 2, (r.top + r.bottom) // 2
                    # 当前截图局部坐标（供画红框徽章）
                    lx, ly = r.left - mon_left, r.top - mon_top
                    if lx < 0 or ly < 0 or lx >= img_w or ly >= img_h:
                        continue

                    name = (ctrl.Name or "").replace("\r", " ").replace("\n", " ").strip()
                    if len(name) > 40:
                        name = name[:40] + "..."
                    short_type = ctrl_type.replace("Control", "")

                    _LAST_CONTROLS[idx] = {
                        "name": name or f"({short_type})",
                        "type": short_type,
                        "rect": (r.left, r.top, r.right, r.bottom),
                        "ctrl_obj": ctrl,   # 供 desktop_click 走 UIA InvokePattern 后台语义触发
                    }
                    controls_lines.append(f"[{idx}] <{short_type}> {name or '(无文字控件)'} @({gx},{gy})")

                    badge_text = str(idx)
                    bx, by = max(0, lx), max(0, ly)
                    bw = 10 + len(badge_text) * 8
                    bh = 18
                    draw.rectangle([bx, by, bx + bw, by + bh], fill=(220, 38, 38, 230))
                    draw.text((bx + 4, by + 1), badge_text, fill=(255, 255, 255, 255), font=font)
                    idx += 1
                except Exception:
                    continue
        except Exception:
            pass

    # 记录本轮锁定窗口：审批弹卡抢走焦点后，执行桌面动作前据此把焦点还回去。
    _LAST_TARGET_WIN = fg_win
    _LAST_TARGET_TITLE = fg_title

    # 4. 帧差分核验（agent_s）+ 模式自动判定（vs）——一次扫描同时产出两份指南要的信息
    if reset_diff:
        _PREV_FRAME_THUMB = None          # 主动查询：不把两次动作间的时间差算成"画面变化"
        diff_notice = ""
    else:
        diff_ratio = _compute_screen_diff_ratio(_PREV_FRAME_THUMB, img)
        _PREV_FRAME_THUMB = img.copy()
        if 0.0 <= diff_ratio < 0.35:
            diff_notice = (f"\n⚠️ 【动作核验警告：屏幕画面变化极微（变化率仅 {diff_ratio}%）】"
                           f"刚才的点击/按键可能未命中、坐标偏移或被遮挡！请调用 analyze_image 检查截图并调整坐标，切勿原地重复死循环。\n")
        elif diff_ratio >= 0.35:
            diff_notice = f"\n✅ 【动作核验通过：屏幕画面已发生变化（变化率 {diff_ratio}%）】\n"
        else:
            diff_notice = ""

    resolved_mode = _detect_optimal_mode(fg_title, len(controls_lines), force_mode=mode)
    if resolved_mode == "tree_only":
        mode_banner = ("【🤖 自动引擎决策：⚡ 无截图纯树模式（原生控件完整）】"
                       "已提取完整控件编号，严禁调用 analyze_image 看截图！"
                       "请直接凭下方 [编号] 调用 desktop_click / desktop_type 秒速执行！\n")
    else:
        mode_banner = ("【🤖 自动引擎决策：👁️ 视觉看图模式（游戏/自绘界面）】"
                       "底层无标准控件树，请立即调用 analyze_image 查看实时截图画面，"
                       "分析界面后用 desktop_click_xy 精准点击坐标！\n")

    # 缩放并保存带编号的实时桌面截图
    save_img = img.copy()
    save_img.thumbnail((1600, 1600))
    save_img.save(DESKTOP_SCREENSHOT_PATH, format="JPEG", quality=82)

    screen_tag = "全部显示器全景拼接 (monitor_index=0)" if chosen_idx == 0 else f"第 {chosen_idx}/{total_screens} 块显示器 (origin=({mon_left},{mon_top}), {img_w}x{img_h})"
    win_list_str = " | ".join(visible_windows[:14]) if visible_windows else "(未枚举到窗口)"
    playbook_notes = _load_matching_playbooks(fg_title)
    return (
        f"{mode_banner}\n"
        f"当前截取屏幕：{screen_tag}\n"
        f"当前锁定前景窗口：【{fg_title}】{diff_notice}{playbook_notes}"
        f"桌面所有可见窗口列表（含中心坐标）：{win_list_str}\n"
        f"带红框编号实时桌面截图已保存至：{DESKTOP_SCREENSHOT_PATH}\n"
        f"（提示：若本屏不是目标屏幕，可传入 monitor_index=1 / 2 / 3 切换显示器，或传入 monitor_index=0 截取全屏全景图；多屏下优先指定 window_title 或单屏编号，避免用 0 导致图片压扁）\n\n"
        f"【当前窗口可交互控件编号（可直接用于 desktop_click / desktop_type）】\n"
        f"{chr(10).join(controls_lines) if controls_lines else '(未提取到标准 UIA 控件，可能是自绘界面或桌面图标，可调用 analyze_image 查看截图后用 desktop_click_xy 点击坐标)'}"
    )


def get_desktop_control_desc(element_id: int) -> str:
    """查询指定编号桌面控件的描述（供高危操作审批拦截使用）"""
    info = _LAST_CONTROLS.get(int(element_id))
    if not info:
        return f"桌面控件 [{element_id}]"
    return f"<{info['type']}> {info['name']}"


def refocus_desktop_target() -> str:
    """执行桌面动作前把系统焦点切回 snapshot 锁定的目标窗口（Chrome / 雀魂等）。
    手动审批卡片点击后焦点会落回工作台，若不归还，回车/输入会敲进工作台自己。
    UIA SetActive + Win32 SetForegroundWindow 双保险，失败静默不阻塞动作。"""
    _ensure_com()
    global _LAST_TARGET_WIN
    if auto is None or _LAST_TARGET_WIN is None:
        return "无锁定窗口，跳过焦点归还"
    title = _LAST_TARGET_TITLE or "目标窗口"
    try:
        _LAST_TARGET_WIN.SetActive()
        _LAST_TARGET_WIN.SetFocus()
    except Exception:
        pass
    try:
        hwnd = int(getattr(_LAST_TARGET_WIN, "NativeWindowHandle", 0) or 0)
        if hwnd:
            ctypes.windll.user32.ShowWindow(hwnd, 9)
            ctypes.windll.user32.SetForegroundWindow(hwnd)
            time.sleep(0.2)
    except Exception:
        pass
    return f"焦点已归还：{title}"


def desktop_snapshot(window_title: str = "", monitor_index: int = -1, mode: str = "auto") -> str:
    """
    截取当前 Windows 桌面画面并提取前景窗口（或指定标题窗口）的可交互控件编号清单。
    - window_title: 可选，模糊匹配并前置激活指定标题的窗口；
    - monitor_index: 可选，-1=自动跟随目标窗口所在屏幕（默认），0=全景拼接，1/2/3=指定显示器；
    - mode: auto=按标题/控件数自动判定（默认）, tree_only=强制纯树, vision=强制看图。
    """
    _ensure_com()
    try:
        if window_title and auto is not None:
            root = auto.GetRootControl()
            for win in root.GetChildren():
                title = (win.Name or "").strip()
                if title and window_title.lower() in title.lower():
                    try:
                        win.SetActive()
                        win.SetFocus()
                        _human_delay(0.3, 0.6)
                    except Exception:
                        pass
                    break
        return _capture_and_mark_desktop(target_window_title=window_title, monitor_index=monitor_index,
                                          mode=mode, reset_diff=True)
    except Exception as e:
        return f"桌面截图与控件扫描失败：{e}"


def desktop_click(element_id: int, double_click: bool = False, right_click: bool = False) -> str:
    """模拟真人平滑移动鼠标并点击指定编号 [element_id] 的桌面软件控件"""
    _ensure_com()
    info = _LAST_CONTROLS.get(int(element_id))
    if not info:
        return f"错误：未找到编号 [{element_id}] 的桌面控件，请先调用 desktop_snapshot 刷新当前桌面编号。"

    # 原生控件优先后台语义触发（InvokePattern，不抢鼠标）；不支持则无缝回退下方鼠标点击
    if not double_click and not right_click:
        ctrl_obj = info.get("ctrl_obj")
        if ctrl_obj is not None:
            try:
                inv = ctrl_obj.GetInvokePattern()
                if inv is not None:
                    inv.Invoke()
                    _human_delay(0.35, 0.7)
                    return f"✅ 已通过无截图纯树后台语义触发 [{element_id}] {info['name']}（未抢占鼠标）。\n" + _capture_and_mark_desktop()
            except Exception:
                pass

    l, t, r, b = info["rect"]
    tx = int(l + (r - l) * random.uniform(0.35, 0.65))
    ty = int(t + (b - t) * random.uniform(0.35, 0.65))
    return desktop_click_xy(tx, ty, double_click=double_click, right_click=right_click)


def desktop_click_xy(x: int, y: int, double_click: bool = False, right_click: bool = False) -> str:
    """在桌面软件中按全局屏幕像素坐标点击（例如 (x, y)），适用于自绘界面与桌面图标。"""
    _ensure_com()
    try:
        pyautogui.moveTo(int(x), int(y), duration=random.uniform(0.18, 0.38))
        _human_delay(0.08, 0.2)
        if right_click:
            pyautogui.rightClick(int(x), int(y))
        elif double_click:
            pyautogui.doubleClick(int(x), int(y))
        else:
            pyautogui.click(int(x), int(y))
        _human_delay(0.5, 1.0)
        return _capture_and_mark_desktop()
    except Exception as e:
        return f"桌面坐标点击 ({x}, {y}) 执行失败：{e}"


def desktop_type(text: str, element_id: int = 0, press_enter: bool = False, clear_first: bool = True) -> str:
    """
    在桌面软件中安全输入中文文本（备份剪贴板 → 写入 → Ctrl+V → 还原剪贴板，中文零乱码）。
    - element_id: 可选，>0 时先点击该编号控件获取焦点；
    - press_enter: 是否在输入后按回车（等同发送/提交，系统会自动弹卡确认）。
    """
    _ensure_com()
    try:
        if element_id and int(element_id) > 0:
            info = _LAST_CONTROLS.get(int(element_id))
            if not info:
                return f"错误：未找到编号 [{element_id}] 的输入框控件，请先调用 desktop_snapshot。"
            l, t, r, b = info["rect"]
            tx = int(l + (r - l) * random.uniform(0.35, 0.65))
            ty = int(t + (b - t) * random.uniform(0.35, 0.65))
            pyautogui.moveTo(tx, ty, duration=random.uniform(0.15, 0.32))
            pyautogui.click(tx, ty)
            _human_delay(0.15, 0.3)

        if clear_first:
            pyautogui.hotkey("ctrl", "a")
            _human_delay(0.05, 0.12)
            pyautogui.press("backspace")
            _human_delay(0.05, 0.12)

        old_clip = ""
        try:
            old_clip = pyperclip.paste()
        except Exception:
            pass

        pyperclip.copy(str(text))
        _human_delay(0.08, 0.15)
        pyautogui.hotkey("ctrl", "v")
        _human_delay(0.15, 0.3)

        try:
            pyperclip.copy(old_clip)
        except Exception:
            pass

        if press_enter:
            _human_delay(0.15, 0.35)
            pyautogui.press("enter")
            _human_delay(0.5, 1.0)

        return _capture_and_mark_desktop()
    except Exception as e:
        return f"桌面文本输入失败：{e}"


def desktop_hotkey(keys: list[str]) -> str:
    """在桌面软件中按下组合快捷键（例如 ['ctrl', 's']、['alt', 'tab']、['enter']、['esc']）"""
    _ensure_com()
    try:
        clean_keys = [str(k).strip().lower() for k in (keys or []) if str(k).strip()]
        if not clean_keys:
            return "错误：未提供有效的按键列表。"
        _human_delay(0.1, 0.25)
        if len(clean_keys) == 1:
            pyautogui.press(clean_keys[0])
        else:
            pyautogui.hotkey(*clean_keys)
        _human_delay(0.4, 0.9)
        return _capture_and_mark_desktop()
    except Exception as e:
        return f"桌面快捷键 {keys} 执行失败：{e}"


def desktop_scroll(clicks: int = -500, x: int = 0, y: int = 0) -> str:
    """在桌面软件中滚动鼠标滚轮（负数向下滚动，正数向上滚动）"""
    _ensure_com()
    try:
        if x > 0 and y > 0:
            pyautogui.moveTo(int(x), int(y), duration=0.15)
        step = int(clicks) // 3 or int(clicks)
        for _ in range(3):
            pyautogui.scroll(step)
            time.sleep(random.uniform(0.08, 0.18))
        _human_delay(0.35, 0.7)
        return _capture_and_mark_desktop()
    except Exception as e:
        return f"桌面滚动失败：{e}"
