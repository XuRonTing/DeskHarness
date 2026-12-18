![工欲善其事，必先利其器 — Local AI Workbench](assets/banner.svg)

# 本地智能工作台 (Local AI Workbench)

[English](README.md) ｜ [简体中文](README_zh.md)

![工作台主界面](assets/preview.png)

一个**本地优先**的个人 AI 工作台:Python 后端 + 单页 Web UI + 可选原生桌面壳(pywebview / WebView2)。通过 `llama.cpp` 直接驱动本地 GGUF 模型,用纯文本 Markdown/JSONL 保存长期记忆,并暴露一个可调用工具的智能体——能读写本地文件、执行 Shell、抓取网页、驱动浏览器——内建人工审批门禁管控危险操作。

> 一切都在你自己的机器上运行。核心体验不需要账号、不需要云端 API Key,也没有遥测。

---

## 功能特性

- **本地大模型运行时** —— 通过 `llama-server` 直接加载 GGUF 模型,可配置模型槽位(用批处理脚本运行时切换)、GPU 加速,并支持通过独立 mmproj 模型做多模态视觉。
- **工具调用智能体** —— 文件读写、Shell 执行、网页抓取/搜索、浏览器自动化、知识图谱渲染、长期记忆更新。
- **三档授权 + 自我学习** —— 工作区内常规编辑和只读命令直接执行;破坏性或对外操作(物理删除、杀进程、改系统配置、公开发布、支付下单)需要弹审批卡;关键路径缺失才请示。审批卡显示命令作用的确定性说明,并提供「以后同类免确认」的可选按钮。已授权命令族列在**全自动管理面板**里,带确定性风险分级(低/中/高),可单条或全部撤销——授权永远可回收。真正的灾难性命令(格式化磁盘、删系统目录)无论点过什么都不能加入全自动。
- **长对话不中断** —— 上下文占用到 70% 时主动滚动压缩,完整保留最近 6 轮(确定性、零延迟、不调 LLM),对文件路径和授权状态做硬保护。`llama-server` 偶发的 HTTP 500「tool call JSON 解析失败」会以一次精准重试自愈;畸形工具调用(如 `write_file` 缺 path/content)也不会崩溃。
- **持久化记忆** —— 精炼的英文画像、结构化事实账本、经验笔记,以及按需注入系统提示的「OS 协议」。会话快照在刷新和重启后都能续接。
- **Web UI** —— 温暖克制的单页界面:流式输出、轮次时间线、实时资源仪表盘、工具调用胶囊、审批卡、可收起侧栏。
- **分阶段实时速率** —— 第 4 个仪表盘会区分当前阶段:预填充(「吞字」,按字符估算)、思考与解码(「吐字」,按 token 计),并通过轻量 `GET /api/rate` 端点每 500ms 轮询,无需拉取完整状态即可实时更新。
- **健壮的消息队列** —— 任务运行中「发送」按钮自动变为「加入队列」(仅受运行时就绪门禁约束);⚡ 智能操作键在空闲时正常发送、运行中实时插话;连续入队严格保持队首顺序,刷新/重启后自动出队可正确恢复,不再卡在「即将执行」。
- **原生桌面壳** —— 把 Web UI 包进 pywebview 窗口,带真实启动进度条、单实例锁、自定义图标,以及一条控制桥——即使 Web 服务挂了也能重启后端。
- **安全设计** —— 确定性命令风险分类器(只读命令白名单 + 破坏动词/重定向黑名单)、人在回路审批、启动器 fail-loud 预检。

---

## 截图

**主工作台** —— 流式对话、实时资源仪表盘(GPU / 显存 / 内存 / 每秒吐字)、右侧能力/专家面板:

![主工作台](assets/preview.png)

侧栏可收成 76px 窄条,四个表盘竖排,对话区更宽,适合专注聊天或看长表格:

![收起侧栏的工作台](assets/preview-collapsed.png)

**全自动管理** —— 已获永久授权的命令族,带确定性风险分级(可按时筛选)和一键禁止:

![全自动管理面板](assets/auto-auth.png)

**审批门禁** —— 命令原文照常展示,作用说明辅助判断,提供三个选项(允许一次 / 拒绝 / 该命令族永久允许):

![审批卡](assets/approval-card.png)

> 审批卡是「人在回路」门禁的落点:智能体遇到删除、改系统配置、对外发布、支付等不可逆或对外可见的操作时,不会自作主张,而是把命令原样摊开、附上后端确定性生成的作用说明,交由你拍板。选「允许一次」只放行当前这条;选「该命令族永久允许」会记入上面的全自动清单(可随时撤销),同类命令以后不再打断你;危险命令不会出现第三个按钮。作用说明只是辅助,完整命令始终原样展示,防止诱导性描述骗授权。

**运行日志** —— 侧栏「运行日志」Tab,实时展示 llama、Web 服务、运行时三条线的输出,按来源着色:

![运行日志](assets/runtime-logs.png)

**内置终端** —— 顶栏「终端」打开的页面内交互式终端(ConPTY),黑底 ANSI 彩色,支持 cmd.exe / PowerShell,常驻进程不中断对话:

![内置终端](assets/terminal.png)

> 截图由脱敏后的界面配合模拟数据渲染,展示的是布局与功能,不代表真实机器指标或会话内容。

---

## 架构

```
desktop_app.py        原生桌面壳(pywebview + WebView2)、启动进度、单实例锁
web_server.py         FastAPI 服务:静态 UI、REST 端点、SSE 流式、生命周期看门狗
agent_core.py         智能体大脑:系统提示、工具注册表、记忆、授权、实时插话
runtime_manager.py    模型槽位、llama-server 进程管理、CUDA/后端配置
local_agent.py        最简 CLI 对话循环(无 Web UI)
browser_tool.py       基于 Playwright 的浏览器自动化
desktop_tool.py       操作系统级桌面控制辅助
terminal_manager.py   Shell 命令执行 + 风险分类
web_tool.py           网页抓取 / 搜索辅助
graphify_tool.py      知识图谱渲染
index.html            单页 Web UI(无需构建)
highlight.min.js / marked.umd.js / highlight-theme.css   第三方静态库
agent.ico             应用图标
```

请求链路:

```
[桌面壳 或 浏览器]
        |  HTTP / SSE
        v
[web_server.py] ----> [agent_core.py] ----> [工具] ----> 本地文件 / Shell / 网页 / 浏览器
        |                    |
        |                    +----> [记忆: agent_profile.md、事实账本、经验、OS 协议]
        +----> [runtime_manager.py] ----> [llama-server (本地 GGUF)]
```

---

## 快速开始

### 环境要求

- Windows(在 Windows 11 上实测),`PATH` 中有 Python 3.10+。
- 本地 GGUF 模型。运行时针对 `qwen4-35b` 和 `gemma4-26b` 槽位开发,但改好 `runtime_manager.py` 里的槽位配置后,任何兼容 GGUF 都能用。
- `llama-server` 可执行文件放在 `_runtime/llama/llama-server.exe`(不含在仓库内——从 `llama.cpp` release 下载)。
- Python 依赖:`fastapi`、`uvicorn`、`pywebview`、`playwright`(仅浏览器功能需要)、`pillow`、`requests`。

### 配置模型路径

发布出去的源码把机器相关的绝对路径替换成了占位符。首次运行前,在 `runtime_manager.py` / `agent_core.py` 里设置:

| 源码中的占位符 | 含义 | 示例 |
| --- | --- | --- |
| `AGENT_MODEL_DIR` | 你的 GGUF 模型所在目录 | `E:/models` 或 `./models` |
| `AGENT_HOME` | 工作台安装目录 | `.` |
| `USER_HOME` | 当前用户主目录 | 用 `Path.home()` |
| `PYTHON_EXE` | Python 解释器路径 | `python.exe` |

编辑 `runtime_manager.py` 里的 `MODEL_SLOTS` 字典,让每个槽位的 `model` / `mmproj` 指向你自己的 GGUF 文件。

### 启动

```bat
:: 仅 Web UI
python web_server.py

:: 原生桌面窗口
python desktop_app.py

:: 或者双击 start_desktop.bat / 启动工作台-直连版.bat
```

服务默认监听 `127.0.0.1:8765`。浏览器打开 `http://127.0.0.1:8765`,或让桌面壳自动打开。

运行时切换模型槽位:

```bat
切换模型.bat gemma4
```

---

## 配置参考

- **智能体身份 / 行为**:`agent_core.py` 里的系统提示(常驻浓缩「OS 协议」内核 + 按需加载全文)。配套的 `agent_os.md` 有意不随仓库发布——文件缺失时代码会优雅降级到基础规则。
- **记忆文件**(`agent_profile.md`、`fact_ledger.jsonl`、经验笔记、`session_state.json`)在运行时生成,已加入 git 忽略。它们包含用户专属数据,刻意排除在仓库之外。
- **授权策略**:三档规则和确定性命令分类器在 `agent_core.py` / `terminal_manager.py`。只读 Shell 命令走白名单;任何写入、删除、杀进程、改系统配置、对外发布都需要在 UI 里弹审批卡。

---

## 隐私与数据

本仓库**只包含源代码**。不含:

- 个人画像 / 身份文档
- 对话历史 / 会话快照
- 事实账本 / 向量缓存
- 运行日志
- 模型二进制 / 浏览器配置

以上文件都在本地运行时生成,并已列入 `.gitignore`。如果你 fork 本项目,分享前请先检查这些文件——它们可能含敏感个人信息。

---

## 许可证

MIT,详见 [LICENSE](LICENSE)。第三方库(`highlight.min.js`、`marked.umd.js`)保留各自的许可证和版权声明。

---

## 免责声明

这是一个个人、本地优先的实验项目。智能体能执行 Shell 命令并修改你机器上的文件。请仔细审阅审批卡,把危险操作保持在门禁之后,并且只在可信任的环境里运行。
