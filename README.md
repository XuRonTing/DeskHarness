![工欲善其事，必先利其器 — Local AI Workbench](assets/banner.svg)

# Local AI Workbench

[English](README.md) ｜ [简体中文](README_zh.md)

![Local AI Workbench UI](assets/preview.png)

A lightweight, local-first **OS & GUI Agent Harness** engineered for 16GB consumer GPUs and native Windows: a Python backend, a single-page web UI, and an optional native desktop shell (pywebview / WebView2). It runs a local GGUF model through `llama.cpp` (with an optional Ollama-compatible slot), keeps long-term memory in plain Markdown/JSONL files, and exposes a tool-calling agent that can read/write local files, run shell commands, browse the web, and drive a browser — with a built-in human-approval gate for risky actions.

> Everything runs on your own machine. No account, no cloud API key, and no telemetry are required for the core experience.

---

## Why local-first, and what makes this different

Most agent harnesses assume a cloud API with a large context and a sandboxed Linux container. This project is built around the opposite constraint: **a single consumer GPU (~16GB VRAM), the native Windows desktop, and data that never has to leave the machine.**

- **MoE layer offloading on one GPU** — `llama.cpp` slot config splits a MoE model across VRAM and system RAM (e.g. 35B-A3B with `n_gpu_layers=99`, expert weights streamed from RAM), with a separate `mmproj` for local vision. A 32K context is sustained by a deterministic 70%-threshold rolling compression that keeps the latest 6 turns intact.
- **On-demand tool mounting** — under the same 32K window, `select_active_tools()` picks a subset of the tool schemas from the latest user input and recent tool-call history using pure rule matching (millisecond-level, no extra model inference), keeping the steady-state schema footprint small instead of mounting every tool every turn.
- **Three-tier structured memory** — long-term state is persisted and retrieved on demand across `fact_ledger.jsonl` (confirmed facts), `agent_profile.md` (user profile), and `lessons_learned.md` (lessons / pitfall rules), each with its own budget so the window is not bloated by history that is not needed this turn.
- **Retain / Recall / Reflect memory engine** — a lightweight long-term memory module (`memory_manager.py`) records durable facts (**retain**), surfaces the relevant ones into the prompt on demand (**recall**), and consolidates fragments into higher-level entries when a budget-derived threshold is crossed (**reflect**). The reflection threshold is computed from `RECENT_TURNS_KEEP * 4` — derived from config, never a hardcoded magic number.
- **Dual-engine desktop control** — standard windows and web pages are driven through a **zero-screenshot UIA control tree** (millisecond-level, no focus stealing); self-drawn or visual-only surfaces fall back to screenshots plus **before/after pixel-diff verification**, backed by a procedural-memory ledger (`app_playbooks.json`) of per-app operation tips.
- **Deterministic safety gate** — a command-risk classifier with a read-only allowlist and a destructive-verb/redirect blocklist; inline Python is checked by an **AST whitelist with hard deny** before it runs. Risky or outbound actions require an in-UI approval card.
- **Local execution, optional cloud coaching (off by default)** — the local agent is the executor. A cloud advisor gateway exists but is **explicitly mention-only and disabled by default**; all outbound text is sanitized, thresholds come from config formulas (no hardcoded numbers), and an offline/misconfigured advisor degrades to local-only without blocking.
- **Resumable streaming (Scheme A)** — job events are persisted with sequence numbers and replayed on reconnect, so a page refresh or restart resumes the exact state instead of losing the in-flight task.

---

## Features

- **Local LLM runtime** — load GGUF models directly via `llama-server`, with configurable model slots (switch at runtime via a batch script), GPU offload, and optional multimodal (vision) support through a separate mmproj model.
- **Tool-calling agent** — file read/write, shell execution, web fetch/search, browser automation, knowledge-graph rendering, and long-term memory updates.
- **Three-tier authorization + self-learning** — routine in-workspace edits and read-only commands run directly; destructive or outbound actions (physical delete, process kill, system config change, publishing, payment) require an in-UI approval card; critical-path failures ask the user. Approval cards show a deterministic description of each command's purpose, and offer an opt-in "allow this command family permanently" button. Granted families are listed in a **full-auto management panel** with deterministic risk grading (low/medium/high) and per-item or blanket revocation — authorization is always reversible. Truly catastrophic commands (disk format, deleting system directories) can never be auto-allowed, no matter what was clicked.
- **Resilient long conversations** — proactive rolling compression at a 70% context threshold keeps the most recent 6 turns intact (deterministic, zero-latency, no LLM call), with hard protection for file paths and authorization state. Occasional `llama-server` HTTP 500 "Failed to parse tool call arguments as JSON" errors self-heal with a single targeted retry, and malformed tool calls (e.g. `write_file` missing path/content) are handled without crashing.
- **Persistent memory** — a concise English profile, a structured fact ledger, lesson notes, and an on-demand "OS protocol" injected into the system prompt. Conversation snapshots survive refresh and restart.
- **Web UI** — a warm, minimal, single-page interface with streaming output, a turn timeline, live resource gauges, tool-call capsules, approval cards, and a collapsible side panel.
- **Phase-aware live throughput** — the 4th gauge reflects the current phase: prefill ("input", estimated from characters), thinking, and decode ("output", measured in tokens), refreshed every 500ms via a lightweight `GET /api/rate` endpoint — no need to fetch the full status payload.
- **Resilient message queue** — while a task is running, the send button turns into "Join queue" (gated only by runtime readiness); the smart action (⚡) sends normally when idle and steers the running task when busy; consecutive messages keep strict head-of-line order, and auto-flush recovers correctly after a refresh/restart instead of getting stuck at "about to run".
- **Native desktop shell** — wraps the web UI in a pywebview window with a real boot-progress bar, single-instance lock, custom icon, and a control bridge that can restart the backend even when the web service is down.
- **Safety by design** — deterministic command-risk classifier (allowlist for read-only commands, blocklist for destructive verbs/redirects), human-in-the-loop approval, and fail-loud preflight checks in launchers.

---

## Screenshots

**Main workbench** — streaming chat, real-time resource gauges (GPU / VRAM / RAM / tokens-per-second), and a capability/expert panel:

![Main workbench](assets/preview.png)

The side panel collapses to a 76px rail with the four gauges stacked vertically, widening the chat area — ideal for focused conversations or wide tables:

![Main workbench with side panel collapsed](assets/preview-collapsed.png)

**Full-auto management** — command families granted permanent approval, with deterministic risk grading (filterable by level) and one-click revocation:

![Full-auto management panel](assets/auto-auth.png)

**Approval gate** — the command is shown verbatim, a deterministic purpose note explains it, and three choices are offered (allow once / deny / allow this family permanently):

![Approval card](assets/approval-card.png)

> The approval card is where "human in the loop" lands: for irreversible or outward-visible actions (deletes, system-config changes, publishing, payments), the agent doesn't act on its own. It lays out the command verbatim with a backend-generated purpose note and hands the decision to you. "Allow once" passes only the current command; "allow this family permanently" records it in the full-auto list above (revocable anytime) so similar commands stop interrupting you. Dangerous commands never show the third button. The purpose note is only an aid — the full command stays visible verbatim, so a persuasive description can't smuggle in consent.

**Runtime logs** — the "Logs" side tab streams output from llama, the web service, and the runtime, color-coded by source:

![Runtime logs](assets/runtime-logs.png)

**Built-in terminal** — an in-page interactive terminal (ConPTY) opened from the top bar, with ANSI colors and cmd.exe / PowerShell support; long-running processes don't interrupt the conversation:

![Built-in terminal](assets/terminal.png)

> Screenshots are rendered from the sanitized UI with simulated data; they show layout and features, not real machine metrics or conversation history.

---

## Architecture

```
desktop_app.py        Native desktop shell (pywebview + WebView2), boot progress, singleton lock
web_server.py         FastAPI server: static UI, REST endpoints, SSE streaming, lifecycle watchdog
agent_core.py         Agent brain: system prompt, tool registry, memory, authorization, steering
runtime_manager.py    Model slots, llama-server process management, CUDA/backend config
local_agent.py        Minimal CLI conversation loop (no web UI)
browser_tool.py       Playwright-based browser automation
desktop_tool.py       OS-level desktop control helpers
terminal_manager.py   Shell command execution with risk classification
web_tool.py           Web fetch / search helpers
graphify_tool.py      Knowledge-graph rendering
index.html            Single-page web UI (no build step)
highlight.min.js / marked.umd.js / highlight-theme.css   Vendored static libraries
agent.ico             Application icon
```

Request flow:

```
[Desktop shell or browser]
        |  HTTP / SSE
        v
[web_server.py] ----> [agent_core.py] ----> [tools] ----> local FS / shell / web / browser
        |                    |
        |                    +----> [memory: agent_profile.md, fact ledger, lessons, OS protocol]
        +----> [runtime_manager.py] ----> [llama-server (local GGUF)]
```

---

## Quick start

### Requirements

- Windows (tested on Windows 11) with Python 3.10+ on `PATH`.
- A local GGUF model. The runtime was developed against `qwen4-35b` and `gemma4-26b` slots, but any compatible GGUF works after you edit the slot config in `runtime_manager.py`.
- `llama-server` binary placed under `_runtime/llama/llama-server.exe` (not included — download from a `llama.cpp` release).
- Python packages: `fastapi`, `uvicorn`, `pywebview`, `playwright` (only for browser features), `pillow`, `requests`.

### Configure model paths

The published source replaces machine-specific absolute paths with placeholders. Before first run, set them in `runtime_manager.py` / `agent_core.py`:

| Placeholder in source | Meaning | Example |
| --- | --- | --- |
| `AGENT_MODEL_DIR` | Directory holding your GGUF models | `E:/models` or `./models` |
| `AGENT_HOME` | Workbench installation directory | `.` |
| `USER_HOME` | Current user home directory | use `Path.home()` |
| `PYTHON_EXE` | Python interpreter path | `python.exe` |

Edit the `MODEL_SLOTS` dictionary in `runtime_manager.py` so each slot's `model` / `mmproj` points at your own GGUF files.

### Launch

```bat
:: Web UI only
python web_server.py

:: Native desktop window
python desktop_app.py

:: Or double-click start_desktop.bat / 启动工作台-直连版.bat
```

The server listens on `127.0.0.1:8765` by default. Open `http://127.0.0.1:8765` in a browser, or let the desktop shell open it for you.

Switch the active model slot at runtime:

```bat
切换模型.bat gemma4
```

---

## Configuration reference

- **Agent identity / behavior**: the system prompt in `agent_core.py` (injected compact "OS protocol" core + on-demand full file). The companion `agent_os.md` file is intentionally not shipped — the code degrades gracefully to base rules if it is absent.
- **Memory files** (`agent_profile.md`, `fact_ledger.jsonl`, `lesson notes`, `session_state.json`) are created at runtime and are git-ignored. They contain user-specific data and are deliberately excluded from this repository.
- **Authorization policy**: the three-tier rules and the deterministic command classifier live in `agent_core.py` / `terminal_manager.py`. Read-only shell commands are allowlisted; any write, delete, process-kill, system-config change, or outbound publish requires an approval card in the UI.

---

## Privacy & data

This repository contains **source code only**. It does not include:

- personal profile / identity documents
- conversation history or session snapshots
- fact ledger / vector caches
- runtime logs
- model binaries or browser profiles

All such files are generated locally at runtime and are listed in `.gitignore`. If you fork this project, review those files before sharing them — they can contain sensitive personal data.

---

## License

MIT — see [LICENSE](LICENSE). The vendored libraries (`highlight.min.js`, `marked.umd.js`) keep their own licenses and copyright notices.

---

## Disclaimer

This is a personal, local-first experiment. The agent can execute shell commands and modify files on your machine. Review approval cards carefully, keep risky operations gated, and run it only in an environment you trust.
