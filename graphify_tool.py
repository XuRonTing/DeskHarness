"""Graphify 知识图谱工作台封装（2026-12-16，按真实 CLI 源码级 help 修正）。

溯源依据（python -m graphify --help 实测，非指南自述）：
  - 全量/增量建图 = `graphify extract <path>`（自带增量 manifest gate，无需 --update）；
  - 纯代码零模型 = extract --code-only；
  - 语义后端 = --backend openai + OPENAI_BASE_URL/OPENAI_MODEL（自托管 llama.cpp 走 openai 兼容口）；
  - 本地 LLM 必须 --max-concurrency 1（help 明示 set 1 for local LLMs）；
  - 交互式图 html = `graphify export html`（extract 不直接产出 graph.html）；
  - 检索 = `graphify query "<keyword>"`（cwd 决定读哪个 graphify-out/graph.json）。

端口纠正：指南写 8080；2026-12-16 21:45 起改走 Ollama 11434（qwen4:35b），旧 llama.cpp 为 8085。
环境变量纠正：指南写 OPENAI_API_BASE，真实 CLI 读 OPENAI_BASE_URL + OPENAI_MODEL。
"""

import os
import subprocess
import sys
import webbrowser
from pathlib import Path

PYTHON_EXE = sys.executable

# 语义后端地址：2026-12-16 21:45 起主力为 Ollama(qwen4:35b, 11434/v1)；
# Qwen4 支持 graphify 要求的 structured output（Inkling 不支持，实测非法 JSON tool call）。
# 可用 GRAPHIFY_LLAMA_URL / GRAPHIFY_LLAMA_MODEL 环境变量覆盖。
LLAMA_BASE_URL = os.environ.get("GRAPHIFY_LLAMA_URL", "http://127.0.0.1:11434/v1")
LLAMA_MODEL = os.environ.get("GRAPHIFY_LLAMA_MODEL", "qwen4:35b")
GRAPH_TIMEOUT = 600          # extract 默认 api-timeout 600s，本地 16K 上下文需等
QUERY_TIMEOUT = 30


def _run(cmd: list[str], cwd: str, env: dict | None = None) -> tuple[int, str]:
    """统一子进程执行：返回 (returncode, 合并输出)。"""
    proc = subprocess.run(
        cmd, cwd=cwd, env=env, capture_output=True, text=True,
        timeout=GRAPH_TIMEOUT, encoding="utf-8", errors="replace",
    )
    return proc.returncode, (proc.stdout or "") + (proc.stderr or "")


def sync_knowledge_graph(
    folder_path: str,
    code_only: bool = False,
    open_browser: bool = True,
) -> str:
    """对目录建图（首次全量 / 再次增量），导出 graph.html + GRAPH_REPORT.md。

    - code_only=True：纯本地 Tree-sitter AST，零 LLM 调用，秒级完成；
    - code_only=False：对接本机 llama-server 提取文档概念，串行调用避免抢算力；
    - extract 自带增量 manifest gate，未改动文件自动跳过，无需 --update。
    """
    target = Path(folder_path).expanduser().resolve()
    if not target.exists() or not target.is_dir():
        return f"错误：目标文件夹不存在 -> {target}"

    out_dir = target / "graphify-out"
    is_incremental = (out_dir / "graph.json").exists()

    env = os.environ.copy()
    # 真实 CLI 读 OPENAI_BASE_URL / OPENAI_MODEL（不是指南写的 OPENAI_API_BASE）
    env["OPENAI_BASE_URL"] = LLAMA_BASE_URL
    env["OPENAI_MODEL"] = LLAMA_MODEL
    # graphify openai 后端强制要求 OPENAI_API_KEY 非空（实测报 "requires OPENAI_API_KEY to be set"）；
    # 本机 llama.cpp 不校验 key，用占位值即可。
    env["OPENAI_API_KEY"] = os.environ.get("GRAPHIFY_LLAMA_KEY", "local-no-key")

    try:
        cmd = [PYTHON_EXE, "-m", "graphify", "extract", str(target),
               "--max-concurrency", "1", "--api-timeout", "600"]
        if code_only:
            cmd.append("--code-only")           # 本地 AST，零 API key
        else:
            # 自托管 llama.cpp 走 OpenAI 兼容口。
            # --no-cluster：跳过 LLM 社区命名——实测默认聚类会对每个社区多轮调 LLM，
            #   本地 5~6 t/s 下每轮 ~10 分钟，2 篇短文就跑 20 分钟无结果（架构性错配）。
            # 仍需模型支持 graphify 的 structured-output/tool-call：实测 Inkling 会输出
            #   非法 JSON tool call → llama-server 返回 500 "Failed to parse tool call arguments"
            #   → graphify 报 Connection error。Qwen4 等支持 structured output 的模型更合适。
            cmd += ["--backend", "openai", "--no-cluster"]

        rc, output = _run(cmd, cwd=str(target), env=env)
        # code_only 时 extract 写 graph.json；交互式 html 需单独导出
        if rc != 0:
            return f"Graphify extract 失败（退出码 {rc}）：\n{output.strip()[-800:]}"

        export_cmd = [PYTHON_EXE, "-m", "graphify", "export", "html"]
        erc, eout = _run(export_cmd, cwd=str(target), env=env)
        if erc != 0:
            return f"Graphify 建图成功但 html 导出失败（退出码 {erc}）：\n{eout.strip()[-500:]}"

        html_file = out_dir / "graph.html"
        report_file = out_dir / "GRAPH_REPORT.md"
        if open_browser and html_file.exists():
            try:
                webbrowser.open(html_file.as_uri())
            except Exception:
                pass

        preview = ""
        if report_file.exists():
            preview = report_file.read_text(encoding="utf-8", errors="ignore")[:1200]
        mode = "增量同步（仅解析新增/改动文件）" if is_incremental else "全量初始化建图"
        return (
            f"✅ Graphify 知识图谱{mode}完成！\n"
            f"- 目标目录：{target}\n"
            f"- 交互式星系图：{html_file}\n"
            f"- 结构摘要：{report_file}\n\n"
            f"【图谱核心枢纽摘要】\n{preview or '(已生成 graph.html，浏览器可查看完整节点关系)'}"
        )
    except subprocess.TimeoutExpired:
        return f"错误：对 {target} 建图超时（>{GRAPH_TIMEOUT}s），可尝试 code_only=True 仅走本地 AST。"
    except Exception as e:
        return f"Graphify 异常：{e}"


def query_knowledge_graph(folder_path: str, keyword: str) -> str:
    """在已建图谱中做 BFS 检索（真实 CLI: graphify query）。cwd 决定读哪个 graphify-out。"""
    target = Path(folder_path).expanduser().resolve()
    if not (target / "graphify-out" / "graph.json").exists():
        return f"提示：{target} 尚未建图，请先调用 sync_knowledge_graph。"
    try:
        cmd = [PYTHON_EXE, "-m", "graphify", "query", str(keyword),
               "--budget", "2000", "--depth", "2"]
        rc, output = _run(cmd, cwd=str(target))
        out = output.strip()
        return out[:2500] if out else f"未在图谱中检索到与「{keyword}」相关的节点。"
    except Exception as e:
        return f"图谱检索失败：{e}"
