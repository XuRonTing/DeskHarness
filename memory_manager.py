"""轻量版 Hindsight 长期记忆引擎（Retain / Recall / Reflect 三动词）。

设计约束（ logic-first 溯源）：
  1. 零 PostgreSQL、零向量库、零显存：纯明文 long_term_memory.json + 原子写。
  2. 三分类借鉴 Hindsight：mental_models（反思晋升的铁律）/ world_facts（客观事实）/
     experience_facts（踩坑经验）。前者的优先级恒高于后两者。
  3. Recall 严格限长：默认 900 字符（调用方传入），绝不挤占 32K 上下文。
  4. Reflect 阈值不写死：由调用方 agent_core 用 RECENT_TURNS_KEEP * 4 注入，
     本模块只提供 set_reflect_threshold/should_reflect，避免循环 import。
  5. 去重阈值为具名常量并注明推导：中文短文本相似度取 0.82 是保守值——
     误合并会永久丢失一条事实（不可逆），漏合并只是多留一条（可再清理），故宁漏勿误。
"""

from __future__ import annotations

import json
import re
import threading
from datetime import date
from difflib import SequenceMatcher
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
MEMORY_FILE = BASE_DIR / "long_term_memory.json"

# ---- 具名阈值/常量：均有推导，禁止散落的 magic number ----
MEMORY_PROMPT_MAX_CHARS = 900          # 文档指定：Recall 注入上限，绝不挤占 32K 上下文
FACT_MAX_CHARS = 60                    # 文档指定：单条精炼经验 ≤60 字
SIMILARITY_MERGE_THRESHOLD = 0.82      # 中文短文本保守去重值：宁漏勿误（误合并不可逆）
MIN_FACT_CHARS = 2                     # 少于 2 字无信息量，拒绝写入
_BLOCK_TITLE = "【跨会话永久记忆 · 行动前必读】"

_lock = threading.RLock()
_reflect_threshold: int | None = None  # 由 agent_core 注入；未注入时 should_reflect 恒 False


def _empty() -> dict:
    return {"mental_models": [], "world_facts": [], "experience_facts": []}


def _load() -> dict:
    """读盘容错：文件缺失返回空结构；损坏时保留原文到 .corrupt 旁文件再重建，绝不静默吞数据。"""
    if not MEMORY_FILE.exists():
        return _empty()
    try:
        data = json.loads(MEMORY_FILE.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("根节点不是对象")
    except Exception as exc:
        corrupt = MEMORY_FILE.with_suffix(".json.corrupt")
        try:
            corrupt.write_text(MEMORY_FILE.read_text(encoding="utf-8", errors="replace"), encoding="utf-8")
        except Exception:
            pass
        print(f"[memory] long_term_memory.json 损坏（{exc}），原文已保留至 {corrupt.name}，本次按空记忆继续")
        return _empty()
    out = _empty()
    for key in out:
        val = data.get(key)
        if isinstance(val, list):
            out[key] = val
    return out


def _save(data: dict) -> None:
    """原子写：tmp.replace，杜绝并发/中断造成半截 JSON。"""
    tmp = MEMORY_FILE.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(MEMORY_FILE)


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip()


def _similarity(a: str, b: str) -> float:
    return SequenceMatcher(None, a, b).ratio()


def set_reflect_threshold(n: int | None) -> None:
    """由 agent_core 注入阈值（RECENT_TURNS_KEEP * 4）。本模块不自己 import agent_core，避免循环依赖。"""
    global _reflect_threshold
    _reflect_threshold = int(n) if n and int(n) > 0 else None


def should_reflect() -> bool:
    """碎片条目数达到阈值才触发反思；阈值未注入时恒 False（独立调用/自检不误触发）。"""
    if _reflect_threshold is None:
        return False
    data = _load()
    total = len(data.get("world_facts", [])) + len(data.get("experience_facts", []))
    return total >= _reflect_threshold


def _next_id(items: list, prefix: str) -> str:
    """从现有最大序号推导，不用时间戳/随机，避免 id 漂移与重复。"""
    nums = []
    for it in items:
        m = re.fullmatch(rf"{re.escape(prefix)}_(\d+)", str(it.get("id", "")))
        if m:
            nums.append(int(m.group(1)))
    return f"{prefix}_{max(nums) + 1 if nums else 1}"


def retain_memory(category: str, fact: str) -> str:
    """动词② Retain：写入一条 world/experience 事实，相似度命中则只加 hits、刷新时间。

    返回人类可读结果，供工具直接回给模型。免审批自动执行（无外部副作用）。
    """
    cat = str(category or "").strip().lower()
    if cat not in ("world", "experience"):
        return f"写入失败：category 必须是 'world' 或 'experience'，收到 '{category}'。"
    text = _clean(fact)
    if len(text) < MIN_FACT_CHARS:
        return f"写入失败：内容过短（至少 {MIN_FACT_CHARS} 字）。"
    if len(text) > FACT_MAX_CHARS:
        return f"写入失败：内容 {len(text)} 字超过 {FACT_MAX_CHARS} 字上限，请精简后重试。"

    with _lock:
        data = _load()
        key = "world_facts" if cat == "world" else "experience_facts"
        items = data[key]
        best, best_score = None, 0.0
        for it in items:
            score = _similarity(text, _clean(it.get("text", "")))
            if score > best_score:
                best, best_score = it, score
        today = date.today().isoformat()
        if best is not None and best_score >= SIMILARITY_MERGE_THRESHOLD:
            best["hits"] = int(best.get("hits", 0)) + 1
            best["updated_at"] = today
            _save(data)
            return (f"已强化既有记忆（相似度 {best_score:.2f}，命中 {best['hits']} 次）："
                    f"{best.get('text', '')}")
        prefix = "wf" if cat == "world" else "ef"
        items.append({
            "id": _next_id(items, prefix),
            "text": text,
            "hits": 1,
            "updated_at": today,
        })
        _save(data)
    return f"已沉淀一条{'客观事实' if cat == 'world' else '踩坑经验'}：{text}"


def format_memory_for_prompt(max_chars: int = MEMORY_PROMPT_MAX_CHARS) -> str:
    """动词① Recall：按优先级 + hits 降序注入，严格不超过 max_chars 字符。

    mental_models 恒优先完整注入（最高优先级铁律）；剩余预算给 world/experience。
    无记忆时返回空串（零 token 开销）。
    """
    data = _load()
    models = [_clean(x) for x in data.get("mental_models", []) if _clean(x)]
    facts = list(data.get("world_facts", [])) + list(data.get("experience_facts", []))
    facts.sort(key=lambda x: (int(x.get("hits", 0)), str(x.get("updated_at", ""))), reverse=True)

    lines: list[str] = []
    if models:
        lines.append("【心智铁律 · 最高优先级】")
        lines.extend(f"- {m}" for m in models)
    if facts:
        lines.append("【事实与经验 · 按命中频次】")
        lines.extend(f"- {_clean(f.get('text', ''))}" for f in facts if _clean(f.get("text", "")))

    if not lines:
        return ""

    # 标题也计入预算：整个注入区块严格 ≤ max_chars，而非只有正文
    budget = max(0, int(max_chars) - len(_BLOCK_TITLE) - 1)
    kept: list[str] = []
    for line in lines:
        # 按整行取舍：预算不足立即停止，绝不截断半个条目造成语义残缺
        if sum(len(x) + 1 for x in kept) + len(line) > budget:
            break
        kept.append(line)
    if not kept:
        return ""
    body = "\n".join(kept)
    result = _BLOCK_TITLE + "\n" + body
    return result[: int(max_chars)]


def _normalize_reflect_result(raw: object, data: dict) -> dict | None:
    """校验反思结果：字段/类型/条数全合法才采纳，否则返回 None 保留原数据不破坏。"""
    if not isinstance(raw, dict):
        return None
    out = _empty()
    for key in out:
        val = raw.get(key, [])
        if not isinstance(val, list):
            return None
        if key == "mental_models":
            out[key] = [_clean(x) for x in val if _clean(x)]
        else:
            for it in val:
                if not isinstance(it, dict) or not _clean(it.get("text", "")):
                    return None
                out[key].append({
                    "id": "",  # 反思后重新编号，杜绝旧 id 残留
                    "text": _clean(it["text"])[:FACT_MAX_CHARS],
                    "hits": max(1, int(it.get("hits", 1) or 1)),
                    "updated_at": date.today().isoformat(),
                })
    for key, prefix in (("world_facts", "wf"), ("experience_facts", "ef")):
        for i, it in enumerate(out[key], 1):
            it["id"] = f"{prefix}_{i}"
    # 反思只允许压缩、不允许膨胀（防模型幻觉批量灌水）
    old_total = sum(len(data[k]) for k in out)
    new_total = sum(len(out[k]) for k in out)
    if new_total > old_total or new_total == 0:
        return None
    return out


def reflect_and_consolidate(summarizer) -> tuple[bool, str]:
    """动词③ Reflect：把碎片交给 summarizer 合并去重、晋升铁律，成功后原子替换。

    summarizer(prompt: str) -> str：由 agent_core 注入本地模型调用；本模块不碰 LLM，
    保持零额外依赖、可独立自检。任何异常都吞在返回值里——记忆反思失败绝不影响主对话。
    """
    data = _load()
    total = len(data["world_facts"]) + len(data["experience_facts"])
    if total == 0:
        return False, "无碎片可反思"

    lines = ["你是长期记忆整理器。把下列碎片合并去重、剔除过时项，并把被反复验证（hits 高）的经验晋升为心智铁律。",
             "只输出 JSON，不要解释，格式：{\"mental_models\":[\"...\"],\"world_facts\":[{\"text\":\"...\",\"hits\":N}],\"experience_facts\":[{\"text\":\"...\",\"hits\":N}]}",
             "每条 text ≤60 字；总数只能减少不能增加；无内容的分类给空数组。",
             "【现有心智铁律】"]
    lines += [f"- {_clean(x)}" for x in data["mental_models"]]
    lines.append("【客观事实】")
    lines += [f"- {_clean(x.get('text',''))} (hits={x.get('hits',1)})" for x in data["world_facts"]]
    lines.append("【踩坑经验】")
    lines += [f"- {_clean(x.get('text',''))} (hits={x.get('hits',1)})" for x in data["experience_facts"]]

    try:
        raw = summarizer("\n".join(lines))
        if isinstance(raw, str):
            m = re.search(r"\{[\s\S]*\}", raw)
            parsed = json.loads(m.group(0) if m else raw)
        else:
            parsed = raw
    except Exception as exc:
        return False, f"反思调用失败（碎片已保留，下次再试）：{exc}"

    normalized = _normalize_reflect_result(parsed, data)
    if normalized is None:
        return False, "反思结果校验未通过（碎片已保留，下次再试）"
    with _lock:
        _save(normalized)
    return True, (f"反思完成：碎片 {total} 条 → {sum(len(normalized[k]) for k in normalized)} 条，"
                  f"心智铁律 {len(normalized['mental_models'])} 条")
