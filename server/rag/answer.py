"""抗幻觉问答：强制依据检索片段作答，并做引用 / 数值双重校验（Guardrails）。

输出事件流：
  status → sources → token* → guard → done
前端据此实现"思考过程 + 打字机 + 证据卡片"的完整体验。
"""
from __future__ import annotations

import re
from typing import AsyncIterator

from .. import db, llm
from . import hybrid, text_utils as tu

SYSTEM_PROMPT = """你是 ScholarAgent，一名严谨的学术文献助手。回答必须遵守：
1. 只能依据【文献片段】中的内容作答，禁止引入片段之外的知识、常识或猜测。
2. 每个结论句后必须标注来源编号，例如 [S1]、[S2]，编号必须来自给定片段。
3. 若片段不足以回答，直接回答“无法从当前文献库中找到明确依据”，并说明缺少哪类信息；禁止编造。
4. 涉及数值（超参数 β1/β2、学习率、批大小、GPU 型号与数量、BLEU/准确率等）必须与片段逐字一致，不得换算或近似。
5. 多篇文献对比时，使用 Markdown 表格，并在单元格内标注来源编号。
6. 使用简体中文，先给结论，再给分点依据，不要输出空泛的套话。"""

NUM_RE = re.compile(r"(?<![A-Za-z])\d+(?:[.,]\d+)?\s*(?:%|B|M|K|亿|万)?")
CITE_RE = re.compile(r"\[S[\d,\sS]+\]")


def cited_indices(text: str) -> list[int]:
    """解析 [S1] / [S1, S2] / [S1,S2] 等写法，返回全部引用编号。"""
    out: list[int] = []
    for block in CITE_RE.findall(text or ""):
        out.extend(int(n) for n in re.findall(r"\d+", block))
    return out


async def answer_stream(
    question: str,
    paper_ids: list[str] | None = None,
    history: list[dict] | None = None,
    k: int | None = None,
) -> AsyncIterator[dict]:
    question = (question or "").strip()
    if not question:
        yield {"type": "error", "message": "问题不能为空"}
        return

    yield {"type": "status", "stage": "retrieve", "message": "混合检索：向量 + BM25 双路召回…"}
    try:
        hits = await hybrid.retrieve(question, k=k, paper_ids=paper_ids)
    except Exception as exc:  # noqa: BLE001
        yield {"type": "error", "message": f"检索失败：{type(exc).__name__}: {exc}"}
        return

    if not hits:
        yield {"type": "done", "answer": "当前文献库中没有可检索的内容，请先上传并解析 PDF 文献。",
               "sources": [], "guard": [], "confidence": 0.0}
        return

    context, used_hits = hybrid.context_block(hits)
    if not used_hits:
        yield {"type": "done", "answer": "检索到片段但上下文预算为空，请缩小问题范围后重试。",
               "sources": [], "guard": [], "confidence": 0.0}
        return
    sources = [_source(i, h) for i, h in enumerate(used_hits, start=1)]
    yield {"type": "sources", "sources": sources}

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for turn in (history or [])[-6:]:
        if turn.get("role") in ("user", "assistant") and turn.get("content"):
            messages.append({"role": turn["role"], "content": str(turn["content"])[:2000]})
    messages.append({
        "role": "user",
        "content": f"【文献片段】\n{context}\n\n【问题】\n{question}\n\n请严格依据片段作答并标注 [S#]。",
    })

    yield {"type": "status", "stage": "generate", "message": "正在基于证据生成回答…"}
    full = ""
    fallback = ""
    try:
        async for token in llm.stream_chat(messages, temperature=0.15):
            full += token
            yield {"type": "token", "text": token}
    except Exception as exc:  # noqa: BLE001
        # 模型不可用时不让用户空手而归：退化为可溯源的抽取式答案
        fallback = f"{type(exc).__name__}: {exc}"
        full = _extractive_answer(used_hits)
        yield {"type": "status", "stage": "fallback",
               "message": "模型调用失败，已降级为抽取式证据回答"}
        yield {"type": "token", "text": full}

    # 先清理越界引用，再做校验：避免同时报“越界 error”和“已移除 warn”
    full, removed = strip_invalid_citations(full, len(used_hits))
    issues = verify(full, used_hits)
    if removed:
        issues.append({"level": "info", "type": "citation",
                       "message": f"已拦截并移除 {removed} 个越界引用"})
    if fallback:
        issues.append({"level": "warn", "type": "fallback",
                       "message": f"模型异常（{fallback}），当前为抽取式兜底答案。"})
    cited = set(cited_indices(full))
    for s in sources:
        s["used"] = s["index"] in cited
    confidence = _confidence(used_hits, cited)
    if _is_refusal(full):
        confidence = min(confidence, 0.35)
    yield {"type": "guard", "issues": issues, "confidence": confidence}
    yield {"type": "done", "answer": full.strip(), "sources": sources,
           "guard": issues, "confidence": confidence}


async def ask(question: str, paper_ids: list[str] | None = None, k: int | None = None) -> dict:
    """非流式版本，供 Agent 工具与批量任务调用。"""
    hits = await hybrid.retrieve(question, k=k, paper_ids=paper_ids)
    if not hits:
        return {"answer": "当前文献库为空。", "sources": []}
    context, used_hits = hybrid.context_block(hits)
    answer = await llm.chat([
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"【文献片段】\n{context}\n\n【问题】\n{question}"},
    ], temperature=0.15)
    answer, _ = strip_invalid_citations(answer, len(used_hits))
    return {
        "answer": answer,
        "sources": [_source(i, h) for i, h in enumerate(used_hits, start=1)],
        "guard": verify(answer, used_hits),
    }


def _source(i: int, h: dict) -> dict:
    return {
        "index": i,
        "paper_id": h["paper_id"],
        "title": h["paper_title"],
        "page": h["page"],
        "heading": h.get("heading", ""),
        "snippet": tu.snippet(h["text"], 220),
        "bbox": h.get("bbox"),
        "similarity": h.get("similarity", 0.0),
        "used": False,
    }


def strip_invalid_citations(text: str, n: int) -> tuple[str, int]:
    """引用核验：支持 [S1, S9] 这类多引用，只保留真实存在的编号。"""
    removed = 0

    def repl(m: re.Match) -> str:
        nonlocal removed
        parts = [p.strip() for p in re.split(r"[,\s]+", m.group(1)) if p.strip()]
        if not parts or not all(re.fullmatch(r"S\d+", p) for p in parts):
            return m.group(0)
        keep = []
        for part in parts:
            if 1 <= int(part[1:]) <= n:
                keep.append(part)
            else:
                removed += 1
        return f"[{', '.join(keep)}]" if keep else ""

    return re.sub(r"\[([^\]]+)\]", repl, text), removed


REFUSAL_RE = re.compile(
    r"(?i)无法|不能确定|没有找到|未提及|未给出|证据不足|insufficient|cannot determine|not enough evidence")


def _is_refusal(text: str) -> bool:
    """带 [S#] 引用的部分回答不算整段拒答。"""
    return bool(REFUSAL_RE.search(text or "")) and not re.search(r"\[S\d", text or "")


def _extractive_answer(hits: list[dict], limit: int = 3) -> str:
    """模型不可用时的抽取式兜底：只摘原文片段，不生成新事实。"""
    lines = ["模型暂时不可用，以下是从检索片段中直接摘录的可溯源依据："]
    for i, h in enumerate(hits[:limit], start=1):
        snippet = re.sub(r"\s+", " ", h.get("context") or h["text"]).strip()[:260]
        lines.append(f"{i}. 《{h['paper_title']}》第 {h['page']} 页 [S{i}]：{snippet}")
    lines.append("如需完整回答，请稍后重试。")
    return "\n\n".join(lines)


def verify(answer: str, hits: list[dict]) -> list[dict]:
    """返回可解释的校验问题列表（用于前端"抗幻觉徽章"）。"""
    issues: list[dict] = []
    context = " ".join(h.get("context") or h["text"] for h in hits)
    ctx_norm = _norm_nums(context)

    cited = cited_indices(answer)
    invalid = sorted({c for c in cited if c < 1 or c > len(hits)})
    if invalid:
        issues.append({"level": "error", "type": "citation",
                       "message": f"存在越界引用编号 {invalid}，已在前端标记为不可信。"})
    refusal = _is_refusal(answer)
    if not cited:
        if refusal:
            issues.append({"level": "info", "type": "hedge",
                           "message": "模型判定证据不足并拒答，属于抗幻觉的预期行为。"})
        else:
            issues.append({"level": "warn", "type": "citation",
                           "message": "回答未标注任何 [S#] 来源，无法逐句溯源。"})

    # 数值校验前先剥离 [S1, S2] 等引用标记，避免把引用编号当数值
    plain = re.sub(r"\[[^\]]*\]", "", answer or "")
    nums = [n for n in NUM_RE.findall(plain) if len(n.strip()) >= 2]
    missing = [n for n in nums if _norm_num(n) not in ctx_norm]
    if nums and len(missing) / max(len(nums), 1) > 0.35:
        issues.append({"level": "warn", "type": "numeric",
                       "message": f"{len(missing)}/{len(nums)} 个数值未在原文片段中直接出现，"
                                  f"请人工核对：{', '.join(missing[:8])}"})

    if refusal and cited:
        issues.append({"level": "info", "type": "hedge",
                       "message": "模型主动声明了证据不足，属于抗幻觉的预期行为。"})
    return issues


def _norm_num(s: str) -> str:
    return re.sub(r"[\s,]", "", s).lower()


def _norm_nums(text: str) -> str:
    return re.sub(r"[\s,]", "", text).lower()


def _confidence(hits: list[dict], cited: set[int]) -> float:
    if not hits:
        return 0.0
    base = max(h.get("similarity") or 0.0 for h in hits)
    coverage = len([c for c in cited if 1 <= c <= len(hits)]) / max(len(hits), 1)
    fused = min(1.0, hits[0].get("fused", 0.0) * 20)
    score = 0.5 * min(base, 1.0) + 0.3 * min(coverage * 2, 1.0) + 0.2 * fused
    return round(max(0.0, min(score, 0.99)), 2)


def paper_scope(paper_id: str | None) -> list[str] | None:
    if not paper_id:
        return None
    return [paper_id] if db.get_paper(paper_id) else None
