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

    sources = [_source(i, h) for i, h in enumerate(hits, start=1)]
    yield {"type": "sources", "sources": sources}

    context = hybrid.context_block(hits)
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
    try:
        async for token in llm.stream_chat(messages, temperature=0.15):
            full += token
            yield {"type": "token", "text": token}
    except Exception as exc:  # noqa: BLE001
        yield {"type": "error", "message": f"模型调用失败：{type(exc).__name__}: {exc}"}
        return

    issues = verify(full, hits)
    full, removed = strip_invalid_citations(full, len(hits))
    if removed:
        issues.append({"level": "warn", "type": "citation",
                       "message": f"已自动移除 {removed} 个指向不存在片段的引用"})
    cited = set(cited_indices(full))
    for s in sources:
        s["used"] = s["index"] in cited
    confidence = _confidence(hits, cited)
    yield {"type": "guard", "issues": issues, "confidence": confidence}
    yield {"type": "done", "answer": full.strip(), "sources": sources,
           "guard": issues, "confidence": confidence}


async def ask(question: str, paper_ids: list[str] | None = None, k: int | None = None) -> dict:
    """非流式版本，供 Agent 工具与批量任务调用。"""
    hits = await hybrid.retrieve(question, k=k, paper_ids=paper_ids)
    if not hits:
        return {"answer": "当前文献库为空。", "sources": []}
    context = hybrid.context_block(hits)
    answer = await llm.chat([
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"【文献片段】\n{context}\n\n【问题】\n{question}"},
    ], temperature=0.15)
    return {
        "answer": answer,
        "sources": [_source(i, h) for i, h in enumerate(hits, start=1)],
        "guard": verify(answer, hits),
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
    """引用核验：删除指向不存在片段的 [S#]，保证正文引用都能在检索片段中查到。"""
    removed = 0

    def repl(m: re.Match) -> str:
        nonlocal removed
        if 1 <= int(m.group(1)) <= n:
            return m.group(0)
        removed += 1
        return ""

    return re.sub(r"\[S(\d+)\]", repl, text), removed


def verify(answer: str, hits: list[dict]) -> list[dict]:
    """返回可解释的校验问题列表（用于前端"抗幻觉徽章"）。"""
    issues: list[dict] = []
    context = " ".join(h["text"] for h in hits)
    ctx_norm = _norm_nums(context)

    cited = cited_indices(answer)
    invalid = sorted({c for c in cited if c < 1 or c > len(hits)})
    if invalid:
        issues.append({"level": "error", "type": "citation",
                       "message": f"存在越界引用编号 {invalid}，已在前端标记为不可信。"})
    if not cited:
        issues.append({"level": "warn", "type": "citation",
                       "message": "回答未标注任何 [S#] 来源，无法逐句溯源。"})

    nums = [n for n in NUM_RE.findall(answer) if len(n.strip()) >= 2]
    missing = [n for n in nums if _norm_num(n) not in ctx_norm]
    if nums and len(missing) / max(len(nums), 1) > 0.35:
        issues.append({"level": "warn", "type": "numeric",
                       "message": f"{len(missing)}/{len(nums)} 个数值未在原文片段中直接出现，"
                                  f"请人工核对：{', '.join(missing[:8])}"})

    if re.search(r"(?i)无法|不能确定|没有找到|insufficient", answer) and cited:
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
