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
6. 使用简体中文，先给结论，再给分点依据，不要输出空泛的套话。
7. 若用户消息里额外给出【版本信息（本地库元数据）】，可直接用它回答版本差异问题，并注明依据是库内版本元数据。"""

NUM_RE = re.compile(r"(?<![A-Za-z])\d+(?:[.,]\d+)?\s*(?:%|B|M|K|亿|万)?")
CITE_RE = re.compile(r"\[S[\d,\sS]+\]")
TITLE_RE = re.compile(r"《([^》]{4,140})》")

# 经典论文的常用简称：用户很少写全称，点名“BERT”“ViT”时就应该收窄检索范围，
# 否则同主题段落（ALBERT / RoBERTa 里也在讲 BERT）会把证据串味。
ALIASES: dict[str, list[str]] = {
    "1706.03762": ["attention is all you need", "transformer"],
    "1810.04805": ["bert"],
    "2005.14165": ["gpt-3", "gpt3", "few-shot learners"],
    "2201.11903": ["chain-of-thought", "chain of thought", "cot"],
    "2010.11929": ["vit", "16x16", "image is worth"],
    "1910.10683": ["t5", "text-to-text"],
    "1907.11692": ["roberta"],
    "1909.11942": ["albert"],
    "2003.10555": ["electra"],
    "2302.13971": ["llama"],
    "2501.11086": ["regression test generation"],
}


def _alias_hit(alias: str, question: str) -> bool:
    if re.search(r"[\u4e00-\u9fff]", alias):
        return alias in question
    pattern = r"(?<![a-z0-9])" + re.escape(alias) + r"(?![a-z0-9])"
    return re.search(pattern, question, re.IGNORECASE) is not None


def question_scope(question: str) -> list[str] | None:
    """问题里点名了论文时，把检索限定到这几篇。

    精确数值类问题最容易“检索到别的段落”：库到十来篇、上千片段后，
    向量/BM25 都可能召回同主题但不同段落、甚至另一篇论文讲同一概念的证据。
    用户已经明确说了是哪篇论文，就按标题/简称对齐把范围收窄，
    既提准确率，也避免跨文献串味。
    """
    text = question or ""
    names = TITLE_RE.findall(text)
    papers = [p for p in db.list_papers() if p.get("is_latest", 1) and p["status"] == "ready"]
    scope: list[str] = []

    for name in names:
        key = re.sub(r"\s+", " ", name.strip().lower())
        best, best_score = None, 0.0
        for p in papers:
            title = re.sub(r"\s+", " ", (p.get("title") or "").strip().lower())
            if not title:
                continue
            score = 1.0 if (key in title or title in key) else tu.title_similarity(name, p.get("title") or "")
            same_title = best is not None and score == best_score
            newer = same_title and int(p.get("arxiv_version") or 0) > int(best.get("arxiv_version") or 0)
            if score > best_score or newer:
                best, best_score = p, score
        if best is not None and best_score >= 0.72 and best["id"] not in scope:
            scope.append(best["id"])

    # 简称为独立信号：标题匹配到 A、正文里也点名了 B（如“《Attention…》与 ViT”），两篇都要进范围
    by_arxiv: dict[str, list[dict]] = {}
    for p in papers:
        if p.get("arxiv_id"):
            by_arxiv.setdefault(p["arxiv_id"], []).append(p)
    for arxiv_id, aliases in ALIASES.items():
        group = by_arxiv.get(arxiv_id) or []
        if not group or not any(_alias_hit(a, text) for a in aliases):
            continue
        group.sort(key=lambda x: int(x.get("arxiv_version") or 0), reverse=True)
        pick = group[0]
        if pick["id"] not in scope:
            scope.append(pick["id"])

    # 明确在问版本时才把同一论文的其它版本一并纳入，避免数值题被重复版本稀释
    if scope and re.search(r"版本|修订|version|\bv\d+\b", text, re.IGNORECASE):
        groups: dict[str, list[dict]] = {}
        for p in papers:
            if p.get("arxiv_id"):
                groups.setdefault(p["arxiv_id"], []).append(p)
        for pid in list(scope):
            p = next((x for x in papers if x["id"] == pid), None)
            if not p or not p.get("arxiv_id"):
                continue
            for other in groups.get(p["arxiv_id"], []):
                if other["id"] not in scope:
                    scope.append(other["id"])
    return scope or None


def cited_indices(text: str) -> list[int]:
    """解析 [S1] / [S1, S2] / [S1,S2] 等写法，返回全部引用编号。"""
    out: list[int] = []
    for block in CITE_RE.findall(text or ""):
        out.extend(int(n) for n in re.findall(r"\d+", block))
    return out


def _version_note(scope: list[str] | None) -> str:
    """同一论文收录了多个版本时，把版本元数据交给模型，避免“版本差异”只能靠猜。"""
    if not scope:
        return ""
    by_arxiv: dict[str, list[dict]] = {}
    for pid in scope:
        p = db.get_paper(pid)
        if p and p.get("arxiv_id"):
            by_arxiv.setdefault(p["arxiv_id"], []).append(p)
    lines: list[str] = []
    for aid, group in by_arxiv.items():
        if len(group) < 2:
            continue
        group.sort(key=lambda x: int(x.get("arxiv_version") or 1))
        desc = "；".join(
            f"v{p.get('arxiv_version') or 1}：{p.get('pages') or '?'} 页、"
            f"{p.get('refs_count') or 0} 条参考文献、{p.get('chunk_count') or 0} 个正文片段"
            for p in group
        )
        lines.append(f"《{group[0].get('title')}》（arXiv:{aid}）本地库收录 {len(group)} 个版本：{desc}")
    return "\n".join(lines)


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
    scope = paper_ids or question_scope(question)
    # 单篇范围内可以放心多给证据：数值/表格类事实常常排在第 9~12 个片段
    k_req = k or (12 if scope and len(scope) == 1 else 8)
    try:
        hits = await hybrid.retrieve(question, k=k_req, paper_ids=scope)
    except Exception as exc:  # noqa: BLE001
        yield {"type": "error", "message": f"检索失败：{type(exc).__name__}: {exc}"}
        return

    if not hits:
        yield {"type": "done", "answer": "当前文献库中没有可检索的内容，请先上传并解析 PDF 文献。",
               "sources": [], "guard": [], "confidence": 0.0}
        return

    context, used_hits = hybrid.context_block(hits, 14000 if scope and len(scope) == 1 else 8000)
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
    note = _version_note(scope)
    extra = f"【版本信息（本地库元数据）】\n{note}\n\n" if note else ""
    messages.append({
        "role": "user",
        "content": f"【文献片段】\n{context}\n\n{extra}【问题】\n{question}\n\n请严格依据片段作答并标注 [S#]。",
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
    # 版本元数据同样属于“已注入的证据”，否则版本题里的页数会被误判成凭空数字
    issues = verify(full, used_hits, extra_evidence=note)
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
    scope = paper_ids or question_scope(question)
    k_req = k or (12 if scope and len(scope) == 1 else 8)
    hits = await hybrid.retrieve(question, k=k_req, paper_ids=scope)
    if not hits:
        return {"answer": "当前文献库为空。", "sources": []}
    context, used_hits = hybrid.context_block(hits, 14000 if scope and len(scope) == 1 else 8000)
    note = _version_note(scope)
    extra = f"【版本信息（本地库元数据）】\n{note}\n\n" if note else ""
    answer = await llm.chat([
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"【文献片段】\n{context}\n\n{extra}【问题】\n{question}"},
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

# 开头即明确拒答：模型常在拒答后补充“缺什么信息”并带上 [S#] 说明这些片段不包含答案，
# 这种情况仍应判为整段拒答，否则置信度不会被压到上限。
REFUSAL_HEAD_RE = re.compile(
    r"(?i)^\s*(?:#{1,6}\s*)?[*>\s]*(?:无法(?:从|在|确定|找到|回答)|"
    r"证据不足|没有找到|未能找到|未找到|cannot|not enough evidence|insufficient)")


def _is_refusal(text: str) -> bool:
    """带 [S#] 引用的部分回答不算整段拒答；但开头就明确拒答的仍然算。"""
    body = text or ""
    if REFUSAL_HEAD_RE.match(body):
        return True
    return bool(REFUSAL_RE.search(body)) and not re.search(r"\[S\d", body)


def _extractive_answer(hits: list[dict], limit: int = 3) -> str:
    """模型不可用时的抽取式兜底：只摘原文片段，不生成新事实。"""
    lines = ["模型暂时不可用，以下是从检索片段中直接摘录的可溯源依据："]
    for i, h in enumerate(hits[:limit], start=1):
        snippet = re.sub(r"\s+", " ", h.get("context") or h["text"]).strip()[:260]
        lines.append(f"{i}. 《{h['paper_title']}》第 {h['page']} 页 [S{i}]：{snippet}")
    lines.append("如需完整回答，请稍后重试。")
    return "\n\n".join(lines)


def verify(answer: str, hits: list[dict], extra_evidence: str = "") -> list[dict]:
    """返回可解释的校验问题列表（用于前端"抗幻觉徽章"）。"""
    issues: list[dict] = []
    context = " ".join(h.get("context") or h["text"] for h in hits) + " " + (extra_evidence or "")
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
