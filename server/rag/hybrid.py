"""混合检索：Dense(向量) + Sparse(BM25) 双路召回 → RRF 融合 → 可选 LLM 精排。

RRF（Reciprocal Rank Fusion）不依赖两路分数量纲，是学术界常用的稳健融合策略；
精排使用大模型对候选片段做相关性判定，进一步压制“检索到但不回答”的噪声。
"""
from __future__ import annotations

import re

from .. import db, llm
from ..config import settings
from . import index

RRF_K = 60


async def retrieve(
    query: str,
    k: int | None = None,
    paper_ids: list[str] | None = None,
    rerank: bool | None = None,
    diversify: bool = True,
) -> list[dict]:
    k = k or settings.top_k
    recall = max(k * 5, 20)

    dense = await index.dense_search(query, recall, paper_ids)
    sparse = index.sparse_search(query, recall, paper_ids)

    fused: dict[str, dict] = {}
    for rank, hit in enumerate(dense):
        item = fused.setdefault(hit["chunk_id"], {**hit, "fused": 0.0})
        item["fused"] += 1.0 / (RRF_K + rank + 1)
        item["dense_rank"] = rank + 1
        item["similarity"] = hit.get("similarity", 0.0)
    for rank, hit in enumerate(sparse):
        item = fused.setdefault(hit["chunk_id"], {**hit, "fused": 0.0, "similarity": 0.0})
        item["fused"] += 1.0 / (RRF_K + rank + 1)
        item["sparse_rank"] = rank + 1

    hits = sorted(fused.values(), key=lambda x: x["fused"], reverse=True)

    # 多文献检索时限制单篇占比，保证跨文献对比的覆盖面
    if diversify and not paper_ids:
        per_paper: dict[str, int] = {}
        balanced: list[dict] = []
        for h in hits:
            pid = h["paper_id"]
            if per_paper.get(pid, 0) >= 3:
                continue
            per_paper[pid] = per_paper.get(pid, 0) + 1
            balanced.append(h)
            if len(balanced) >= k * 2:
                break
        hits = balanced or hits

    hits = hits[: max(k * 2, k + 4)]
    for h in hits:
        _attach_paper(h)

    if (rerank if rerank is not None else settings.rerank == "llm") and len(hits) > 1:
        hits = await _llm_rerank(query, hits)
    return hits[:k]


def _attach_paper(hit: dict) -> None:
    p = db.get_paper(hit["paper_id"])
    hit["paper_title"] = (p or {}).get("title") or hit["paper_id"]
    hit["paper_year"] = (p or {}).get("year") or ""
    hit["label"] = f"{hit['paper_title']} · P{hit['page']}"


async def _llm_rerank(query: str, hits: list[dict]) -> list[dict]:
    lines = []
    for i, h in enumerate(hits):
        snippet_text = re.sub(r"\s+", " ", h["text"])[:320]
        lines.append(f"[{i}] ({h['paper_title']} P{h['page']}) {snippet_text}")
    listing = "\n".join(lines)
    prompt = (
        "你是学术检索重排器。给定问题与候选片段，仅输出最相关片段的编号，按相关性从高到低，"
        "用英文逗号分隔，最多 6 个，不要解释。\n"
        f"问题：{query}\n候选：\n{listing}"
    )
    try:
        out = await llm.chat([{"role": "user", "content": prompt}], temperature=0.0, max_tokens=80)
        order = [int(x) for x in re.findall(r"\d+", out) if int(x) < len(hits)]
        seen: set[int] = set()
        ranked = []
        for i in order:
            if i not in seen:
                seen.add(i)
                ranked.append(hits[i])
        ranked.extend(h for i, h in enumerate(hits) if i not in seen)
        return ranked
    except Exception:  # noqa: BLE001
        return hits


def context_block(hits: list[dict], max_chars: int = 6000) -> str:
    """把检索结果组装成带编号的上下文，供问答/写作复用。"""
    parts, used = [], 0
    for i, h in enumerate(hits, start=1):
        text = re.sub(r"\s+", " ", h["text"]).strip()
        piece = f"[S{i}] 《{h['paper_title']}》第 {h['page']} 页"
        if h.get("heading"):
            piece += f" · {h['heading']}"
        piece += f"\n{text}"
        if used + len(piece) > max_chars:
            break
        parts.append(piece)
        used += len(piece)
    return "\n\n".join(parts)
