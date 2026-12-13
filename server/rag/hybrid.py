"""混合检索：Dense(向量) + Sparse(BM25) 双路召回 → RRF 融合 → 可选 LLM 精排。

RRF（Reciprocal Rank Fusion）不依赖两路分数量纲，是学术界常用的稳健融合策略；
精排使用大模型对候选片段做相关性判定，进一步压制“检索到但不回答”的噪声。

跨语言召回：中文提问检索英文文献时，向量相似度会明显衰减。这里把中文问题
额外译成英文检索语句，与原问题一起做多路召回，再由 RRF 融合，避免"检索不到"。
"""
from __future__ import annotations

import asyncio
import re

from .. import db, llm
from ..config import settings
from . import index

RRF_K = 60
CJK_RE = re.compile(r"[\u4e00-\u9fff]")

QUERY_CN2EN = ("你是学术检索助手。把用户问题改写成用于检索英文论文的英文查询语句，"
               "保留专业术语与专有名词，只输出英文，不要解释、不要引号。")


async def _expand_queries(query: str) -> list[str]:
    """纯英文问题原样返回；中文问题追加一条英文检索语句。"""
    if not CJK_RE.search(query):
        return [query]
    try:
        en = await llm.chat([
            {"role": "system", "content": QUERY_CN2EN},
            {"role": "user", "content": query},
        ], temperature=0.0, max_tokens=120)
        en = re.sub(r"\s+", " ", en.replace('"', "")).strip()
        return [query, en] if en and en.lower() != query.lower() else [query]
    except Exception:  # noqa: BLE001
        return [query]


async def retrieve(
    query: str,
    k: int | None = None,
    paper_ids: list[str] | None = None,
    rerank: bool | None = None,
    diversify: bool = True,
) -> list[dict]:
    k = k or settings.top_k
    recall = max(k * 5, 20)

    queries = await _expand_queries(query)
    dense_lists = await asyncio.gather(
        *[index.dense_search(q, recall, paper_ids) for q in queries]
    )
    ranked_lists = list(dense_lists) + [index.sparse_search(q, recall, paper_ids) for q in queries]

    fused: dict[str, dict] = {}
    for hits_list in ranked_lists:
        for rank, hit in enumerate(hits_list):
            item = fused.setdefault(hit["chunk_id"], {**hit, "fused": 0.0, "similarity": 0.0})
            item["fused"] += 1.0 / (RRF_K + rank + 1)
            item["similarity"] = max(item["similarity"], hit.get("similarity", 0.0))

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
