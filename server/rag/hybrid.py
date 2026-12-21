"""混合检索：Dense(向量) + Sparse(BM25) 双路召回 → RRF 融合 → 可选 LLM 精排。

RRF（Reciprocal Rank Fusion）不依赖两路分数量纲，是学术界常用的稳健融合策略；
精排使用大模型对候选片段做相关性判定，进一步压制“检索到但不回答”的噪声。

跨语言召回：中文提问检索英文文献时，向量相似度会明显衰减。这里把中文问题
额外译成英文检索语句，与原问题一起做多路召回，再由 RRF 融合，避免"检索不到"。
"""
from __future__ import annotations

import asyncio
import json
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
    # BM25 是纯 Python 全量扫描，库大时耗时明显，放到线程池避免阻塞事件循环
    sparse_lists = await asyncio.gather(
        *[asyncio.to_thread(index.sparse_search, q, recall, paper_ids) for q in queries]
    )
    ranked_lists = list(dense_lists) + list(sparse_lists)

    fused: dict[str, dict] = {}
    for hits_list in ranked_lists:
        for rank, hit in enumerate(hits_list):
            item = fused.setdefault(hit["chunk_id"], {**hit, "fused": 0.0, "similarity": 0.0})
            item["fused"] += 1.0 / (RRF_K + rank + 1)
            item["similarity"] = max(item["similarity"], hit.get("similarity", 0.0))

    hits = sorted(fused.values(), key=lambda x: x["fused"], reverse=True)

    # 多文献检索时限制单篇占比，保证跨文献对比的覆盖面
    if diversify and (not paper_ids or len(set(paper_ids)) > 1):
        per_paper: dict[str, int] = {}
        balanced: list[dict] = []
        cap = 3 if not paper_ids else 4
        for h in hits:
            pid = h["paper_id"]
            if per_paper.get(pid, 0) >= cap:
                continue
            per_paper[pid] = per_paper.get(pid, 0) + 1
            balanced.append(h)
            if len(balanced) >= k * 2:
                break
        hits = balanced or hits

    hits = hits[: max(k * 2, k + 4)]
    hits = [h for h in hits if _attach_paper(h)]
    _attach_anchor(hits)

    if (rerank if rerank is not None else settings.rerank == "llm") and len(hits) > 1:
        hits = await _llm_rerank(query, hits)
    hits = hits[:k]
    _expand_context(hits)
    return hits


def _chunk_seq(hit: dict) -> int | None:
    try:
        return int(str(hit.get("chunk_id") or "").rsplit(":", 1)[1])
    except (IndexError, ValueError):
        return None


def _attach_anchor(hits: list[dict]) -> None:
    """补齐块级元信息：bbox 物理锚点、章节标题、块序号（chunk_id 为 paper:seq）。"""
    for h in hits:
        seq = _chunk_seq(h)
        m = db.chunk_by_seq(h["paper_id"], seq) if seq is not None else None
        if m:
            h["bbox"] = m.get("bbox")
            h["heading"] = h.get("heading") or m.get("heading") or ""
            h["seq"] = m.get("seq", seq)


def _expand_context(hits: list[dict], max_chars: int = 1800) -> None:
    """父子块/邻块上下文扩展：把命中块的相邻块一并交给模型，避免硬切断裂语义。"""
    cache: dict[str, list[dict]] = {}
    for h in hits:
        pid = h["paper_id"]
        if pid not in cache:
            cache[pid] = db.chunks_of(pid)
        chunks = cache[pid]
        seq = h.get("seq", _chunk_seq(h))
        idx = next((i for i, c in enumerate(chunks) if c.get("seq") == seq), None)
        if idx is None:
            h["context"] = h["text"]
            continue
        parts, total = [], 0
        for c in chunks[max(0, idx - 1): idx + 2]:
            text = re.sub(r"\s+", " ", c["text"]).strip()
            if parts and total + len(text) > max_chars:
                break
            parts.append(text)
            total += len(text)
        h["context"] = "\n\n".join(parts) or h["text"]


def _attach_paper(hit: dict) -> bool:
    """补论文元信息；归档/删除版本残留在向量库里的命中直接丢弃。"""
    p = db.get_paper(hit["paper_id"])
    if not p or not p.get("is_latest", 1) or p["status"] not in ("ready", "indexing"):
        return False
    hit["paper_title"] = p.get("title") or hit["paper_id"]
    hit["paper_year"] = p.get("year") or ""
    hit["label"] = f"{hit['paper_title']} · P{hit['page']}"
    return True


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
        order: list[int] = []
        m = re.search(r"\{[\s\S]*\}", out)
        if m:
            try:
                data = json.loads(m.group(0))
                order = [int(x) for x in data.get("order", []) if int(x) < len(hits)]
            except (json.JSONDecodeError, TypeError, ValueError):
                order = []
        if not order:
            # 模型常忽略 JSON 要求、直接回 “3, 1, 5”：退化为按行抽取数字
            line = next((ln for ln in out.splitlines() if re.search(r"\d", ln)), "")
            order = [int(x) for x in re.findall(r"\d+", line) if int(x) < len(hits)]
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


def context_block(hits: list[dict], max_chars: int = 6000) -> tuple[str, list[dict]]:
    """组装带编号的上下文，返回 (上下文, 实际注入的片段列表)。

    返回值必须成对使用：sources / 校验 / 置信度都只能基于真正进入提示词的片段，
    否则会出现“引用了编号但模型从没见过”的错位。
    """
    parts, used_hits, used = [], [], 0
    for i, h in enumerate(hits, start=1):
        text = re.sub(r"\s+", " ", h.get("context") or h["text"]).strip()
        piece = f"[S{i}] 《{h['paper_title']}》第 {h['page']} 页"
        if h.get("heading"):
            piece += f" · {h['heading']}"
        piece += f"\n{text}"
        if used + len(piece) > max_chars and parts:
            break
        parts.append(piece)
        used_hits.append(h)
        used += len(piece)
    return "\n\n".join(parts), used_hits
