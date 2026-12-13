"""向量索引（Chroma）与稀疏索引（BM25）的构建与检索。"""
from __future__ import annotations

import math
import re
import threading
import time

import chromadb
from chromadb.config import Settings as ChromaSettings

from .. import db, llm
from ..config import settings
from . import text_utils as tu

_client: chromadb.ClientAPI | None = None


def _sanitize(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]", "_", name)


def collection_name() -> str:
    return f"chunks_{_sanitize(settings.embed_name)}"


def get_collection():
    global _client
    if _client is None:
        _client = chromadb.PersistentClient(
            path=str(settings.chroma_dir),
            settings=ChromaSettings(anonymized_telemetry=False, allow_reset=True),
        )
    return _client.get_or_create_collection(
        name=collection_name(),
        metadata={"hnsw:space": "cosine"},
    )


# ------------------------------------------------------------------ 写入
async def index_chunks(paper_id: str, chunks: list[dict]) -> int:
    """向量化并写入 Chroma；返回写入条数。"""
    if not chunks:
        return 0
    coll = get_collection()
    try:
        coll.delete(where={"paper_id": paper_id})
    except Exception:  # noqa: BLE001
        pass
    ids = [f"{paper_id}:{i}" for i in range(len(chunks))]
    documents = [c["text"] for c in chunks]
    metadatas = [{"paper_id": paper_id, "page": c["page"], "heading": c.get("heading", "")}
                 for c in chunks]
    vectors = await llm.embed_texts(documents)
    # 分批写入，避免单次请求体过大
    for i in range(0, len(ids), 128):
        coll.upsert(
            ids=ids[i:i + 128],
            documents=documents[i:i + 128],
            metadatas=metadatas[i:i + 128],
            embeddings=vectors[i:i + 128],
        )
    db.bump_library_version()
    return len(ids)


def remove_paper(paper_id: str) -> None:
    try:
        get_collection().delete(where={"paper_id": paper_id})
    except Exception:  # noqa: BLE001
        pass
    db.bump_library_version()


async def dense_search(query: str, k: int, paper_ids: list[str] | None = None) -> list[dict]:
    coll = get_collection()
    vec = await llm.embed_query(query)
    where = {"paper_id": {"$in": paper_ids}} if paper_ids else None
    res = coll.query(
        query_embeddings=[vec],
        n_results=max(k, 1),
        where=where,
        include=["documents", "metadatas", "distances"],
    )
    out: list[dict] = []
    ids = (res.get("ids") or [[]])[0]
    docs = (res.get("documents") or [[]])[0]
    metas = (res.get("metadatas") or [[]])[0]
    dists = (res.get("distances") or [[]])[0]
    for cid, doc, meta, dist in zip(ids, docs, metas, dists):
        out.append({
            "chunk_id": cid,
            "text": doc or "",
            "paper_id": (meta or {}).get("paper_id", ""),
            "page": int((meta or {}).get("page", 0) or 0),
            "heading": (meta or {}).get("heading", ""),
            "similarity": round(1 - float(dist), 4),
        })
    return out


# ------------------------------------------------------------------ BM25
class BM25:
    """经典 Okapi BM25，纯 Python 实现，避免额外依赖。"""

    def __init__(self, docs: list[dict], k1: float = 1.5, b: float = 0.75):
        self.docs = docs
        self.k1, self.b = k1, b
        self.tfs: list[dict[str, int]] = []
        self.lengths: list[int] = []
        df: dict[str, int] = {}
        for d in docs:
            toks = tu.tokenize(d["text"])
            tf: dict[str, int] = {}
            for t in toks:
                tf[t] = tf.get(t, 0) + 1
            self.tfs.append(tf)
            self.lengths.append(len(toks))
            for t in tf:
                df[t] = df.get(t, 0) + 1
        self.avgdl = sum(self.lengths) / max(len(self.lengths), 1)
        self.idf = {t: math.log(1 + (len(docs) - n + 0.5) / (n + 0.5)) for t, n in df.items()}

    def search(self, query: str, k: int) -> list[tuple[int, float]]:
        q_tokens = tu.tokenize(query)
        scores: list[tuple[int, float]] = []
        for i, tf in enumerate(self.tfs):
            score = 0.0
            dl = self.lengths[i]
            for t in q_tokens:
                if t not in tf:
                    continue
                idf = self.idf.get(t, 0.0)
                freq = tf[t]
                score += idf * freq * (self.k1 + 1) / (
                    freq + self.k1 * (1 - self.b + self.b * dl / max(self.avgdl, 1))
                )
            if score > 0:
                scores.append((i, score))
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:k]


_bm25_lock = threading.Lock()
_bm25_cache: tuple[str, BM25] | None = None


def get_bm25() -> BM25:
    global _bm25_cache
    version = db.library_version()
    with _bm25_lock:
        if _bm25_cache and _bm25_cache[0] == version:
            return _bm25_cache[1]
        docs = db.all_chunks()
        bm = BM25(docs)
        _bm25_cache = (version, bm)
        return bm


def sparse_search(query: str, k: int, paper_ids: list[str] | None = None) -> list[dict]:
    bm = get_bm25()
    hits = bm.search(query, max(k * 3, k))
    out: list[dict] = []
    for idx, score in hits:
        d = bm.docs[idx]
        if paper_ids and d["paper_id"] not in paper_ids:
            continue
        out.append({
            "chunk_id": f"{d['paper_id']}:{d['seq']}",
            "text": d["text"],
            "paper_id": d["paper_id"],
            "page": int(d["page"]),
            "heading": d.get("heading") or "",
            "bm25": round(float(score), 4),
        })
        if len(out) >= k:
            break
    return out


def health() -> dict:
    try:
        coll = get_collection()
        return {"ok": True, "count": coll.count(), "collection": collection_name(),
                "bm25_docs": len(get_bm25().docs), "ts": time.time()}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "detail": f"{type(exc).__name__}: {exc}"}
