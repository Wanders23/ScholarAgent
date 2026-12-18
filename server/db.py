"""SQLite 持久层：文献元数据、分块、参考文献、用户反馈、库版本号。

选择 SQLite 而非 ORM 的原因：单文件零部署、可随仓库携带演示数据、
并发读写下 WAL 模式足够，且便于评审直接查看数据结构。
"""
from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime
from typing import Any, Iterable, Iterator

from .config import settings

SCHEMA = """
CREATE TABLE IF NOT EXISTS papers (
    id            TEXT PRIMARY KEY,
    filename      TEXT NOT NULL,
    stored_name   TEXT NOT NULL,
    sha256        TEXT NOT NULL,
    simhash       TEXT,
    title         TEXT,
    authors       TEXT,
    year          TEXT,
    venue         TEXT,
    abstract      TEXT,
    arxiv_id      TEXT,
    arxiv_version INTEGER DEFAULT 1,
    pages         INTEGER DEFAULT 0,
    is_scanned    INTEGER DEFAULT 0,
    ocr_engine    TEXT,
    toc           TEXT,
    sections      TEXT,
    tables        TEXT,
    tables_count  INTEGER DEFAULT 0,
    refs_count    INTEGER DEFAULT 0,
    chunk_count   INTEGER DEFAULT 0,
    char_count    INTEGER DEFAULT 0,
    status        TEXT DEFAULT 'pending',
    status_text   TEXT,
    error         TEXT,
    dedup_json    TEXT,
    supersedes    TEXT,
    is_latest     INTEGER DEFAULT 1,
    created_at    TEXT DEFAULT (datetime('now', 'localtime'))
);

CREATE TABLE IF NOT EXISTS chunks (
    id       INTEGER PRIMARY KEY AUTOINCREMENT,
    paper_id TEXT NOT NULL REFERENCES papers(id) ON DELETE CASCADE,
    page     INTEGER NOT NULL DEFAULT 1,
    seq      INTEGER NOT NULL DEFAULT 0,
    heading  TEXT,
    text     TEXT NOT NULL,
    bbox     TEXT,
    n_chars  INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_chunks_paper ON chunks(paper_id, page);

CREATE TABLE IF NOT EXISTS refs (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    paper_id         TEXT NOT NULL REFERENCES papers(id) ON DELETE CASCADE,
    idx              INTEGER NOT NULL DEFAULT 0,
    raw              TEXT NOT NULL,
    title            TEXT,
    authors          TEXT,
    year             TEXT,
    arxiv_id         TEXT,
    page             INTEGER DEFAULT 0,
    matched_paper_id TEXT
);
CREATE INDEX IF NOT EXISTS idx_refs_paper ON refs(paper_id);

CREATE TABLE IF NOT EXISTS feedback (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    paper_id   TEXT,
    arxiv_id   TEXT,
    vote       INTEGER NOT NULL DEFAULT 1,
    reason     TEXT,
    created_at TEXT DEFAULT (datetime('now', 'localtime'))
);

CREATE TABLE IF NOT EXISTS kv (
    key   TEXT PRIMARY KEY,
    value TEXT
);

CREATE TABLE IF NOT EXISTS experiments (
    paper_id   TEXT PRIMARY KEY REFERENCES papers(id) ON DELETE CASCADE,
    payload    TEXT NOT NULL,
    updated_at TEXT DEFAULT (datetime('now', 'localtime'))
);
"""


def now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


@contextmanager
def get_conn() -> Iterator[sqlite3.Connection]:
    conn = sqlite3.connect(settings.db_path, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA journal_mode = WAL")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db() -> None:
    settings.ensure_dirs()
    with get_conn() as conn:
        conn.executescript(SCHEMA)
        cols = {r["name"] for r in conn.execute("PRAGMA table_info(chunks)").fetchall()}
        if "bbox" not in cols:  # 兼容旧库：补 bbox 物理锚点列
            conn.execute("ALTER TABLE chunks ADD COLUMN bbox TEXT")


def query(sql: str, params: Iterable[Any] = ()) -> list[dict]:
    with get_conn() as conn:
        return [dict(r) for r in conn.execute(sql, tuple(params)).fetchall()]


def query_one(sql: str, params: Iterable[Any] = ()) -> dict | None:
    rows = query(sql, params)
    return rows[0] if rows else None


def execute(sql: str, params: Iterable[Any] = ()) -> None:
    with get_conn() as conn:
        conn.execute(sql, tuple(params))


def executemany(sql: str, rows: Iterable[tuple]) -> None:
    with get_conn() as conn:
        conn.executemany(sql, list(rows))


# ---------------------------------------------------------------- 文献
def new_paper_id() -> str:
    return uuid.uuid4().hex[:12]


def insert_paper(p: dict) -> str:
    pid = p.get("id") or new_paper_id()
    execute(
        """INSERT INTO papers
           (id, filename, stored_name, sha256, simhash, title, authors, year, venue,
            abstract, arxiv_id, arxiv_version, pages, is_scanned, ocr_engine, toc,
            sections, tables, tables_count, refs_count, char_count, status, status_text)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,'parsing',?)""",
        (
            pid, p["filename"], p["stored_name"], p.get("sha256", ""), p.get("simhash"),
            p.get("title"), p.get("authors"), p.get("year"), p.get("venue"),
            p.get("abstract"), p.get("arxiv_id"), p.get("arxiv_version", 1),
            p.get("pages", 0), int(p.get("is_scanned", 0)), p.get("ocr_engine"),
            json.dumps(p.get("toc", []), ensure_ascii=False),
            json.dumps(p.get("sections", []), ensure_ascii=False),
            json.dumps(p.get("tables", []), ensure_ascii=False),
            p.get("tables_count", 0), p.get("refs_count", 0), p.get("char_count", 0),
            p.get("status_text", "排队解析"),
        ),
    )
    return pid


def update_paper(pid: str, **fields: Any) -> None:
    if not fields:
        return
    cols = ", ".join(f"{k}=?" for k in fields)
    execute(f"UPDATE papers SET {cols} WHERE id=?", (*fields.values(), pid))


def list_papers(latest_only: bool = False) -> list[dict]:
    sql = "SELECT * FROM papers"
    if latest_only:
        sql += " WHERE is_latest=1"
    sql += " ORDER BY created_at DESC"
    return [_paper_row(r) for r in query(sql)]


def get_paper(pid: str) -> dict | None:
    row = query_one("SELECT * FROM papers WHERE id=?", (pid,))
    return _paper_row(row) if row else None


def _paper_row(row: dict) -> dict:
    for k in ("toc", "sections", "tables"):
        try:
            row[k] = json.loads(row.get(k) or "[]")
        except (TypeError, json.JSONDecodeError):
            row[k] = []
    try:
        row["dedup"] = json.loads(row.get("dedup_json") or "null")
    except (TypeError, json.JSONDecodeError):
        row["dedup"] = None
    return row


def find_by_sha(sha: str) -> dict | None:
    row = query_one("SELECT * FROM papers WHERE sha256=?", (sha,))
    return _paper_row(row) if row else None


def delete_paper(pid: str) -> None:
    execute("DELETE FROM papers WHERE id=?", (pid,))


# ---------------------------------------------------------------- 分块
def insert_chunks(paper_id: str, chunks: list[dict]) -> None:
    executemany(
        "INSERT INTO chunks (paper_id, page, seq, heading, text, bbox, n_chars) VALUES (?,?,?,?,?,?,?)",
        [(paper_id, c["page"], i, c.get("heading", ""), c["text"],
          json.dumps(c["bbox"], ensure_ascii=False) if c.get("bbox") else None,
          len(c["text"]))
         for i, c in enumerate(chunks)],
    )


def chunks_of(paper_id: str) -> list[dict]:
    rows = query(
        "SELECT id, paper_id, page, seq, heading, text, bbox FROM chunks "
        "WHERE paper_id=? ORDER BY page, seq",
        (paper_id,),
    )
    return [dict(r, bbox=json.loads(r["bbox"]) if r.get("bbox") else None) for r in rows]


def chunks_by_ids(ids: list[str]) -> dict[str, dict]:
    """按 chunk id 批量取元信息，用于给检索命中补 bbox / heading。"""
    ids = [str(i) for i in ids if str(i).isdigit()]
    if not ids:
        return {}
    marks = ",".join("?" * len(ids))
    rows = query(f"SELECT id, page, seq, heading, bbox FROM chunks WHERE id IN ({marks})", ids)
    return {str(r["id"]): dict(r, bbox=json.loads(r["bbox"]) if r.get("bbox") else None)
            for r in rows}


def chunk_by_seq(paper_id: str, seq: int) -> dict | None:
    """检索侧 Chroma 的 chunk_id 为 paper_id:seq，需按 seq 回查物理锚点。"""
    row = query_one(
        "SELECT id, page, seq, heading, bbox FROM chunks WHERE paper_id=? AND seq=?",
        (paper_id, int(seq)),
    )
    if not row:
        return None
    return dict(row, bbox=json.loads(row["bbox"]) if row.get("bbox") else None)


def all_chunks() -> list[dict]:
    """仅返回可检索片段：已就绪且为最新版本的论文，避免归档旧版本污染 BM25。"""
    return query(
        "SELECT c.id, c.paper_id, c.page, c.seq, c.heading, c.text FROM chunks c "
        "JOIN papers p ON p.id = c.paper_id "
        "WHERE p.status IN ('ready', 'indexing') AND p.is_latest = 1 "
        "ORDER BY c.paper_id, c.page, c.seq"
    )


def chunk_count(paper_id: str) -> int:
    row = query_one("SELECT COUNT(*) AS n FROM chunks WHERE paper_id=?", (paper_id,))
    return int(row["n"]) if row else 0


# ---------------------------------------------------------------- 参考文献
def insert_refs(paper_id: str, refs: list[dict]) -> None:
    executemany(
        "INSERT INTO refs (paper_id, idx, raw, title, authors, year, arxiv_id, page, matched_paper_id) "
        "VALUES (?,?,?,?,?,?,?,?,?)",
        [(paper_id, i, r["raw"], r.get("title"), r.get("authors"), r.get("year"),
          r.get("arxiv_id"), r.get("page", 0), r.get("matched_paper_id")) for i, r in enumerate(refs)],
    )


def refs_of(paper_id: str) -> list[dict]:
    return query("SELECT * FROM refs WHERE paper_id=? ORDER BY idx", (paper_id,))


def all_refs() -> list[dict]:
    return query("SELECT * FROM refs ORDER BY paper_id, idx")


def update_ref_match(ref_id: int, matched_paper_id: str | None) -> None:
    execute("UPDATE refs SET matched_paper_id=? WHERE id=?", (matched_paper_id, ref_id))


# ---------------------------------------------------------------- 反馈（推荐）
def add_feedback(paper_id: str | None, arxiv_id: str | None, vote: int, reason: str = "") -> None:
    execute(
        "INSERT INTO feedback (paper_id, arxiv_id, vote, reason) VALUES (?,?,?,?)",
        (paper_id, arxiv_id, vote, reason),
    )


def feedback_summary() -> dict[str, dict]:
    rows = query("SELECT paper_id, arxiv_id, SUM(vote) AS score, COUNT(*) AS n "
                 "FROM feedback GROUP BY paper_id, arxiv_id")
    out: dict[str, dict] = {}
    for r in rows:
        key = r["paper_id"] or r["arxiv_id"] or ""
        if key:
            out[key] = {"score": r["score"], "n": r["n"]}
    return out


# ---------------------------------------------------------------- 实验对比表
def save_experiment(paper_id: str, payload: dict) -> None:
    execute(
        "INSERT INTO experiments (paper_id, payload, updated_at) VALUES (?,?,?) "
        "ON CONFLICT(paper_id) DO UPDATE SET payload=excluded.payload, updated_at=excluded.updated_at",
        (paper_id, json.dumps(payload, ensure_ascii=False), now()),
    )


def get_experiment(paper_id: str) -> dict | None:
    row = query_one("SELECT paper_id, payload, updated_at FROM experiments WHERE paper_id=?", (paper_id,))
    if not row:
        return None
    try:
        row["payload"] = json.loads(row["payload"])
    except (TypeError, json.JSONDecodeError):
        row["payload"] = {}
    return row


def delete_experiment(paper_id: str) -> None:
    execute("DELETE FROM experiments WHERE paper_id=?", (paper_id,))


# ---------------------------------------------------------------- 库版本（缓存失效）
def library_version() -> str:
    row = query_one("SELECT value FROM kv WHERE key='library_version'")
    return row["value"] if row else "0"


def bump_library_version() -> None:
    execute(
        "INSERT INTO kv (key, value) VALUES ('library_version', ?) "
        "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
        (str(int(datetime.now().timestamp() * 1000)),),
    )
