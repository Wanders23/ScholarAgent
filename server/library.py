"""文献入库服务：上传 → 解析 → 去重判定 → 版本策略 → 建索引。

长文档（500+ 页）解析与向量化耗时较长，因此上传接口立即返回，
后台任务持续更新 status / status_text，前端轮询展示进度。
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import uuid

from . import db
from .config import settings
from .parsing import dedup, pdf_parser
from .rag import index

log = logging.getLogger(__name__)
_tasks: set[asyncio.Task] = set()


def stored_path(paper: dict):
    return settings.uploads_dir / paper["stored_name"]


async def submit_upload(data: bytes, filename: str, *, background: bool = True) -> dict:
    """接收 PDF 二进制，返回 {duplicate} 或 {id}。"""
    sha = hashlib.sha256(data).hexdigest()
    existing = db.find_by_sha(sha)
    if existing:
        return {"duplicate": True, "paper": _public(existing)}

    stored = f"{uuid.uuid4().hex}.pdf"
    (settings.uploads_dir / stored).write_bytes(data)
    pid = db.insert_paper({
        "filename": filename,
        "stored_name": stored,
        "sha256": sha,
        "title": filename.rsplit(".", 1)[0],
        "status_text": "已接收，排队解析…",
    })

    if background:
        task = asyncio.create_task(_process(pid, data, filename, sha, None))
        _tasks.add(task)
        task.add_done_callback(_tasks.discard)
        return {"duplicate": False, "id": pid}
    await _process(pid, data, filename, sha, None)
    return {"duplicate": False, "id": pid}


async def _process(pid: str, data: bytes, filename: str, sha: str, replace_id: str | None) -> None:
    try:
        db.update_paper(pid, status_text="解析版面：标题树 / 表格 / 参考文献…")
        parsed = await pdf_parser.parse_pdf(data, filename)

        db.update_paper(pid, status_text="语义去重：SimHash 指纹 + 向量比对…")
        verdict_prev = ((db.get_paper(pid) or {}).get("dedup") or {}).get("verdict") or {}
        if verdict_prev.get("pinned"):
            # 用户已明确选择“保留两个版本”，重建索引时不再自动归档
            info = {"fingerprint": dedup.fingerprint(parsed),
                    "candidates": [], "verdict": verdict_prev}
        else:
            info = await dedup.inspect(parsed, sha, exclude_id=pid)
        verdict = info["verdict"]

        meta = parsed.to_meta()
        db.update_paper(
            pid,
            title=meta["title"], authors=meta["authors"], year=meta["year"], venue=meta["venue"],
            abstract=meta["abstract"], arxiv_id=meta["arxiv_id"], arxiv_version=meta["arxiv_version"],
            pages=meta["pages"], is_scanned=int(meta["is_scanned"]), ocr_engine=meta["ocr_engine"],
            toc=json.dumps(meta["toc"], ensure_ascii=False),
            sections=json.dumps(meta["sections"], ensure_ascii=False),
            tables=json.dumps(meta["tables"], ensure_ascii=False),
            tables_count=meta["tables_count"], refs_count=meta["refs_count"],
            char_count=meta["char_count"], simhash=info["fingerprint"],
            dedup_json=json.dumps(info, ensure_ascii=False),
            status_text="写入结构化数据…",
        )

        # 分块与参考文献
        db.insert_chunks(pid, parsed.chunks)
        db.insert_refs(pid, parsed.refs)

        # 版本策略：replace 时降级旧版本，keep_existing 时当前版本归档
        if verdict["action"] == "replace" and verdict.get("target"):
            _archive(verdict["target"], "已被新上传版本替代（v%s）" % parsed.arxiv_version,
                     purge_chunks=True)
            db.update_paper(pid, supersedes=verdict["target"])
        elif verdict["action"] == "keep_existing":
            db.update_paper(pid, is_latest=0, status="archived",
                            status_text=verdict["message"])
            db.bump_library_version()
            return

        if parsed.is_scanned and not parsed.ocr_engine:
            db.update_paper(pid, status="ready",
                            status_text="扫描件：未启用 OCR，已收录元数据；配置 TESSERACT/VISION_MODEL 后可识别正文。")
            db.bump_library_version()
            return

        if not parsed.chunks:
            db.update_paper(pid, status="ready", status_text="未提取到正文文本。")
            db.bump_library_version()
            return

        db.update_paper(pid, status="indexing", chunk_count=len(parsed.chunks),
                        status_text=f"向量化 {len(parsed.chunks)} 个片段…")
        try:
            written = await index.index_chunks(pid, parsed.chunks)
            db.update_paper(pid, status="ready", chunk_count=written, status_text="")
        except Exception as exc:  # noqa: BLE001
            log.exception("向量化失败")
            db.update_paper(pid, status="error", error=f"向量化失败：{type(exc).__name__}: {exc}",
                            status_text="向量库不可用，请检查模型服务后点击「重建索引」。")
    except Exception as exc:  # noqa: BLE001
        log.exception("解析失败")
        db.update_paper(pid, status="error", error=f"{type(exc).__name__}: {exc}",
                        status_text="解析失败，请查看错误详情。")


def _archive(pid: str, note: str, purge_chunks: bool = False) -> None:
    db.update_paper(pid, is_latest=0, status="archived", status_text=note)
    index.remove_paper(pid)
    if purge_chunks:
        db.execute("DELETE FROM chunks WHERE paper_id=?", (pid,))


async def reindex(pid: str) -> dict:
    paper = db.get_paper(pid)
    if not paper:
        return {"ok": False, "message": "文献不存在"}
    path = stored_path(paper)
    if not path.exists():
        return {"ok": False, "message": "源文件缺失，无法重建索引"}
    data = path.read_bytes()
    index.remove_paper(pid)
    db.execute("DELETE FROM chunks WHERE paper_id=?", (pid,))
    db.execute("DELETE FROM refs WHERE paper_id=?", (pid,))
    db.update_paper(pid, status="parsing", status_text="重建索引…", error=None, is_latest=1)
    await _process(pid, data, paper["filename"], paper["sha256"], replace_id=pid)
    return {"ok": True, "paper": _public(db.get_paper(pid) or {})}


async def resolve(pid: str, action: str) -> dict:
    """处理去重冲突：keep_both / keep_new / keep_existing / delete。"""
    paper = db.get_paper(pid)
    if not paper:
        return {"ok": False, "message": "文献不存在"}
    target = ((paper.get("dedup") or {}).get("verdict") or {}).get("target")

    if action == "delete":
        delete_paper(pid)
        return {"ok": True, "message": "已删除该文献"}

    if action == "keep_existing":
        # 同一 arXiv 号必须还有别的 ready 版本，否则归档后这篇论文在库里就彻底没正文了
        siblings = [p for p in db.list_papers()
                    if p["id"] != pid and p.get("arxiv_id")
                    and p.get("arxiv_id") == paper.get("arxiv_id") and p["status"] == "ready"]
        if paper.get("arxiv_id") and not siblings:
            db.update_paper(pid, is_latest=1, status="ready",
                            status_text="库中没有其它可用版本，已保留当前版本")
            db.bump_library_version()
            return {"ok": True, "message": "库中没有其它可用版本，已保留当前版本"}
        db.update_paper(pid, is_latest=0, status="archived",
                        status_text="按用户选择保留库中原版本")
        index.remove_paper(pid)
        db.bump_library_version()
        return {"ok": True, "message": "已归档本次上传，保留库中原版本"}

    if action == "keep_both":
        # 打上 pinned 标记：后续重建索引时不再被自动去重归档
        db.update_paper(pid, is_latest=1, dedup_json=json.dumps({
            "verdict": {"action": "both", "level": "warn", "pinned": True,
                        "message": "用户选择同时保留两个版本，已关闭自动归档"}
        }, ensure_ascii=False))
        if paper["status"] in ("archived", "error") or not paper.get("chunk_count"):
            return await reindex(pid)
        return {"ok": True, "paper": _public(db.get_paper(pid) or {})}

    if action in ("keep_new", "replace") and target:
        _archive(target, f"已被 {paper['filename']} 替代", purge_chunks=True)
        db.update_paper(pid, supersedes=target, is_latest=1)

    db.update_paper(pid, is_latest=1)
    if paper["status"] in ("archived", "error"):
        return await reindex(pid)
    return {"ok": True, "paper": _public(db.get_paper(pid) or {})}


def delete_paper(pid: str) -> None:
    paper = db.get_paper(pid)
    if not paper:
        return
    index.remove_paper(pid)
    path = stored_path(paper)
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass
    db.delete_paper(pid)
    db.bump_library_version()


def _public(p: dict) -> dict:
    keep = ("id", "filename", "title", "authors", "year", "venue", "abstract", "arxiv_id",
            "arxiv_version", "pages", "is_scanned", "ocr_engine", "toc", "sections",
            "tables_count", "refs_count", "chunk_count", "status", "status_text", "error",
            "is_latest", "supersedes", "created_at", "dedup")
    return {k: p.get(k) for k in keep if k in p}


def public_paper(p: dict | None) -> dict | None:
    return _public(p) if p else None


def stats() -> dict:
    papers = db.list_papers()
    return {
        "papers": len(papers),
        "ready": len([p for p in papers if p["status"] == "ready"]),
        "chunks": sum(int(p.get("chunk_count") or 0) for p in papers),
        "scanned": len([p for p in papers if p.get("is_scanned")]),
        "refs": sum(int(p.get("refs_count") or 0) for p in papers),
        "versions": len([p for p in papers if p.get("arxiv_id")]),
    }
