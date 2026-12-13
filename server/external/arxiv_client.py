"""arXiv 集成：检索、自动下钻入库、最新论文追踪与个性化推荐。

全部走 arXiv 官方 Atom API（无需 Key），并对请求做串行限速，避免被封禁。
"""
from __future__ import annotations

import asyncio
import re
import time
import xml.etree.ElementTree as ET

import httpx

from .. import db, library, llm
from ..config import settings
from ..rag import text_utils as tu

NS = {"a": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}
_last_call = 0.0
_lock = asyncio.Lock()
GITHUB_RE = re.compile(r"https?://github\.com/[\w\-./]+", re.I)


async def _get(url: str, params: dict | None = None, timeout: float = 40.0) -> httpx.Response:
    global _last_call
    async with _lock:
        wait = 3.0 - (time.time() - _last_call)
        if wait > 0:
            await asyncio.sleep(wait)
        _last_call = time.time()
        async with httpx.AsyncClient(timeout=timeout, follow_redirects=True,
                                     proxy=settings.http_proxy or None,
                                     headers={"User-Agent": "ScholarAgent/1.0 (research demo)"}) as hc:
            resp = await hc.get(url, params=params)
            resp.raise_for_status()
            return resp


async def search(query: str, max_results: int = 8, sort: str = "relevance") -> list[dict]:
    params = {
        "search_query": f'all:"{query}"' if query and " " in query else f"all:{query}",
        "start": 0,
        "max_results": max_results,
        "sortBy": sort,
        "sortOrder": "descending",
    }
    resp = await _get(settings.arxiv_api_url, params)
    return _parse_entries(resp.text)


async def latest(category: str = "cs.CL", max_results: int = 8) -> list[dict]:
    params = {
        "search_query": f"cat:{category}",
        "start": 0,
        "max_results": max_results,
        "sortBy": "submittedDate",
        "sortOrder": "descending",
    }
    resp = await _get(settings.arxiv_api_url, params)
    return _parse_entries(resp.text)


async def get_entry(arxiv_id: str) -> dict | None:
    params = {"id_list": arxiv_id, "max_results": 1}
    resp = await _get(settings.arxiv_api_url, params)
    entries = _parse_entries(resp.text)
    return entries[0] if entries else None


async def download_pdf(arxiv_id: str) -> bytes:
    url = f"{settings.arxiv_pdf_url.rstrip('/')}/{arxiv_id}"
    resp = await _get(url, timeout=180.0)
    if not resp.content.startswith(b"%PDF"):
        raise ValueError("下载内容不是有效 PDF")
    return resp.content


async def ingest(arxiv_id: str) -> dict:
    """下载并入库，返回论文信息与去重结论。"""
    entry = await get_entry(arxiv_id)
    pdf = await download_pdf(arxiv_id)
    filename = f"{arxiv_id.replace('/', '_')}.pdf"
    result = await library.submit_upload(pdf, filename, background=False)
    pid = result.get("id") or (result.get("paper") or {}).get("id")
    if pid and entry:
        paper = db.get_paper(pid) or {}
        # arXiv 元数据比 PDF 首页文本可靠：PDF 常带版权/许可水印，容易被误判成标题与作者
        db.update_paper(
            pid,
            arxiv_id=paper.get("arxiv_id") or entry["arxiv_id"],
            title=entry.get("title") or paper.get("title"),
            authors=", ".join((entry.get("authors") or [])[:6]) or paper.get("authors"),
            year=(entry.get("published") or "")[:4] or paper.get("year"),
            venue=paper.get("venue") or "arXiv preprint",
        )
    paper = db.get_paper(pid) if pid else None
    return {"paper": library.public_paper(paper) if paper else None, "entry": entry,
            "duplicate": result.get("duplicate", False)}


async def recommend_for_library(max_results: int = 6) -> list[dict]:
    """结合本地文献库语义中心 + 开源复现性 + 用户反馈做推荐。"""
    papers = [p for p in db.list_papers() if p.get("is_latest", 1)][:8]
    if not papers:
        query = "large language model agent"
        base_vecs = []
    else:
        try:
            query = await llm.chat([{
                "role": "user",
                "content": "根据以下论文标题，给出一个用于检索 arXiv 最新相关论文的英文关键词（4-8 个词，只输出关键词）：\n"
                           + "\n".join(f"- {p.get('title')}" for p in papers[:6]),
            }], temperature=0.2, max_tokens=40)
            query = re.sub(r"[\n\"']", " ", query).strip()
            base_vecs = await llm.embed_texts([(p.get("abstract") or p.get("title") or "")[:800]
                                               for p in papers]) if papers else []
        except Exception:  # noqa: BLE001
            query, base_vecs = "large language model agent", []

    try:
        entries = await search(query or "large language model", max_results=max_results + 4)
    except Exception:  # noqa: BLE001
        entries = await latest("cs.CL", max_results + 2)

    local_ids = {p.get("arxiv_id") for p in papers if p.get("arxiv_id")}
    entries = [e for e in entries if e["arxiv_id"].split("v")[0] not in local_ids][:max_results]
    if not entries:
        return []

    feedback = db.feedback_summary()
    try:
        cand_vecs = await llm.embed_texts([f"{e['title']}. {e['summary'][:500]}" for e in entries])
    except Exception:  # noqa: BLE001
        cand_vecs = []

    out = []
    for i, e in enumerate(entries):
        sim = 0.0
        if base_vecs and cand_vecs:
            sim = max(tu.cosine(cand_vecs[i], b) for b in base_vecs)
        has_code = bool(GITHUB_RE.search(e["summary"] + " " + (e.get("comment") or "")))
        fb = feedback.get(e["arxiv_id"], {}).get("score", 0)
        score = 0.6 * sim + (0.15 if has_code else 0) + 0.02 * fb
        reasons = []
        if sim:
            reasons.append(f"与本地文献语义相关度 {sim:.0%}")
        if has_code:
            reasons.append("提供开源代码，复现性强")
        if fb:
            reasons.append(f"你的历史反馈 +{fb}")
        out.append({**e, "score": round(score, 3), "has_code": has_code,
                    "reason": "；".join(reasons) or "arXiv 最新相关论文"})
    out.sort(key=lambda x: x["score"], reverse=True)
    return out


def _parse_entries(xml_text: str) -> list[dict]:
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return []
    out = []
    for entry in root.findall("a:entry", NS):
        abs_url = _text(entry.find("a:id", NS)) or ""
        m = re.search(r"abs/([^v]+)(v\d+)?", abs_url)
        if not m:
            continue
        arxiv_id = m.group(1)
        version = m.group(2) or "v1"
        pdf_url = ""
        for link in entry.findall("a:link", NS):
            if link.get("title") == "pdf":
                pdf_url = link.get("href", "")
        out.append({
            "arxiv_id": arxiv_id,
            "version": version,
            "title": re.sub(r"\s+", " ", _text(entry.find("a:title", NS))).strip(),
            "summary": re.sub(r"\s+", " ", _text(entry.find("a:summary", NS))).strip(),
            "authors": [re.sub(r"\s+", " ", _text(a.find("a:name", NS))).strip()
                        for a in entry.findall("a:author", NS)],
            "published": (_text(entry.find("a:published", NS)) or "")[:10],
            "updated": (_text(entry.find("a:updated", NS)) or "")[:10],
            "comment": _text(entry.find("arxiv:comment", NS)),
            "categories": [c.get("term") for c in entry.findall("a:category", NS)],
            "abs_url": abs_url,
            "pdf_url": pdf_url or f"{settings.arxiv_pdf_url}/{arxiv_id}",
            "has_code": bool(GITHUB_RE.search((_text(entry.find("a:summary", NS)) or "") +
                                              (_text(entry.find("arxiv:comment", NS)) or ""))),
        })
    return out


def _text(node) -> str:
    return (node.text or "").strip() if node is not None else ""
