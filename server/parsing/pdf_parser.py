"""PDF 细粒度解析：元数据、标题树、章节、表格、参考文献、扫描件识别、分块。

输出统一的 ParsedPaper 结构，供入库、检索、图谱、翻译等上层模块复用。
所有定位信息都保留页码，保证后续 RAG 溯源可以精确到“第 X 页”。
"""
from __future__ import annotations

import asyncio
import logging
import re
from dataclasses import dataclass, field

import pymupdf as fitz

from ..config import settings
from . import ocr

log = logging.getLogger(__name__)

ARXIV_ID_RE = re.compile(r"arxiv[:\s]*(\d{4}\.\d{4,5})(v\d+)?", re.I)
ARXIV_FILE_RE = re.compile(r"(\d{4}\.\d{4,5})(v\d+)?", re.I)
YEAR_RE = re.compile(r"\b(19[5-9]\d|20[0-4]\d)\b")
HEADING_NUM_RE = re.compile(r"^\s*(?:\d+(?:\.\d+){0,3}|[IVX]{1,4})[\.\s、]\s*\S")
REF_HEADINGS = {"references", "reference", "bibliography", "参考文献", "引用文献"}


@dataclass
class ParsedPaper:
    filename: str
    pages: int = 0
    title: str = ""
    authors: str = ""
    year: str = ""
    venue: str = ""
    abstract: str = ""
    arxiv_id: str = ""
    arxiv_version: int = 1
    is_scanned: bool = False
    ocr_engine: str | None = None
    toc: list[dict] = field(default_factory=list)
    sections: list[dict] = field(default_factory=list)
    tables: list[dict] = field(default_factory=list)
    refs: list[dict] = field(default_factory=list)
    chunks: list[dict] = field(default_factory=list)
    page_texts: list[str] = field(default_factory=list)
    full_text: str = ""
    char_count: int = 0
    tables_count: int = 0

    def to_meta(self) -> dict:
        return {
            "filename": self.filename,
            "pages": self.pages,
            "title": self.title,
            "authors": self.authors,
            "year": self.year,
            "venue": self.venue,
            "abstract": self.abstract,
            "arxiv_id": self.arxiv_id,
            "arxiv_version": self.arxiv_version,
            "is_scanned": self.is_scanned,
            "ocr_engine": self.ocr_engine,
            "toc": self.toc,
            "sections": self.sections,
            "tables": self.tables,
            "refs_count": len(self.refs),
            "char_count": self.char_count,
            "tables_count": self.tables_count,
        }


# ------------------------------------------------------------------ 主入口
async def parse_pdf(data: bytes, filename: str) -> ParsedPaper:
    parsed = await asyncio.to_thread(_parse_sync, data, filename)
    if parsed.is_scanned and settings.ocr_enabled:
        texts, engine = await _ocr_pass(data)
        if texts:
            parsed.ocr_engine = engine
            for i, t in texts.items():
                if 0 <= i < len(parsed.page_texts):
                    # 扫描件每页都可能有 arXiv 竖排水印与版权声明，统一清理
                    parsed.page_texts[i] = _clean_scan_text(t)
            parsed.full_text = "\n".join(parsed.page_texts)
            parsed.char_count = len(parsed.full_text)
            # OCR 成功后整篇重建：标题树/表格依赖原始 PDF 版面，引用与分块依赖识别文本
            doc = fitz.open(stream=data, filetype="pdf")
            try:
                body_size = _detect_body_size(doc)
                parsed.toc = _extract_toc(doc, body_size)
                parsed.sections = _build_sections(parsed.toc, parsed.pages)
                parsed.tables = _extract_tables(doc, parsed.pages)
                parsed.tables_count = len(parsed.tables)
                _fill_semantics(parsed, doc.metadata or {})
                _drop_title_heading(parsed)
                parsed.refs = _extract_refs(doc, parsed.toc, parsed.page_texts)
                _build_chunks(parsed, doc)
            finally:
                doc.close()
    return parsed


def _parse_sync(data: bytes, filename: str) -> ParsedPaper:
    doc = fitz.open(stream=data, filetype="pdf")
    p = ParsedPaper(filename=filename, pages=len(doc))
    p.page_texts = [page.get_text("text") for page in doc]
    p.full_text = "\n".join(p.page_texts)
    p.char_count = len(p.full_text)
    p.is_scanned = p.pages > 0 and (p.char_count / max(p.pages, 1) < 120)

    if p.is_scanned:
        # 扫描件无文本层：只保留页数语义，暂不建 chunks，避免占位文本伪装成证据
        p.page_texts = [f"（第 {i + 1} 页为扫描图像，未识别文本）" for i in range(p.pages)]
        p.full_text = "\n".join(p.page_texts)
        p.char_count = 0

    body_size = _detect_body_size(doc)
    p.toc = _extract_toc(doc, body_size)
    p.sections = _build_sections(p.toc, p.pages)
    p.tables = _extract_tables(doc, p.pages)
    p.tables_count = len(p.tables)
    if not p.is_scanned:
        # 扫描件只有占位页文本，猜标题/作者会把占位内容写进元数据
        _fill_semantics(p, doc.metadata or {})
        _drop_title_heading(p)
        p.refs = _extract_refs(doc, p.toc, p.page_texts)
        _build_chunks(p, doc)
    return p


def _drop_title_heading(p: ParsedPaper) -> None:
    """论文标题常被字号规则误判为一级标题，这里按相似度剔除并重建章节。"""
    from difflib import SequenceMatcher

    def norm(s: str) -> str:
        return re.sub(r"\s+", " ", (s or "").lower()).strip()

    kept = [t for t in p.toc
            if not (t["page"] == 1
                    and SequenceMatcher(None, norm(t["title"]), norm(p.title)).ratio() > 0.85)]
    if len(kept) != len(p.toc):
        p.toc = kept
        p.sections = _build_sections(p.toc, p.pages)


async def _ocr_pass(data: bytes) -> tuple[dict[int, str], str | None]:
    doc = fitz.open(stream=data, filetype="pdf")
    try:
        return await ocr.ocr_document(doc)
    finally:
        doc.close()


SCAN_BOILERPLATE_RE = re.compile(
    r"(?i)(reproduce the tables and figures|for use in journalistic|hereby grants|"
    r"permission to reproduce|proper attribution is provided|all rights reserved|"
    r"conference on neural information processing|advances in neural information|"
    r"proceedings of the \d|preprint\. under review)"
)

# arXiv 每页左侧竖排的编号水印，OCR 常把它拆成零散符号插进正文
SCAN_SIDEBAR_INLINE_RE = re.compile(
    r"(?i)(?:arxiv:\s*)?\b\d{4}\.\d{4,5}v\d+\s*\[[^\]]{0,14}\]\s*\d{1,2}\s+[a-z]{3}\s+\d{4}\b"
)
SCAN_NOISE_TOKEN_RE = re.compile(r"(?<=\s)[><|~^`]{1,3}(?=\s)")


def _clean_scan_text(text: str) -> str:
    """清理扫描件 OCR 噪声：版权声明、arXiv 竖排水印、零散符号行。"""
    out: list[str] = []
    for ln in text.splitlines():
        raw = ln.strip()
        if not raw:
            continue
        if SCAN_BOILERPLATE_RE.search(raw):
            continue
        # 纯符号行 / 只有 1–2 个字符的侧栏残片
        if len(raw) <= 3 and not re.search(r"[A-Za-z]{2,}", raw):
            continue
        raw = SCAN_SIDEBAR_INLINE_RE.sub("", raw)
        raw = SCAN_NOISE_TOKEN_RE.sub(" ", raw)
        raw = re.sub(r"\s{2,}", " ", raw).strip()
        if raw:
            out.append(raw)
    return "\n".join(out)



# ------------------------------------------------------------------ 版面
def _detect_body_size(doc) -> float:
    """用前几页的字号加权众数估计正文字号，作为标题判定基准。"""
    counter: dict[float, int] = {}
    for page in doc[: min(5, len(doc))]:
        try:
            blocks = page.get_text("dict")["blocks"]
        except Exception:  # noqa: BLE001
            continue
        for b in blocks:
            for line in b.get("lines", []):
                for span in line.get("spans", []):
                    size = round(float(span.get("size", 0)), 1)
                    if 5 < size < 40:
                        counter[size] = counter.get(size, 0) + len(span.get("text", ""))
    if not counter:
        return 10.0
    return max(counter.items(), key=lambda kv: kv[1])[0]


def _extract_toc(doc, body_size: float) -> list[dict]:
    """优先使用 PDF 原生书签，缺失时按字号 + 编号规则重建标题树。"""
    try:
        native = doc.get_toc(simple=True)
    except Exception:  # noqa: BLE001
        native = []
    if len(native) >= 3:
        return [{"level": min(int(lv), 3), "title": t.strip(), "page": int(pg)}
                for lv, t, pg in native if t.strip()]

    toc: list[dict] = []
    seen: set[tuple[str, int]] = set()
    for page_no, page in enumerate(doc, start=1):
        try:
            blocks = page.get_text("dict")["blocks"]
        except Exception:  # noqa: BLE001
            continue
        for b in blocks:
            for line in b.get("lines", []):
                spans = line.get("spans", [])
                if not spans:
                    continue
                text = "".join(s.get("text", "") for s in spans).strip()
                if not (3 <= len(text) <= 110):
                    continue
                size = max(float(s.get("size", 0)) for s in spans)
                bold = any("bold" in s.get("font", "").lower() for s in spans)
                numbered = bool(HEADING_NUM_RE.match(text))
                is_head = (size >= body_size + 1.2 and not text.endswith(".")) or \
                          (numbered and size >= body_size - 0.2)
                if not is_head:
                    continue
                if text.lower().startswith(("arxiv:", "doi", "http", "www")):
                    continue
                if re.fullmatch(r"[\d\s\-–]+", text):
                    continue
                key = (text.lower(), page_no)
                if key in seen:
                    continue
                seen.add(key)
                level = 1 if size >= body_size + 3 or (bold and numbered and size >= body_size + 1) else 2
                if numbered and re.match(r"^\s*\d+\.\d+\.\d", text):
                    level = 3
                elif numbered and re.match(r"^\s*\d+\.\d", text):
                    level = 2
                toc.append({"level": level, "title": text, "page": page_no})
    return toc[:300]


def _build_sections(toc: list[dict], pages: int) -> list[dict]:
    heads = [t for t in toc if t["level"] <= 2]
    sections: list[dict] = []
    for i, h in enumerate(heads):
        end = heads[i + 1]["page"] if i + 1 < len(heads) else pages
        sections.append({
            "title": h["title"],
            "page": h["page"],
            "end_page": max(end, h["page"]),
            "level": h["level"],
        })
    return sections


def _extract_tables(doc, pages: int) -> list[dict]:
    """表格抽取；百页长文档只扫描前 30 页，避免时间爆炸。"""
    if pages > 120:
        return []
    out: list[dict] = []
    for i in range(min(pages, 30)):
        if len(out) >= 12:
            break
        page = doc[i]
        try:
            if len(page.get_text("text").strip()) < 200:
                continue
            finder = page.find_tables()
            for tab in finder.tables[:2]:
                md = tab.to_markdown()
                if md and len(md) > 30:
                    out.append({"page": i + 1, "markdown": md[:4000]})
        except Exception:  # noqa: BLE001
            continue
    return out


# ------------------------------------------------------------------ 语义信息
def _fill_semantics(p: ParsedPaper, meta: dict) -> None:
    text = p.full_text
    first = p.page_texts[0] if p.page_texts else ""

    # arXiv 编号与版本
    m = ARXIV_ID_RE.search(text[:20000]) or ARXIV_FILE_RE.search(p.filename)
    if m:
        p.arxiv_id = m.group(1)
        p.arxiv_version = int((m.group(2) or "v1")[1:])

    # 年份：arXiv 编号前两位（YYMM）→ 首页年份
    if p.arxiv_id:
        p.year = "20" + p.arxiv_id[:2]
    if not p.year:
        ym = YEAR_RE.search(first)
        p.year = ym.group(1) if ym else ""

    # 标题：优先首页最大字号行，其次 PDF 元数据
    title = _guess_title(first, p.filename)
    if not title:
        t = str(meta.get("title") or "")
        if len(t) > 6 and "microsoft" not in t.lower() and "untitled" not in t.lower():
            title = t.strip()
    p.title = title or p.filename.rsplit(".", 1)[0]

    p.authors = _guess_authors(first, p.title)

    # 摘要：从 abstract 关键词截取到 introduction / keywords
    abstract_src = first + "\n" + (p.page_texts[1] if len(p.page_texts) > 1 else "")
    am = re.search(r"(?is)\babstract\b[\s:.\-—]*(.{80,3000}?)(?:\n\s*\n|\bintroduction\b|\bkeywords?\b|\bindex terms\b)", abstract_src)
    if am:
        p.abstract = re.sub(r"\s+", " ", am.group(1)).strip()[:2000]
    if not p.abstract:
        for s in p.sections:
            if "abstract" in s["title"].lower():
                p.abstract = re.sub(r"\s+", " ", _page_slice(p, s["page"], s["end_page"]))[:2000]
                break

    # 会议 / 期刊
    vm = re.search(
        r"(?i)(proceedings of[^.\n]{3,80}|journal of[^.\n]{3,60}|\b(?:ACL|EMNLP|NAACL|NeurIPS|ICML|ICLR|CVPR|AAAI|SIGIR)\b\s*20\d{2})",
        first,
    )
    p.venue = vm.group(1).strip() if vm else ("arXiv preprint" if p.arxiv_id else "")


def _page_slice(p: ParsedPaper, start: int, end: int) -> str:
    return "\n".join(p.page_texts[max(start - 1, 0):max(end, start)])


def _guess_title(first_page: str, filename: str) -> str:
    lines = [ln.strip() for ln in first_page.splitlines() if ln.strip()]
    for ln in lines[:12]:
        low = ln.lower()
        if len(ln) < 12 or len(ln) > 220:
            continue
        if low.startswith(("arxiv", "doi", "http", "www", "published", "under review", "preprint")):
            continue
        if any(k in low for k in ("conference paper", "copyright", "permission", "proceedings of the")):
            continue
        if "@" in ln or re.fullmatch(r"[\d\s.,\-]+", ln):
            continue
        if ln.count(" ") >= 2:
            return re.sub(r"\s+", " ", ln)
    return filename.rsplit(".", 1)[0].replace("_", " ")


def _guess_authors(first_page: str, title: str) -> str:
    if not title:
        return ""
    idx = first_page.find(title)
    if idx < 0:
        idx = first_page.find(title[:30])
    if idx < 0:
        return ""
    tail = first_page[idx + len(title): idx + len(title) + 400]
    lines = [ln.strip() for ln in tail.splitlines() if ln.strip()]
    names: list[str] = []
    for ln in lines[:4]:
        if "@" in ln or re.search(r"(?i)abstract|university|institute|department", ln):
            break
        if len(ln) > 160:
            break
        cleaned = re.sub(r"[\*†‡\d]", "", ln).strip(" ,;")
        if cleaned and len(cleaned) > 2:
            names.append(cleaned)
        if len(names) >= 2:
            break
    return ", ".join(names)[:300]


# ------------------------------------------------------------------ 参考文献
def _extract_refs(doc, toc: list[dict], page_texts: list[str]) -> list[dict]:
    start_page = None
    for h in toc:
        if h["title"].strip().lower().rstrip(":") in REF_HEADINGS:
            start_page = h["page"]
    if start_page is None:
        for i, txt in enumerate(page_texts):
            if re.search(r"(?im)^\s*(references|bibliography)\s*$", txt):
                start_page = i + 1
                break
    if start_page is None:
        return []

    raw_parts: list[str] = []
    total = 0
    for txt in page_texts[start_page - 1:]:
        raw_parts.append(txt)
        total += len(txt)
        if total >= 120_000:  # 按字符上限读到文末，而不是固定 6 页
            break
    raw = "\n".join(raw_parts)
    raw = re.sub(r"(?im)^\s*(references|bibliography|参考文献)\s*$", "", raw, count=1)
    entries = _split_references(raw)

    refs: list[dict] = []
    for raw_entry in entries:
        entry = re.sub(r"\s+", " ", raw_entry).strip(" .;")
        if len(entry) < 20:
            continue
        ym = YEAR_RE.search(entry)
        am = ARXIV_ID_RE.search(entry) or ARXIV_FILE_RE.search(entry)
        refs.append({
            "raw": entry[:1200],
            "title": _guess_ref_title(entry),
            "authors": entry[:120].split(".")[0][:120],
            "year": ym.group(1) if ym else "",
            "arxiv_id": am.group(1) if am else "",
            "page": start_page,
        })
        if len(refs) >= 200:
            break
    return refs


def _split_references(raw: str) -> list[str]:
    # 形式一：[1] xxx / [1]xxx
    parts = re.split(r"(?m)(?:^|\n)\s*\[\d{1,3}\]\s*", raw)
    parts = [p for p in parts if len(p.strip()) > 20]
    if len(parts) >= 3:
        return parts
    # 形式二：1. xxx（按行首编号）
    parts = re.split(r"(?m)(?:^|\n)\s*\d{1,3}\.\s+", raw)
    parts = [p for p in parts if len(p.strip()) > 20]
    if len(parts) >= 3:
        return parts
    # 形式三：按年份断句兜底
    chunks = re.split(r"(?<=\.)\s+(?=[A-Z][^.]{2,60}(?:19|20)\d{2})", raw)
    chunks = [c for c in chunks if len(c.strip()) > 40]
    return chunks if len(chunks) >= 2 else ([raw] if len(raw) > 60 else [])


def _guess_ref_title(entry: str) -> str:
    quoted = re.search(r"[\"“”']([^\"“”']{12,180})[\"“”']", entry)
    if quoted:
        return quoted.group(1).strip()
    body = re.sub(r"^\[?\d+\]?\s*", "", entry)
    segments = [s.strip(" .") for s in re.split(r"(?<=[.?!])\s+", body) if s.strip()]
    best, best_score = "", 0.0
    for seg in segments[:5]:
        low = seg.lower()
        if len(seg) < 18 or len(seg) > 220:
            continue
        score = min(len(seg), 120) / 120
        if re.search(r"\bet al\b|^in\s|proceedings|journal|arxiv|preprint|neurips|acl\b|cvpr|icml|iclr", low):
            score -= 0.8
        if len(seg.split()) < 3:
            score -= 0.6
        if sum(1 for w in seg.split() if w[:1].isupper()) >= 3 and not re.search(r"[a-z]{4,}", seg):
            score -= 0.3
        if score > best_score:
            best, best_score = seg, score
    return (best or body)[:200]


# ------------------------------------------------------------------ 分块
def _references_start_page(doc, toc: list[dict]) -> int:
    """参考文献起始页：优先目次，其次扫描页面顶部标题，用于剔除引用区。"""
    for h in toc:
        if (h.get("title") or "").strip().lower().rstrip(".") in REF_HEADINGS:
            return int(h["page"])
    for i in range(len(doc)):
        head = doc[i].get_text("text")[:600]
        if re.search(r"(?im)^\s*(references|bibliography|参考文献)\s*$", head):
            return i + 1
    return 0


def _page_layout_blocks(doc, page_no: int) -> list[dict]:
    """按版面块读取一页：去页眉页脚/页码，双栏按“整栏宽块 → 左栏 → 右栏”排序。"""
    page = doc[page_no - 1]
    W, H = float(page.rect.width), float(page.rect.height)
    raw: list[dict] = []
    for b in page.get_text("blocks"):
        if len(b) >= 7 and b[6] != 0:  # 图片块
            continue
        text = str(b[4] or "").strip()
        if not text:
            continue
        x0, y0, x1, y1 = float(b[0]), float(b[1]), float(b[2]), float(b[3])
        if y1 < H * 0.04 or y0 > H * 0.96:
            continue
        if re.fullmatch(r"[\s\d\-–—.·]+", text):
            continue
        raw.append({"text": text, "x0": x0, "y0": y0, "x1": x1, "y1": y1})
    if not raw:
        return []
    mid = W / 2
    left = [b for b in raw if b["x1"] <= mid + W * 0.03]
    right = [b for b in raw if b["x0"] >= mid - W * 0.03]
    if len(left) < 2 or len(right) < 2:
        return sorted(raw, key=lambda b: b["y0"])
    full = [b for b in raw if b["x1"] - b["x0"] > W * 0.72]
    full_ids = {id(b) for b in full}
    rest = [b for b in raw if id(b) not in full_ids]
    left = [b for b in rest if (b["x0"] + b["x1"]) / 2 < mid]
    right = [b for b in rest if (b["x0"] + b["x1"]) / 2 >= mid]
    return (sorted(full, key=lambda b: b["y0"])
            + sorted(left, key=lambda b: b["y0"])
            + sorted(right, key=lambda b: b["y0"]))


def _union_bbox(bbox: list[float] | None, block: dict) -> list[float]:
    if not bbox:
        return [round(block["x0"], 1), round(block["y0"], 1),
                round(block["x1"], 1), round(block["y1"], 1)]
    return [round(min(bbox[0], block["x0"]), 1), round(min(bbox[1], block["y0"]), 1),
            round(max(bbox[2], block["x1"]), 1), round(max(bbox[3], block["y1"]), 1)]


def _build_chunks(p: ParsedPaper, doc=None) -> None:
    """块级分块：保留段落边界与物理 bbox，剔除参考文献区，不跨页硬切。"""
    if doc is None or p.is_scanned:
        _build_chunks_text(p)
        return
    ref_start = _references_start_page(doc, p.toc)
    headings = sorted(p.toc, key=lambda h: h["page"])
    chunks: list[dict] = []
    for page_no in range(1, min(p.pages, len(doc)) + 1):
        if ref_start and page_no >= ref_start:
            break
        heading = ""
        for h in headings:
            if h["page"] <= page_no:
                heading = h["title"]
            else:
                break
        buf: list[str] = []
        chars = 0
        bbox: list[float] | None = None

        def flush() -> None:
            nonlocal buf, chars, bbox
            if buf:
                chunks.append({"page": page_no, "heading": heading,
                               "text": "\n\n".join(buf), "bbox": bbox})
            buf, chars, bbox = [], 0, None

        for block in _page_layout_blocks(doc, page_no):
            text = _clean_page_text(block["text"])
            if len(text) < 2:
                continue
            if chars and chars + len(text) > settings.chunk_size:
                flush()
            buf.append(text)
            chars += len(text) + 2
            bbox = _union_bbox(bbox, block)
        flush()

    if chunks:
        p.chunks = chunks
    else:
        _build_chunks_text(p)


def _build_chunks_text(p: ParsedPaper) -> None:
    chunks: list[dict] = []
    headings = sorted(p.toc, key=lambda h: h["page"])
    for page_no, text in enumerate(p.page_texts, start=1):
        text = _clean_page_text(text)
        if len(text) < 20:
            continue
        heading = ""
        for h in headings:
            if h["page"] <= page_no:
                heading = h["title"]
            else:
                break
        for piece in _pack(text, settings.chunk_size, settings.chunk_overlap):
            chunks.append({"page": page_no, "heading": heading, "text": piece, "bbox": None})
    p.chunks = chunks


def _clean_page_text(text: str) -> str:
    lines = []
    for ln in text.splitlines():
        s = ln.strip()
        if not s:
            continue
        if re.fullmatch(r"[\d\s\-–—]+", s):  # 纯页码
            continue
        if re.match(r"(?i)^(preprint\.?\s*under review|under review|arxiv:\s*\d{4}\.\d{4,5}(v\d+)?|"
                    r"all rights reserved|copyright\s*©|©\s*\d{4})", s):
            continue
        lines.append(s)
    return "\n".join(lines)


def _pack(text: str, size: int, overlap: int) -> list[str]:
    paras = [x.strip() for x in re.split(r"\n{1,}", text) if x.strip()]
    out: list[str] = []
    buf = ""
    for para in paras:
        if len(buf) + len(para) + 1 <= size:
            buf = f"{buf}\n{para}".strip()
            continue
        if buf:
            out.append(buf)
        if len(para) > size:
            step = max(size - overlap, 200)
            for i in range(0, len(para), step):
                out.append(para[i:i + size])
            buf = ""
        else:
            buf = para
    if buf:
        out.append(buf)
    return out


# ------------------------------------------------------------------ 渲染
def render_page(data: bytes, page_no: int, dpr: float = 1.6) -> bytes:
    doc = fitz.open(stream=data, filetype="pdf")
    try:
        idx = min(max(page_no - 1, 0), len(doc) - 1)
        pix = doc[idx].get_pixmap(matrix=fitz.Matrix(dpr, dpr))
        return pix.tobytes("png")
    finally:
        doc.close()


def page_text(data: bytes, page_no: int) -> str:
    doc = fitz.open(stream=data, filetype="pdf")
    try:
        idx = min(max(page_no - 1, 0), len(doc) - 1)
        return doc[idx].get_text("text")
    finally:
        doc.close()


def page_blocks(data: bytes, page_no: int) -> list[str]:
    """按版面文本块切段，供段落级双语对照使用（双栏重排、去页眉页脚/页码）。"""
    doc = fitz.open(stream=data, filetype="pdf")
    try:
        idx = min(max(page_no - 1, 0), len(doc) - 1)
        out: list[str] = []
        for block in _page_layout_blocks(doc, idx + 1):
            text = _clean_page_text(block["text"])
            if len(text) >= 10:
                out.append(text)
        return out
    finally:
        doc.close()
