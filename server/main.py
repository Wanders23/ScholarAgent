"""FastAPI 应用：REST + SSE 接口层，前端静态资源托管。

接口分组：
  /api/library    文献上传与解析
  /api/papers     文献详情 / 页面渲染 / 引用 / 版本差异
  /api/rag        混合检索与抗幻觉问答
  /api/agent      Agent 规划与工具调用
  /api/graph      引用图谱 / 综述 / Future Work
  /api/writing    论文框架 / 架构图
  /api/viz        CSV 数据可视化
  /api/arxiv      arXiv 检索 / 入库 / 推荐
"""
from __future__ import annotations

import asyncio
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import db, library, llm, translate
from .agent import planner
from .analysis import experiment
from .config import settings
from .external import arxiv_client
from .graph import analysis
from .parsing import dedup, pdf_parser
from .parsing.ocr import engine_name as ocr_engine_name
from .rag import answer, hybrid, index
from .sse import sse_response
from .writing import copilot


@asynccontextmanager
async def lifespan(_: FastAPI):
    db.init_db()
    settings.generated_dir.mkdir(parents=True, exist_ok=True)
    yield


MAX_UPLOAD_BYTES = 50 * 1024 * 1024
MAX_FILES = 10


async def safe_sse(gen):
    """给流式生成器统一兜底：异常转成 error 事件，避免连接中断。"""
    try:
        async for item in gen:
            yield item
    except Exception as exc:  # noqa: BLE001
        yield {"type": "error", "message": f"流式生成失败：{type(exc).__name__}: {exc}"}

app = FastAPI(title="ScholarAgent API", version="2.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:8000", "http://localhost:8000"],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------- 基础
_HEALTH_CACHE: dict = {}


@app.get("/api/health")
async def health():
    async def _probe(key: str, coro, timeout: int):
        # 外部模型探测偶发缓慢或挂起：加超时 + 短缓存 + 沿用最近一次成功结果，
        # 避免健康检查接口被拖死或误报「未连接」
        now = time.monotonic()
        cached = _HEALTH_CACHE.get(key)
        if cached and now - cached[0] < 120:
            return cached[1]
        try:
            res = await asyncio.wait_for(coro, timeout)
        except Exception as exc:
            if cached:
                return cached[1]
            res = {"ok": False, "detail": f"探测超时或失败：{type(exc).__name__}"}
        _HEALTH_CACHE[key] = (now, res)
        return res

    llm_h, emb_h = await asyncio.gather(
        _probe("llm", llm.health(), 15),
        _probe("emb", llm.embedding_health(), 90))
    return {
        "llm": llm_h,
        "embedding": emb_h,
        "index": index.health(),
        "library": library.stats(),
        "ocr": {"enabled": settings.ocr_enabled,
                "engine": ocr_engine_name(),
                "tesseract_cmd": settings.tesseract_cmd or None,
                "lang": settings.ocr_lang},
        "paths": {"data": str(settings.data_path),
                  "db": str(settings.data_path / "scholar.db")},
        "config": settings.public_dict(),
    }


@app.get("/api/config")
async def get_config():
    return settings.public_dict()


# ---------------------------------------------------------------- 文献库
@app.get("/api/papers")
async def list_papers():
    return {
        "papers": [library.public_paper(p) for p in db.list_papers()],
        "stats": library.stats(),
    }


@app.post("/api/library/upload")
async def upload(files: list[UploadFile] = File(...)):
    results: list[dict] = []
    if len(files) > MAX_FILES:
        raise HTTPException(400, f"单次最多上传 {MAX_FILES} 个文件")
    for f in files:
        name = Path(f.filename or "untitled.pdf").name  # 防路径穿越
        if getattr(f, "size", None) and f.size > MAX_UPLOAD_BYTES:
            results.append({"filename": name,
                            "error": f"文件超过 {MAX_UPLOAD_BYTES // (1024 * 1024)}MB 限制"})
            continue
        data = await f.read()
        if len(data) > MAX_UPLOAD_BYTES:
            results.append({"filename": name,
                            "error": f"文件超过 {MAX_UPLOAD_BYTES // (1024 * 1024)}MB 限制"})
            continue
        if not data.startswith(b"%PDF"):
            results.append({"filename": name, "error": "不是有效的 PDF 文件"})
            continue
        try:
            res = await library.submit_upload(data, name)
            results.append({"filename": name, **res,
                            "paper": library.public_paper(res.get("paper")) if res.get("paper") else None})
        except Exception as exc:  # noqa: BLE001
            results.append({"filename": name, "error": f"{type(exc).__name__}: {exc}"})
    return {"results": results}


@app.get("/api/papers/{pid}")
async def paper_detail(pid: str):
    paper = db.get_paper(pid)
    if not paper:
        raise HTTPException(404, "文献不存在")
    out = library.public_paper(paper) or {}
    out["refs"] = db.refs_of(pid)
    return out


@app.get("/api/papers/{pid}/refs")
async def paper_refs(pid: str):
    return {"refs": db.refs_of(pid)}


@app.delete("/api/papers/{pid}")
async def delete_paper(pid: str):
    library.delete_paper(pid)
    return {"ok": True}


@app.post("/api/papers/{pid}/reindex")
async def reindex(pid: str):
    return await library.reindex(pid)


class ResolveReq(BaseModel):
    action: str = Field(pattern="^(keep_both|keep_new|keep_existing|delete)$")


@app.post("/api/papers/{pid}/resolve")
async def resolve(pid: str, req: ResolveReq):
    return await library.resolve(pid, req.action)


@app.get("/api/papers/{pid}/file")
async def paper_file(pid: str):
    paper = db.get_paper(pid)
    if not paper:
        raise HTTPException(404, "文献不存在")
    path = library.stored_path(paper)
    if not path.exists():
        raise HTTPException(404, "源文件缺失")
    return FileResponse(path, media_type="application/pdf", filename=paper["filename"])


@app.get("/api/papers/{pid}/pages/{page}.png")
async def page_image(pid: str, page: int, dpr: float = 1.6):
    paper = db.get_paper(pid)
    if not paper:
        raise HTTPException(404, "文献不存在")
    try:
        png = pdf_parser.render_page(library.stored_path(paper).read_bytes(), page, min(dpr, 3.0))
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(500, f"渲染失败：{exc}") from exc
    return Response(content=png, media_type="image/png",
                    headers={"Cache-Control": "public, max-age=86400"})


@app.get("/api/papers/{pid}/page-text")
async def page_text(pid: str, page: int = 1):
    paper = db.get_paper(pid)
    if not paper:
        raise HTTPException(404, "文献不存在")
    text = pdf_parser.page_text(library.stored_path(paper).read_bytes(), page)
    return {"page": page, "text": text}


@app.get("/api/papers/{pid}/diff/{other}")
async def version_diff(pid: str, other: str):
    new, old = db.get_paper(pid), db.get_paper(other)
    if not new or not old:
        raise HTTPException(404, "文献不存在")
    return dedup.diff_meta(new, old)


@app.post("/api/papers/{pid}/diff/{other}/summary")
async def version_diff_summary(pid: str, other: str):
    new, old = db.get_paper(pid), db.get_paper(other)
    if not new or not old:
        raise HTTPException(404, "文献不存在")

    async def gen():
        yield {"type": "status", "message": "正在对比两个版本的修订差异…"}
        from .llm import stream_chat
        async for tok in stream_chat([{"role": "user", "content": dedup.diff_prompt(new, old)}],
                                     temperature=0.2):
            yield {"type": "token", "text": tok}
        yield {"type": "done"}

    return sse_response(safe_sse(gen()))


# ---------------------------------------------------------------- RAG
class SearchReq(BaseModel):
    query: str
    k: int = 8
    paper_id: str | None = None


@app.post("/api/rag/search")
async def rag_search(req: SearchReq):
    hits = await hybrid.retrieve(req.query, k=req.k,
                                 paper_ids=[req.paper_id] if req.paper_id else None)
    return {"hits": [{**h, "text": h["text"][:900]} for h in hits]}


class QAReq(BaseModel):
    question: str
    paper_id: str | None = None
    k: int | None = None
    history: list[dict] = Field(default_factory=list)


@app.post("/api/rag/answer")
async def rag_answer(req: QAReq):
    return sse_response(answer.answer_stream(
        req.question, paper_ids=[req.paper_id] if req.paper_id else None,
        history=req.history, k=req.k))


@app.post("/api/agent/stream")
async def agent_stream(req: QAReq):
    return sse_response(planner.run_stream(
        req.question, history=req.history,
        paper_ids=[req.paper_id] if req.paper_id else None))


# ---------------------------------------------------------------- 翻译
class TranslateReq(BaseModel):
    text: str
    target: str = "zh"


@app.post("/api/translate/stream")
async def translate_stream(req: TranslateReq):
    async def gen():
        lang = "英文" if req.target == "en" else "中文"
        yield {"type": "status", "message": f"学术翻译 → {lang}"}
        async for tok in llm.stream_chat([
            {"role": "system", "content": f"你是学术翻译专家。翻译为{lang}，保留公式、引用编号与专业术语，"
                                          f"不要解释、不要扩写，只输出译文。"},
            {"role": "user", "content": req.text[:5000]},
        ], temperature=0.1):
            yield {"type": "token", "text": tok}
        yield {"type": "done"}

    return sse_response(safe_sse(gen()))


class PageTranslateReq(BaseModel):
    paper_id: str
    page: int
    target: str = "zh"


_tr_cache: dict[tuple[str, int, str], str] = {}
_align_cache: dict[tuple[str, int, str], list[str]] = {}


@app.post("/api/translate/page")
async def translate_page(req: PageTranslateReq):
    paper = db.get_paper(req.paper_id)
    if not paper:
        raise HTTPException(404, "文献不存在")
    key = (req.paper_id, req.page, req.target)
    if key in _tr_cache:
        return {"page": req.page, "translation": _tr_cache[key], "cached": True}
    text = pdf_parser.page_text(library.stored_path(paper).read_bytes(), req.page)
    if len(text.strip()) < 20:
        raise HTTPException(400, "该页没有可翻译的文本层（可能是扫描件）")
    lang = "英文" if req.target == "en" else "中文"
    translated = await llm.chat([
        {"role": "system", "content": f"你是学术翻译专家。把下面这一页论文翻译为{lang}，"
                                      f"保留章节编号、公式（用 LaTeX 行内）、引用标记 [n]，只输出译文。"},
        {"role": "user", "content": text[:6000]},
    ], temperature=0.1)
    _tr_cache[key] = translated
    if len(_tr_cache) > 200:
        _tr_cache.pop(next(iter(_tr_cache)))
    return {"page": req.page, "translation": translated, "cached": False}


class AlignedReq(BaseModel):
    paper_id: str
    page: int
    target: str = "zh"


@app.post("/api/translate/aligned")
async def translate_aligned(req: AlignedReq):
    """段落级双语对照（SSE）：先推送原文分段，再推送按编号对齐的译文。"""
    paper = db.get_paper(req.paper_id)
    if not paper:
        raise HTTPException(404, "文献不存在")

    async def gen():
        key = (req.paper_id, req.page, req.target)
        data = library.stored_path(paper).read_bytes()
        blocks = pdf_parser.page_blocks(data, req.page)
        segs, truncated = translate.segments_of(blocks)
        if not segs:
            yield {"type": "error",
                   "message": "该页没有可对照的文本层（可能是扫描件），请配置 OCR 后重试"}
            return
        yield {"type": "source", "page": req.page, "segments": segs, "truncated": truncated}
        if key in _align_cache:
            cached = _align_cache[key]
            for start in range(0, len(cached), 6):
                yield {"type": "batch", "start": start, "translations": cached[start:start + 6]}
            yield {"type": "done", "translations": cached, "complete": True, "cached": True}
            return
        merged: list[str] = [""] * len(segs)
        failed = 0
        for start in range(0, len(segs), 6):
            batch = segs[start:start + 6]
            try:
                part, _ = await translate.translate_segments(batch, req.target)
            except Exception as exc:  # noqa: BLE001
                failed += 1
                part = [""] * len(batch)
                yield {"type": "batch", "start": start, "translations": part,
                       "failed": True, "message": f"本批翻译失败：{exc}"}
                continue
            part = (part + [""] * len(batch))[:len(batch)]
            merged[start:start + len(part)] = part
            yield {"type": "batch", "start": start, "translations": part}
        complete = failed == 0 and all(merged)
        if complete and len("".join(merged)) <= 20000:
            _align_cache[key] = merged
            if len(_align_cache) > 300:
                _align_cache.pop(next(iter(_align_cache)))
        yield {"type": "done", "translations": merged, "complete": complete, "cached": False}

    return sse_response(gen())


# ---------------------------------------------------------------- 图谱
@app.get("/api/graph")
async def graph():
    return await analysis.analyze()


@app.post("/api/graph/survey")
async def graph_survey():
    return sse_response(safe_sse(analysis.survey_stream()))


@app.post("/api/graph/future")
async def graph_future():
    return sse_response(safe_sse(analysis.future_work_stream()))


# ---------------------------------------------------------------- 写作
class OutlineReq(BaseModel):
    topic: str


@app.post("/api/writing/outline")
async def writing_outline(req: OutlineReq):
    return sse_response(safe_sse(copilot.outline_stream(req.topic)))


class DraftReq(BaseModel):
    topic: str
    paper_ids: list[str] = Field(default_factory=list)


@app.post("/api/writing/draft")
async def writing_draft(req: DraftReq):
    return sse_response(safe_sse(copilot.draft_stream(req.topic, req.paper_ids or None)))


class ExportReq(BaseModel):
    topic: str = ""
    markdown: str
    format: str = "md"


@app.post("/api/writing/export")
async def writing_export(req: ExportReq):
    data, media, ext = copilot.export_document(req.topic, req.markdown, req.format)
    return Response(content=data, media_type=media,
                    headers={"Content-Disposition": f'attachment; filename="draft.{ext}"'})


class DiagramReq(BaseModel):
    kind: str = "mermaid"
    description: str


@app.post("/api/writing/diagram")
async def writing_diagram(req: DiagramReq):
    return await copilot.diagram(req.kind, req.description)


# ---------------------------------------------------------------- 数据可视化
def _prof_public(prof: dict) -> dict:
    return {k: v for k, v in prof.items() if k != "raw"}


@app.post("/api/viz/upload")
async def viz_upload(file: UploadFile = File(...)):
    if getattr(file, "size", None) and file.size > copilot.MAX_CSV_BYTES:
        raise HTTPException(400, f"CSV 超过 {copilot.MAX_CSV_BYTES // (1024 * 1024)}MB 限制")
    data = await file.read()
    try:
        prof = copilot.profile_csv(data)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(400, f"CSV 解析失败：{exc}") from exc
    ds = uuid.uuid4().hex[:10]
    settings.generated_dir.mkdir(parents=True, exist_ok=True)
    (settings.generated_dir / f"{ds}.csv").write_bytes(data)
    return {"dataset_id": ds, "filename": file.filename, "profile": _prof_public(prof)}


class ChartReq(BaseModel):
    dataset_id: str
    chart_type: str = "line"
    x: str | None = None
    y: list[str] = Field(default_factory=list)


def _load_dataset(ds: str):
    path = settings.generated_dir / f"{Path(ds).name}.csv"
    if not path.exists():
        raise HTTPException(404, "数据集不存在")
    return copilot.profile_csv(path.read_bytes())


@app.post("/api/viz/chart")
async def viz_chart(req: ChartReq):
    prof = _load_dataset(req.dataset_id)
    try:
        x, y = copilot.resolve_chart_axes(prof, req.chart_type, req.x, req.y)
        option = copilot.chart_option(prof, req.chart_type, x, y)
        code = copilot.matplotlib_code(req.chart_type, x, y)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return {"option": option, "x": x, "y": y, "code": code}


@app.post("/api/viz/caption")
async def viz_caption(req: ChartReq):
    prof = _load_dataset(req.dataset_id)
    try:
        x, y = copilot.resolve_chart_axes(prof, req.chart_type, req.x, req.y)
        text = await copilot.caption(prof, req.chart_type, x, y)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(502, f"图注生成失败：{type(exc).__name__}: {exc}") from exc
    if not (text or "").strip():
        raise HTTPException(502, "图注生成结果为空，请重试")
    return {"caption": text, "x": x, "y": y}


# ---------------------------------------------------------------- arXiv
class ArxivReq(BaseModel):
    query: str
    max_results: int = 6


@app.post("/api/arxiv/search")
async def arxiv_search(req: ArxivReq):
    return {"results": await arxiv_client.search(req.query, req.max_results)}


@app.get("/api/arxiv/latest")
async def arxiv_latest(category: str = "cs.CL", max_results: int = 6):
    return {"results": await arxiv_client.latest(category, max_results)}


@app.get("/api/arxiv/recommend")
async def arxiv_recommend(max_results: int = 6):
    return {"results": await arxiv_client.recommend_for_library(max_results)}


class IngestReq(BaseModel):
    arxiv_id: str


@app.post("/api/arxiv/ingest")
async def arxiv_ingest(req: IngestReq):
    try:
        res = await arxiv_client.ingest(req.arxiv_id)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(502, f"arXiv 抓取失败：{type(exc).__name__}: {str(exc)[:180]}") from exc
    return {"paper": res.get("paper"), "entry": res.get("entry"), "duplicate": res.get("duplicate")}


class FeedbackReq(BaseModel):
    paper_id: str | None = None
    arxiv_id: str | None = None
    vote: int = 1
    reason: str = ""


@app.post("/api/feedback")
async def feedback(req: FeedbackReq):
    db.add_feedback(req.paper_id, req.arxiv_id, req.vote, req.reason)
    return {"ok": True}


# ---------------------------------------------------------------- 实验对比
@app.get("/api/experiments/compare")
async def experiments_compare(paper_ids: str = ""):
    ids = [x for x in paper_ids.split(",") if x.strip()]
    return experiment.compare(ids or None)


class ExperimentReq(BaseModel):
    paper_ids: list[str] = Field(default_factory=list)
    force: bool = False


@app.post("/api/experiments/extract")
async def experiments_extract(req: ExperimentReq):
    return sse_response(experiment.extract_stream(req.paper_ids or None, force=req.force))


# ---------------------------------------------------------------- 静态资源
_web = settings.web_dir
if _web.exists():
    app.mount("/", StaticFiles(directory=str(_web), html=True), name="web")
