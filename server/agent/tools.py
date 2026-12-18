"""Agent 工具集：以 OpenAI Function Calling 规范注册，供规划器自主调用。"""
from __future__ import annotations

import json
import re

from .. import db, llm
from ..external import arxiv_client
from ..graph import analysis
from ..rag import answer, hybrid

TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "search_library",
            "description": "在本地文献库中做混合检索（向量+BM25），返回带 [S#] 编号的原文片段与页码，"
                           "适合回答细节问题、跨论文对比。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "检索问题或关键词"},
                    "k": {"type": "integer", "description": "返回片段数，默认 6"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_library",
            "description": "列出当前本地文献库的论文标题、作者、年份与页数。",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "arxiv_search",
            "description": "联网检索 arXiv 最新论文，返回标题、作者、摘要、是否开源。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "max_results": {"type": "integer"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "arxiv_add",
            "description": "按 arXiv 编号下载论文并解析入库（会建立向量索引，耗时较长）。",
            "parameters": {
                "type": "object",
                "properties": {"arxiv_id": {"type": "string", "description": "如 1706.03762"}},
                "required": ["arxiv_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "citation_graph",
            "description": "构建本地文献的引用图谱，返回基石论文（PageRank）、被引次数与领域统计。",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "translate",
            "description": "学术翻译（中英互译），保留专业术语与公式。",
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {"type": "string"},
                    "target": {"type": "string", "enum": ["zh", "en"]},
                },
                "required": ["text"],
            },
        },
    },
]

TOOL_NAMES = [t["function"]["name"] for t in TOOL_SCHEMAS]


async def execute(name: str, args: dict, state: dict) -> str:
    """执行工具并把可溯源来源写入 state['sources']。"""
    try:
        if name == "search_library":
            return await _search_library(args, state)
        if name == "list_library":
            return _list_library(state)
        if name == "arxiv_search":
            return await _arxiv_search(args)
        if name == "arxiv_add":
            return await _arxiv_add(args)
        if name == "citation_graph":
            return await _citation_graph()
        if name == "translate":
            return await _translate(args)
        return json.dumps({"error": f"未知工具 {name}"}, ensure_ascii=False)
    except Exception as exc:  # noqa: BLE001
        return json.dumps({"error": f"{type(exc).__name__}: {exc}"}, ensure_ascii=False)


async def _search_library(args: dict, state: dict) -> str:
    query = str(args.get("query") or "").strip()
    k = max(1, min(int(args.get("k") or 6), 10))
    paper_ids = state.get("paper_ids") or None
    hits = await hybrid.retrieve(query, k=k, paper_ids=paper_ids)
    if not hits:
        return json.dumps({"result": "文献库中没有相关内容" if not paper_ids else "该文献中未检索到相关内容"},
                          ensure_ascii=False)
    base = len(state.get("sources", []))
    lines = []
    for i, h in enumerate(hits, start=1):
        idx = base + i
        evidence = h.get("context") or h["text"]
        snippet = re.sub(r"\s+", " ", evidence)[:1200]
        lines.append(f"[S{idx}] 《{h['paper_title']}》第 {h['page']} 页：{snippet}")
        state.setdefault("sources", []).append({
            "index": idx, "paper_id": h["paper_id"], "title": h["paper_title"],
            "page": h["page"], "heading": h.get("heading", ""),
            "snippet": re.sub(r"\s+", " ", evidence)[:220], "bbox": h.get("bbox"),
            "text_full": evidence, "used": False,
        })
    return "\n\n".join(lines)


def _list_library(state: dict) -> str:
    papers = [p for p in db.list_papers() if p.get("is_latest", 1)]
    scope = state.get("paper_ids") or []
    if scope:
        papers = [p for p in papers if p["id"] in scope]
    if not papers:
        return "文献库为空。" if not scope else "选定文献不存在或未就绪。"
    return "\n".join(
        f"- {p['title']}（{p.get('authors') or '作者未知'}，{p.get('year') or '年份未知'}，"
        f"{p.get('pages') or 0} 页，状态 {p['status']}）" for p in papers
    )


async def _arxiv_search(args: dict) -> str:
    results = await arxiv_client.search(str(args.get("query") or ""),
                                        int(args.get("max_results") or 5))
    if not results:
        return "arXiv 未检索到结果。"
    return "\n\n".join(
        f"- [{r['arxiv_id']}] {r['title']}（{r['published']}）"
        f"{'｜开源代码' if r['has_code'] else ''}\n  摘要：{r['summary'][:200]}"
        for r in results
    )


async def _arxiv_add(args: dict) -> str:
    res = await arxiv_client.ingest(str(args.get("arxiv_id") or "").strip())
    paper = res.get("paper") or {}
    if not paper:
        return "入库失败：未能解析该 PDF。"
    return (f"已入库《{paper.get('title')}》，{paper.get('pages')} 页，"
            f"状态 {paper.get('status')}，去重结论：{(paper.get('dedup') or {}).get('verdict', {}).get('message', '无')}")


async def _citation_graph() -> str:
    data = await analysis.analyze()
    nodes = data["nodes"][:8]
    stats = data["stats"]
    return (
        f"图谱统计：{json.dumps(stats, ensure_ascii=False)}\n"
        + "\n".join(f"- {n['title']}（{n['year']}）PageRank={n['pagerank']}, 被引 {n['in_citations']}, "
                    f"角色 {n['role']}" for n in nodes)
    )


async def _translate(args: dict) -> str:
    text = str(args.get("text") or "")[:4000]
    target = "英文" if str(args.get("target")) == "en" else "中文"
    return await llm.chat([
        {"role": "system", "content": f"你是学术翻译专家。翻译为{target}，保留公式、术语与引用编号，只输出译文。"},
        {"role": "user", "content": text},
    ], temperature=0.1)
