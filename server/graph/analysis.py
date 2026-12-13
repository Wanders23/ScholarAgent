"""引用图谱挖掘：PageRank / 介数中心性 / 社区发现，以及综述与 Future Work 去重。

图谱中节点=论文，边=引用（citing → cited，箭头指向被引文献）。
PageRank 高 = 被领域反复引用的“基石论文”；出度高入度低 = 衍生应用型论文。
"""
from __future__ import annotations

import asyncio
import json
import re
from typing import AsyncIterator

import networkx as nx

from .. import db, llm
from ..rag import hybrid, text_utils as tu
from . import citations

PALETTE = ["#2563eb", "#0d9488", "#c2410c", "#7c3aed", "#b91c1c", "#0369a1", "#65a30d", "#db2777"]


def _papers() -> list[dict]:
    return [p for p in db.list_papers() if p.get("is_latest", 1) and p["status"] != "error"]


async def analyze(semantic_fallback: bool = True) -> dict:
    papers = _papers()
    match = citations.match_references()
    edges = match["edges"]

    G = nx.DiGraph()
    for p in papers:
        G.add_node(p["id"], title=p.get("title") or p["filename"], year=p.get("year") or "")
    for e in edges:
        if e["source"] in G and e["target"] in G:
            G.add_edge(e["source"], e["target"], kind="citation")

    semantic_edges: list[dict] = []
    if semantic_fallback and G.number_of_edges() == 0 and len(papers) >= 2:
        semantic_edges = await _semantic_edges(papers)
        for e in semantic_edges:
            G.add_edge(e["source"], e["target"], kind="semantic")

    pagerank = nx.pagerank(G) if G.number_of_nodes() else {}
    betweenness = nx.betweenness_centrality(G) if G.number_of_nodes() > 2 else {}
    communities = _communities(G)

    nodes = []
    for p in papers:
        pid = p["id"]
        role = _role(pid, G, pagerank, betweenness)
        nodes.append({
            "id": pid,
            "title": p.get("title") or p["filename"],
            "filename": p["filename"],
            "year": p.get("year") or "",
            "authors": p.get("authors") or "",
            "arxiv_id": p.get("arxiv_id") or "",
            "pages": p.get("pages") or 0,
            "pagerank": round(float(pagerank.get(pid, 0.0)), 4),
            "in_citations": G.in_degree(pid) if pid in G else 0,
            "out_citations": G.out_degree(pid) if pid in G else 0,
            "betweenness": round(float(betweenness.get(pid, 0.0)), 4),
            "community": communities.get(pid, 0),
            "role": role,
        })
    nodes.sort(key=lambda n: n["pagerank"], reverse=True)

    links = [{
        "source": e["source"],
        "target": e["target"],
        "kind": "citation",
        "evidence": e.get("evidence", ""),
        "ref_page": e.get("ref_page"),
    } for e in edges if e["source"] in G and e["target"] in G]
    links += semantic_edges

    years = sorted({n["year"] for n in nodes if n["year"]})
    timeline = []
    for y in years:
        group = [n for n in nodes if n["year"] == y]
        timeline.append({"year": y, "papers": len(group),
                         "titles": [n["title"] for n in group][:6]})

    return {
        "nodes": nodes,
        "links": links,
        "stats": {
            "papers": len(nodes),
            "citation_edges": len(links) - len(semantic_edges),
            "semantic_edges": len(semantic_edges),
            "matched_refs": match["matched"],
            "total_refs": match["total"],
            "density": round(nx.density(G), 4) if G.number_of_nodes() > 1 else 0.0,
            "communities": len({n["community"] for n in nodes}),
            "most_cited": nodes[0]["title"] if nodes else "",
        },
        "timeline": timeline,
    }


def _communities(G: nx.DiGraph) -> dict[str, int]:
    if G.number_of_nodes() == 0:
        return {}
    try:
        groups = nx.community.greedy_modularity_communities(G.to_undirected())
        return {node: i for i, group in enumerate(groups) for node in group}
    except Exception:  # noqa: BLE001
        return {n: 0 for n in G.nodes}


def _role(pid: str, G: nx.DiGraph, pagerank: dict, betweenness: dict) -> str:
    if pid not in G:
        return "isolated"
    pr = pagerank.get(pid, 0.0)
    indeg, outdeg = G.in_degree(pid), G.out_degree(pid)
    if indeg >= 1 and pr >= max(pagerank.values() or [0]) * 0.8:
        return "seminal"
    if indeg >= 1 and betweenness.get(pid, 0) > 0.1:
        return "bridge"
    if indeg >= 1:
        return "core"
    if outdeg >= 1:
        return "derivative"
    return "isolated"


async def _semantic_edges(papers: list[dict]) -> list[dict]:
    """库内没有互引时，用摘要向量构建“语义亲缘”边，避免图谱空白。"""
    import numpy as np

    texts = [(p["id"], (p.get("abstract") or p.get("title") or "")[:1200]) for p in papers]
    try:
        vecs = await llm.embed_texts([t for _, t in texts])
    except Exception:  # noqa: BLE001
        return []
    if len(vecs) != len(texts):
        return []
    mat = np.array(vecs, dtype="float32")
    mat /= (np.linalg.norm(mat, axis=1, keepdims=True) + 1e-9)
    sim = mat @ mat.T
    edges = []
    for i in range(len(texts)):
        for j in range(i + 1, len(texts)):
            if sim[i, j] >= 0.6:
                edges.append({"source": texts[i][0], "target": texts[j][0],
                              "kind": "semantic", "evidence": f"摘要余弦相似度 {sim[i, j]:.2f}"})
    return edges


# ------------------------------------------------------------------ 综述
async def survey_stream() -> AsyncIterator[dict]:
    data = await analyze()
    nodes = data["nodes"]
    if not nodes:
        yield {"type": "error", "message": "文献库为空，无法生成综述。"}
        return

    ordered = sorted(nodes, key=lambda n: (n["year"] or "9999"))
    lines = []
    for n in ordered:
        p = db.get_paper(n["id"]) or {}
        lines.append(
            f"- {n['title']}（{n['year'] or '年份未知'}，PageRank {n['pagerank']:.3f}，"
            f"被引 {n['in_citations']} 次）：{(p.get('abstract') or '')[:220]}"
        )
    graph_txt = "\n".join(lines)
    stats = data["stats"]

    prompt = (
        "你是资深的领域综述作者。下面是本地文献库的引用图谱统计与各论文摘要。\n"
        f"图谱统计：{json.dumps(stats, ensure_ascii=False)}\n"
        f"文献清单（按年份）：\n{graph_txt}\n\n"
        "请输出一段 400-600 字的中文领域演进综述，要求：\n"
        "1) 按时间顺序梳理技术脉络，明确指出哪些是基石论文（依据 PageRank 与被引次数）；\n"
        "2) 说明论文之间的继承与改进关系，不要罗列无关内容；\n"
        "3) 结尾给出当前领域的技术趋势判断；\n"
        "4) 只使用上面给出的信息，不要编造未出现的论文或数据。"
    )
    async for tok in llm.stream_chat([{"role": "user", "content": prompt}], temperature=0.3):
        yield {"type": "token", "text": tok}
    yield {"type": "done", "stats": stats}


# ------------------------------------------------------------------ Future Work 去重
IDEA_HEAD_RE = re.compile(r"(?i)future|limitation|conclusion|discussion|outlook|展望|局限|未来")


def _candidate_passages(paper: dict) -> list[str]:
    chunks = db.chunks_of(paper["id"])
    picked, total = [], 0
    for c in chunks:
        if IDEA_HEAD_RE.search(c.get("heading") or "") or \
                re.search(r"(?i)\bfuture work\b|\bfuture research\b|\blimitations?\b", c["text"]):
            picked.append(c["text"][:900])
            total += len(c["text"])
        if total > 2600 or len(picked) >= 3:
            break
    if not picked:
        tail = chunks[-2:] if chunks else []
        picked = [c["text"][:800] for c in tail]
    return picked


async def _extract_ideas(paper: dict, sem: asyncio.Semaphore) -> list[dict]:
    passages = _candidate_passages(paper)
    if not passages:
        return []
    async with sem:
        try:
            raw = await llm.json_chat(
                "你是学术信息抽取器。只输出 JSON 数组，不要输出解释。",
                "从以下论文片段中抽取作者明确提出的未来研究方向（Future Work），"
                "每条不超过 40 字，最多 3 条。若没有，输出 []。\n"
                f"论文：{paper.get('title')}\n片段：\n" + "\n".join(passages),
            )
            items = _parse_json_list(raw)
        except Exception:  # noqa: BLE001
            return []
    return [{"text": str(x)[:120], "paper_id": paper["id"], "paper_title": paper.get("title"),
             "year": paper.get("year") or ""} for x in items if str(x).strip()][:3]


def _parse_json_list(raw: str) -> list:
    m = re.search(r"\[[\s\S]*\]", raw)
    if not m:
        return []
    try:
        data = json.loads(m.group(0))
        return data if isinstance(data, list) else []
    except json.JSONDecodeError:
        return [ln.strip("- •*\"',") for ln in raw.splitlines() if len(ln.strip()) > 8][:3]


async def future_work_stream() -> AsyncIterator[dict]:
    papers = [p for p in _papers() if p.get("year")]
    papers.sort(key=lambda p: p.get("year") or "")
    if not papers:
        yield {"type": "error", "message": "入库文献缺少年份信息，无法做时间线判断。"}
        return

    yield {"type": "status", "message": "提取各论文的 Future Work 段落…"}
    sem = asyncio.Semaphore(2)
    results = await asyncio.gather(*[_extract_ideas(p, sem) for p in papers[:8]])
    ideas = [i for group in results for i in group]

    # 语义去重
    unique: list[dict] = []
    for idea in ideas:
        if any(tu.jaccard(idea["text"], u["text"], k=2) > 0.6 for u in unique):
            continue
        unique.append(idea)
    unique = unique[:6]

    for idea in unique:
        yield {"type": "idea", "idea": idea}

    yield {"type": "status", "message": f"共 {len(ideas)} 条原始方向，去重后 {len(unique)} 条；逐条比对后续论文是否已解决…"}

    for idea in unique:
        later = [p["id"] for p in papers if (p.get("year") or "") > (idea["year"] or "")]
        judged = await _judge_idea(idea, later)
        yield {"type": "judged", "idea": idea, "result": judged}

    yield {"type": "done", "count": len(unique)}


async def _judge_idea(idea: dict, later_ids: list[str]) -> dict:
    if not later_ids:
        return {"status": "open", "evidence": "库内没有更晚发表的论文可供比对", "reason": "无法判定已被解决"}
    try:
        hits = await hybrid.retrieve(idea["text"], k=3, paper_ids=later_ids, rerank=False)
    except Exception:  # noqa: BLE001
        hits = []
    if not hits:
        return {"status": "open", "evidence": "后续论文中未检索到相关段落", "reason": "初步判定仍为开放问题"}
    ctx = "\n".join(f"[{i}] 《{h['paper_title']}》P{h['page']}：{h['text'][:300]}"
                    for i, h in enumerate(hits, 1))
    try:
        raw = await llm.json_chat(
            "你是严谨的论文评审。只输出 JSON 对象，字段：status(solved/partial/open)、reason(30字内)、evidence(引用原文片段，30字内)。",
            f"未来研究方向：{idea['text']}\n后续论文片段：\n{ctx}\n"
            "请判断该方向是否已被这些后续论文解决。没有直接证据时必须给 open，不得猜测。",
        )
        m = re.search(r"\{[\s\S]*\}", raw)
        data = json.loads(m.group(0)) if m else {}
        status = str(data.get("status", "open")).lower()
        if status not in ("solved", "partial", "open"):
            status = "open"
        return {"status": status, "reason": str(data.get("reason", ""))[:80],
                "evidence": str(data.get("evidence", ""))[:120],
                "sources": [{"title": h["paper_title"], "page": h["page"]} for h in hits]}
    except Exception:  # noqa: BLE001
        return {"status": "open", "reason": "判定失败，保守标注为开放问题", "evidence": "",
                "sources": [{"title": h["paper_title"], "page": h["page"]} for h in hits]}
