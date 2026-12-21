"""引用图谱挖掘：PageRank / 介数中心性 / 社区发现，以及综述与 Future Work 去重。

图谱中节点=论文，边=引用（citing → cited，箭头指向被引文献）。
PageRank 高 = 被领域反复引用的“基石论文”；出度高入度低 = 衍生应用型论文。
库内论文引用了但未入库的文献，作为灰色“外部引用节点”展开，避免小库图谱过于稀疏。
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import re
from typing import AsyncIterator

import networkx as nx

from .. import db, llm
from ..rag import hybrid, text_utils as tu
from . import citations

PALETTE = ["#2563eb", "#0d9488", "#c2410c", "#7c3aed", "#b91c1c", "#0369a1", "#65a30d", "#db2777"]
MAX_EXTERNAL = 30

JUNK_TITLE_RE = re.compile(
    r"^(journal of|proceedings of|ieee transactions|acm transactions|"
    r"machine learning research|neural information processing|"
    r"arxiv preprint|preprint\b|vol\.?\s*\d+|pp\.?\s*\d+)",
    re.I,
)

# 形如 "Machine Learning Research 21 (2020) 1-67" 的页眉/卷期页串
JOURNAL_VOLUME_RE = re.compile(
    r"^[A-Za-z .&-]{4,120}?\s+\d{1,4}\s*\(\s*(19|20)\d{2}\s*\)\s*\d+\s*[-–]\s*\d+\s*$"
)


def clean_paper_title(title: str, filename: str = "", fallback_id: str = "") -> str:
    """清洗误解析的标题：去掉期刊前缀与卷期页码尾巴，脏标题回退为文件名或 id。"""
    t = re.sub(r"\s+", " ", (title or "")).strip()

    # 去掉常见页眉/期刊前缀
    t = re.sub(
        r"^(?:journal of|proceedings of|ieee transactions|acm transactions|"
        r"machine learning research)\s*[^.;:]{0,120}?(?:\b(?:19|20)\d{2}\b)?\s*",
        "",
        t,
        flags=re.I,
    ).strip()

    # 去掉 "21 (2020) 1-67" 这种卷期页码尾巴
    t = re.sub(
        r"\s+\d{1,4}\s*\(\s*(?:19|20)\d{2}\s*\)\s*\d+\s*[-–]\s*\d+\s*$",
        "",
        t,
    ).strip()

    if (
        not t
        or JUNK_TITLE_RE.match(t)
        or JOURNAL_VOLUME_RE.match(t)
        or re.fullmatch(r"[\d\s\-–,.()]+", t)
        or len(t) < 4
    ):
        t = (filename or fallback_id or "untitled").rsplit(".", 1)[0]
    return t[:120]


def _papers() -> list[dict]:
    return [p for p in db.list_papers() if p.get("is_latest", 1) and p["status"] == "ready"]


def _norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", str(s or "")).strip().lower()


def _ref_year(raw: str, fallback: str = "") -> str:
    m = re.search(r"(?<!\d)(19|20)\d{2}(?!\d)", raw or "")
    return m.group(0) if m else (fallback or "")


def _external_refs(papers: list[dict]) -> tuple[list[dict], list[dict]]:
    """把库内论文引用到、但库内没有的文献展开为外部节点（按被引次数合并）。"""
    latest = {p["id"] for p in papers}
    all_papers = {p["id"]: p for p in db.list_papers()}
    archived_by_title = {
        citations.normalize(p.get("title") or ""): p
        for p in all_papers.values() if not p.get("is_latest", 1) and p["status"] != "error"
    }

    groups: dict[str, dict] = {}
    for ref in db.all_refs():
        citing = all_papers.get(ref["paper_id"])
        if not citing or citing["id"] not in latest or ref.get("matched_paper_id"):
            continue
        ref_arxiv = (ref.get("arxiv_id") or "").strip()
        title = (ref.get("title") or "").strip()
        norm_title = citations.normalize(title)
        # 首页摘要常被误识别成参考文献，若与当前论文同 arXiv 号/同标题则视为自引
        if ref_arxiv and ref_arxiv == (citing.get("arxiv_id") or ""):
            continue
        if norm_title and norm_title == citations.normalize(citing.get("title") or ""):
            continue
        if len(norm_title) < 8 and not ref_arxiv:
            continue
        key = f"arxiv:{ref_arxiv}" if ref_arxiv else f"title:{norm_title[:80]}"
        group = groups.setdefault(key, {"refs": [], "citing": set()})
        group["refs"].append(ref)
        group["citing"].add(ref["paper_id"])

    ranked = sorted(groups.items(), key=lambda kv: (-len(kv[1]["citing"]), -len(kv[1]["refs"])))
    nodes: list[dict] = []
    edges: list[dict] = []
    for key, group in ranked[:MAX_EXTERNAL]:
        first = group["refs"][0]
        raw = first.get("raw") or ""
        raw_title = (first.get("title") or re.sub(r"\s+", " ", raw))[:110].strip()
        if len(raw_title) < 15:  # 过滤只解析出 “Scale.” 之类的残缺条目
            continue
        title = clean_paper_title(raw_title, "", key)
        if len(title) < 4:
            continue
        ref_arxiv = (first.get("arxiv_id") or "").strip()
        nid = "ext-" + hashlib.md5(key.encode("utf-8")).hexdigest()[:8]
        archived = archived_by_title.get(citations.normalize(first.get("title") or ""))
        nodes.append({
            "id": nid,
            "title": title,
            "filename": "",
            "year": _ref_year(raw, first.get("year") or ""),
            "authors": "",
            "arxiv_id": ref_arxiv,
            "pages": 0,
            "pagerank": 0.0,
            "in_citations": len(group["citing"]),
            "out_citations": 0,
            "betweenness": 0.0,
            "community": 0,
            "role": "external",
            "external": True,
            "paper_id": archived["id"] if archived else None,
        })
        for pid in sorted(group["citing"]):
            edges.append({
                "source": pid,
                "target": nid,
                "kind": "citation",
                "external": True,
                "evidence": raw[:170],
            })
    return nodes, edges


async def analyze(semantic_fallback: bool = True, include_external: bool = True) -> dict:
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

    external_nodes: list[dict] = []
    external_edges: list[dict] = []
    if include_external:
        external_nodes, external_edges = _external_refs(papers)

    pagerank = nx.pagerank(G) if G.number_of_nodes() else {}
    betweenness = nx.betweenness_centrality(G) if G.number_of_nodes() > 2 else {}

    # 社区发现：把外部节点也纳入，才能看出它在哪个流派里被反复引用
    C = nx.DiGraph()
    C.add_nodes_from(G.nodes)
    C.add_edges_from(G.edges)
    for e in external_edges:
        C.add_edge(e["source"], e["target"])
    communities = _communities(C)

    nodes = []
    for p in papers:
        pid = p["id"]
        role = _role(pid, G, pagerank, betweenness)
        nodes.append({
            "id": pid,
            "title": clean_paper_title(p.get("title") or "", p.get("filename") or "", p["id"]),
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
            "external": False,
        })
    nodes.sort(key=lambda n: n["pagerank"], reverse=True)
    for n in external_nodes:
        n["community"] = communities.get(n["id"], 0)
    nodes.extend(external_nodes)

    links = [{
        "source": e["source"],
        "target": e["target"],
        "kind": "citation",
        "evidence": e.get("evidence", ""),
        "ref_page": e.get("ref_page"),
    } for e in edges if e["source"] in G and e["target"] in G]
    links += semantic_edges
    links += external_edges

    library_nodes = [n for n in nodes if not n.get("external")]
    years = sorted({n["year"] for n in library_nodes if n["year"]})
    timeline = []
    for y in years:
        group = [n for n in library_nodes if n["year"] == y]
        timeline.append({"year": y, "papers": len(group),
                         "titles": [n["title"] for n in group][:6]})

    return {
        "nodes": nodes,
        "links": links,
        "stats": {
            "papers": len(library_nodes),
            "total_papers": len(db.list_papers()),
            "archived_papers": len([p for p in db.list_papers() if not p.get("is_latest", 1)]),
            "external_nodes": len(external_nodes),
            "citation_edges": len([l for l in links if l["kind"] == "citation"]),
            "semantic_edges": len(semantic_edges),
            "matched_refs": match["matched"],
            "total_refs": match["total"],
            "external_refs": max(0, match["total"] - match["matched"]),
            "density": round(nx.density(G), 4) if G.number_of_nodes() > 1 else 0.0,
            "communities": len({n["community"] for n in nodes}),
            "most_cited": library_nodes[0]["title"] if library_nodes else "",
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
def _strip_numeric_citations(text: str, n: int) -> tuple[str, int]:
    """清理 [1] / [1, 2] / [1-3] 形式的越界引用。"""
    removed = 0

    def expand(block: str) -> list[int]:
        nums: list[int] = []
        for part in re.split(r"[,\s]+", block.strip()):
            if not part:
                continue
            m = re.fullmatch(r"(\d+)-(\d+)", part)
            if m:
                a, b = int(m.group(1)), int(m.group(2))
                if a <= b and b - a <= 50:
                    nums.extend(range(a, b + 1))
                continue
            if part.isdigit():
                nums.append(int(part))
        return nums

    def repl(m: re.Match) -> str:
        nonlocal removed
        nums = expand(m.group(1))
        if not nums:
            return m.group(0)
        keep = [x for x in nums if 1 <= x <= n]
        removed += len(nums) - len(keep)
        if not keep:
            return ""
        return "[" + ", ".join(str(x) for x in keep) + "]"

    return re.sub(r"\[([0-9,\-\s]+)\]", repl, text), removed


async def survey_stream() -> AsyncIterator[dict]:
    data = await analyze()
    nodes = [n for n in data["nodes"] if not n.get("external")]
    if not nodes:
        yield {"type": "error", "message": "文献库为空，无法生成综述。"}
        return

    ordered = sorted(nodes, key=lambda n: (n["year"] or "9999"))
    lines = []
    for i, n in enumerate(ordered, start=1):
        p = db.get_paper(n["id"]) or {}
        lines.append(
            f"[{i}] {n['title']}（{n['year'] or '年份未知'}，PageRank {n['pagerank']:.3f}，"
            f"被引 {n['in_citations']} 次，依据 P1 摘要）：{(p.get('abstract') or '')[:220]}"
        )
    graph_txt = "\n".join(lines)
    stats = data["stats"]

    prompt = (
        "你是资深的领域综述作者。下面是本地文献库的引用图谱统计与各论文摘要。\n"
        f"图谱统计：{json.dumps(stats, ensure_ascii=False)}\n"
        f"文献清单（按年份）：\n{graph_txt}\n\n"
        "请输出一段 400-600 字的中文领域演进综述，要求：\n"
        "1) 按时间顺序梳理技术脉络，明确指出哪些是基石论文（依据 PageRank 与被引次数）；\n"
        "2) 说明论文之间的继承与改进关系，提到具体论文时用 [n] 标注（n 与清单编号一致）；\n"
        "3) 结尾给出当前领域的技术趋势判断；\n"
        "4) 只使用上面给出的信息，不要编造未出现的论文或数据。"
    )
    full = ""
    async for tok in llm.stream_chat([{"role": "user", "content": prompt}], temperature=0.3):
        full += tok

    cleaned, removed = _strip_numeric_citations(full, len(ordered))
    # 越界编号清理后再逐段推给前端，保证界面看到的与 done.answer 一致
    for start in range(0, len(cleaned), 160):
        yield {"type": "token", "text": cleaned[start:start + 160]}
    issues = []
    if removed:
        issues.append({"level": "warn", "type": "citation",
                       "message": f"综述中 {removed} 个越界引用编号已被移除"})

    appendix = "\n\n### 依据（本地文献 · 页码）\n" + "\n".join(
        f"[{i}] 《{n['title']}》（{n['year'] or '年份未知'}）P1 摘要 · PageRank {n['pagerank']:.3f}"
        for i, n in enumerate(ordered, start=1)
    )
    yield {"type": "token", "text": appendix}
    if issues:
        yield {"type": "guard", "issues": issues}
    yield {"type": "done", "answer": cleaned + appendix, "stats": stats}


# ------------------------------------------------------------------ Future Work 去重
IDEA_HEAD_RE = re.compile(r"(?i)future|limitation|conclusion|discussion|outlook|展望|局限|未来")


def _candidate_passages(paper: dict) -> list[dict]:
    chunks = db.chunks_of(paper["id"])
    picked, total = [], 0
    for c in chunks:
        if IDEA_HEAD_RE.search(c.get("heading") or "") or \
                re.search(r"(?i)\bfuture work\b|\bfuture research\b|\blimitations?\b", c["text"]):
            picked.append({"text": c["text"][:900], "page": c["page"]})
            total += len(c["text"])
        if total > 2600 or len(picked) >= 3:
            break
    if not picked:
        tail = chunks[-2:] if chunks else []
        picked = [{"text": c["text"][:800], "page": c["page"]} for c in tail]
    return picked


async def _extract_ideas(paper: dict, sem: asyncio.Semaphore) -> list[dict]:
    passages = _candidate_passages(paper)
    if not passages:
        return []
    listing = "\n".join(f"[P{p['page']}] {p['text']}" for p in passages)
    async with sem:
        try:
            raw = await llm.json_chat(
                "你是学术信息抽取器。只输出 JSON 数组，不要输出解释。",
                "从以下论文片段中抽取作者明确提出的未来研究方向（Future Work）。"
                "输出 JSON 数组，元素格式 {\"text\": \"不超过40字的方向\", \"page\": 页码整数}，"
                "page 必须是该方向所在片段的 [P#] 标注；最多 3 条，若没有输出 []。\n"
                f"论文：{paper.get('title')}\n片段：\n{listing}",
            )
            items = _parse_json_list(raw)
        except Exception:  # noqa: BLE001
            return []
    valid_pages = {p["page"] for p in passages}
    default_page = passages[0]["page"]
    out: list[dict] = []
    for item in items[:3]:
        if isinstance(item, dict):
            text = str(item.get("text") or "").strip()[:120]
            try:
                page = int(item.get("page"))
            except (TypeError, ValueError):
                page = default_page
            if page not in valid_pages:
                page = default_page
        else:
            text = str(item).strip()[:120]
            page = default_page
        if not text:
            continue
        out.append({"text": text, "paper_id": paper["id"], "paper_title": paper.get("title"),
                    "year": paper.get("year") or "", "page": page})
    return out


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
        evidence = str(data.get("evidence", ""))[:120]
        reason = str(data.get("reason", ""))[:80]
        # 证据必须是检索片段的原文子串；否则降级为 open/unverified，避免“假已解决”
        if status != "open":
            hit_text = _norm_text(" ".join(h["text"] for h in hits))
            if not evidence or _norm_text(evidence) not in hit_text:
                status = "open"
                reason = "判定证据无法在原文中逐字命中，保守标注为开放问题"
        return {"status": status, "reason": reason,
                "evidence": evidence,
                "sources": [{"title": h["paper_title"], "page": h["page"]} for h in hits]}
    except Exception:  # noqa: BLE001
        return {"status": "open", "reason": "判定失败，保守标注为开放问题", "evidence": "",
                "sources": [{"title": h["paper_title"], "page": h["page"]} for h in hits]}
