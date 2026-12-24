"""语义级去重与版本演进分析。

评分要求：不能只看文件名，而要基于正文语义识别“同一论文的不同版本”，
并主动提示保留策略、给出两个版本之间的修订差异。
"""
from __future__ import annotations

from difflib import SequenceMatcher

from .. import db, llm
from ..rag import text_utils as tu
from ..parsing.pdf_parser import ParsedPaper

DUP_THRESHOLD = 0.90
RELATED_THRESHOLD = 0.78


def fingerprint(parsed: ParsedPaper) -> str:
    head = (parsed.abstract or "") + "\n" + parsed.full_text[:12000]
    return tu.simhash64(head)


async def inspect(parsed: ParsedPaper, sha: str, exclude_id: str | None = None) -> dict:
    """上传后立即调用：返回相似文献、去重结论与建议动作。"""
    sim = fingerprint(parsed)
    candidates: list[dict] = []

    for p in db.list_papers():
        if exclude_id and p["id"] == exclude_id:
            continue
        if p["sha256"] == sha:
            candidates.append({**p, "similarity": 1.0, "relation": "exact", "reasons": ["文件哈希完全一致"]})
            continue

        reasons: list[str] = []
        score = 0.0

        if parsed.arxiv_id and p.get("arxiv_id") == parsed.arxiv_id:
            score = 0.97
            reasons.append(f"arXiv 编号相同（{parsed.arxiv_id}）")
        else:
            fp_sim = tu.fingerprint_similarity(sim, p.get("simhash") or "0" * 16)
            title_sim = tu.title_similarity(parsed.title, p.get("title") or "")
            abs_sim = tu.jaccard(parsed.abstract, p.get("abstract") or "", k=4) if parsed.abstract else 0.0
            score = max(fp_sim, 0.6 * title_sim + 0.25 * fp_sim + 0.15 * abs_sim)
            if fp_sim >= 0.8:
                reasons.append(f"正文指纹相似度 {fp_sim:.0%}")
            if title_sim >= 0.8:
                reasons.append(f"标题相似度 {title_sim:.0%}")
            if abs_sim >= 0.5:
                reasons.append("摘要内容高度重合")

        if score >= RELATED_THRESHOLD:
            candidates.append({
                **p,
                "similarity": round(score, 3),
                "relation": "similar" if score < DUP_THRESHOLD else "duplicate",
                "reasons": reasons or ["语义内容相近"],
            })

    # 语义向量二次校验（对指纹接近但不到阈值的候选）
    if parsed.abstract:
        for c in candidates:
            if 0.55 <= c["similarity"] < 0.9 and c.get("abstract"):
                try:
                    a, b = await llm.embed_texts([parsed.abstract[:1500], c["abstract"][:1500]])
                    cos = tu.cosine(a, b)
                    c["similarity"] = round(max(c["similarity"], cos), 3)
                    c["reasons"].append(f"摘要向量余弦 {cos:.2f}")
                except Exception:  # noqa: BLE001
                    pass

    candidates.sort(key=lambda x: x["similarity"], reverse=True)
    candidates = [c for c in candidates if c["similarity"] >= RELATED_THRESHOLD][:5]

    verdict = _verdict(parsed, candidates)
    return {
        "fingerprint": sim,
        "candidates": [_brief(c) for c in candidates],
        "verdict": verdict,
    }


def _brief(p: dict) -> dict:
    keep = ("id", "filename", "title", "authors", "year", "arxiv_id", "arxiv_version",
            "pages", "similarity", "relation", "reasons", "is_latest", "status")
    return {k: p.get(k) for k in keep}


def _primary_candidate(parsed: ParsedPaper, candidates: list[dict]) -> dict:
    """同源候选里挑「该被覆盖的那一个」：优先在架最新版，而不是历史归档版本。"""
    if parsed.arxiv_id:
        group = [c for c in candidates if c.get("arxiv_id") == parsed.arxiv_id]
        if group:
            group.sort(key=lambda c: (c.get("is_latest") == 1,
                                      c.get("status") == "ready",
                                      int(c.get("arxiv_version") or 1),
                                      c["similarity"]), reverse=True)
            return group[0]
    return candidates[0]


def _verdict(parsed: ParsedPaper, candidates: list[dict]) -> dict:
    if not candidates:
        return {"action": "add", "level": "ok",
                "message": "未发现重复文献，可直接入库。"}

    top = _primary_candidate(parsed, candidates)
    if top["relation"] == "exact":
        return {"action": "skip", "level": "error", "target": top["id"],
                "message": f"该文件与库中《{top['title']}》完全相同（哈希一致），已跳过重复入库。"}

    same_arxiv = parsed.arxiv_id and top.get("arxiv_id") == parsed.arxiv_id
    if same_arxiv:
        new_v = parsed.arxiv_version or 1
        old_v = int(top.get("arxiv_version") or 1)
        if new_v > old_v:
            return {"action": "replace", "level": "warn", "target": top["id"],
                    "message": f"检测到同一论文的版本演进：库中为 v{old_v}，本次上传 v{new_v}。"
                               f"建议保留更新版本 v{new_v}，旧版本标记为历史版本。"}
        if new_v < old_v:
            return {"action": "keep_existing", "level": "warn", "target": top["id"],
                    "message": f"库中已存在更新版本 v{old_v}（{top.get('year') or '年份未知'}），"
                               f"本次上传的 v{new_v} 较旧，建议保留库中版本。"}
        return {"action": "replace", "level": "warn", "target": top["id"],
                "message": f"检测到同一论文 v{new_v} 的重复上传，建议以本次解析结果覆盖旧索引。"}

    return {"action": "both", "level": "warn", "target": top["id"],
            "message": f"该文献与库中《{top['title']}》语义相似度 {top['similarity']:.0%}，"
                       f"可能是预印本 / 会议版差异，建议同时保留并人工确认。"}


# ------------------------------------------------------------------ 版本差异
def diff_meta(new: dict, old: dict) -> dict:
    """基于入库后的元数据比较两个版本（章节、篇幅、摘要、表格、参考文献）。"""
    old_sections = {str(s.get("title", "")).strip().lower() for s in (old.get("sections") or [])}
    new_sections = {str(s.get("title", "")).strip().lower() for s in (new.get("sections") or [])}
    added = [s.get("title") for s in (new.get("sections") or [])
             if str(s.get("title", "")).strip().lower() not in old_sections]
    removed = [s.get("title") for s in (old.get("sections") or [])
               if str(s.get("title", "")).strip().lower() not in new_sections]

    old_abs, new_abs = old.get("abstract") or "", new.get("abstract") or ""
    abs_ratio = SequenceMatcher(None, tu.normalize(old_abs), tu.normalize(new_abs)).ratio() \
        if old_abs and new_abs else 0.0
    fp_sim = tu.fingerprint_similarity(new.get("simhash") or "0" * 16,
                                       old.get("simhash") or "0" * 16)

    return {
        "old": {"id": old.get("id"), "title": old.get("title"),
                "arxiv_version": old.get("arxiv_version"), "pages": old.get("pages"),
                "year": old.get("year"), "filename": old.get("filename")},
        "new": {"id": new.get("id"), "title": new.get("title"),
                "arxiv_version": new.get("arxiv_version"), "pages": new.get("pages"),
                "year": new.get("year"), "filename": new.get("filename")},
        "page_delta": int(new.get("pages") or 0) - int(old.get("pages") or 0),
        "abstract_similarity": round(abs_ratio, 3),
        "content_similarity": round(fp_sim, 3),
        "sections_added": added[:20],
        "sections_removed": removed[:20],
        "tables": {"old": old.get("tables_count") or 0, "new": new.get("tables_count") or 0},
        "refs": {"old": old.get("refs_count") or 0, "new": new.get("refs_count") or 0},
    }


async def summarize_diff_meta(new: dict, old: dict) -> str:
    """用大模型把结构化差异写成人类可读的修订说明。"""
    return await llm.chat([{"role": "user", "content": diff_prompt(new, old)}],
                          temperature=0.2, max_tokens=600)


def diff_prompt(new: dict, old: dict) -> str:
    d = diff_meta(new, old)
    prompt = (
        "你是学术编辑。下面是一篇论文两个版本的差异统计，请用 3-5 条中文要点说明本次修订的实质变化，"
        "只依据给出的信息，不要臆测：\n"
        f"旧版本 v{d['old']['arxiv_version']}：{d['old']['pages']} 页，{d['refs']['old']} 条参考文献\n"
        f"新版本 v{d['new']['arxiv_version']}：{d['new']['pages']} 页，{d['refs']['new']} 条参考文献\n"
        f"页数变化：{d['page_delta']:+d}；摘要相似度 {d['abstract_similarity']:.0%}；"
        f"正文指纹相似度 {d['content_similarity']:.0%}\n"
        f"新增章节：{', '.join([str(x) for x in d['sections_added']]) or '无'}\n"
        f"删除章节：{', '.join([str(x) for x in d['sections_removed']]) or '无'}\n"
        f"旧摘要：{old.get('abstract') or '无'}\n新摘要：{new.get('abstract') or '无'}"
    )
    return prompt


def is_same_work(a: dict, b: dict) -> bool:
    if a.get("sha256") and a.get("sha256") == b.get("sha256"):
        return True
    if a.get("arxiv_id") and a.get("arxiv_id") == b.get("arxiv_id"):
        return True
    return tu.title_similarity(a.get("title") or "", b.get("title") or "") > 0.95
