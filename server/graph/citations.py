"""引用关系抽取：把参考文献条目映射到库内论文，构建真实的引用网络。

匹配优先级：arXiv 编号 > 标题包含 > 标题模糊相似。
"""
from __future__ import annotations

import re
import unicodedata
from difflib import SequenceMatcher

from .. import db

STOP = re.compile(r"[^a-z0-9\u4e00-\u9fff ]+")


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKD", (text or "").lower())
    text = re.sub(r"\$[^$]*\$", " ", text)          # 去掉公式
    text = re.sub(r"\\[a-z]+", " ", text)           # 去掉 LaTeX 命令
    text = STOP.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip()


def match_references() -> dict:
    """返回 {edges: [...], matched: n, total: n}，并回写 refs.matched_paper_id。"""
    papers = [p for p in db.list_papers() if p.get("is_latest", 1) and p["status"] != "error"]
    by_arxiv = {p["arxiv_id"]: p for p in papers if p.get("arxiv_id")}
    titles = [(p, normalize(p.get("title") or p["filename"])) for p in papers]

    edges: list[dict] = []
    refs = db.all_refs()
    matched = 0
    for r in refs:
        citing = next((p for p in papers if p["id"] == r["paper_id"]), None)
        if not citing:
            continue
        target = None

        if r.get("arxiv_id") and r["arxiv_id"] in by_arxiv:
            cand = by_arxiv[r["arxiv_id"]]
            if cand["id"] != citing["id"]:
                target = cand
        if not target:
            ref_norm = normalize(f"{r.get('title') or ''} {r.get('raw') or ''}")
            best, best_score = None, 0.0
            for p, tnorm in titles:
                if p["id"] == citing["id"] or len(tnorm) < 12:
                    continue
                if tnorm in ref_norm:
                    best, best_score = p, 1.0
                    break
                score = SequenceMatcher(None, ref_norm[:400], tnorm[:400]).ratio()
                if score > best_score:
                    best, best_score = p, score
            if best_score >= 0.72:
                target = best

        if target:
            matched += 1
            db.update_ref_match(r["id"], target["id"])
            edges.append({
                "source": citing["id"],
                "target": target["id"],
                "ref_index": r["idx"] + 1,
                "ref_page": r.get("page"),
                "evidence": (r.get("raw") or "")[:180],
            })
        else:
            db.update_ref_match(r["id"], None)

    unique = {(e["source"], e["target"]): e for e in edges}
    return {"edges": list(unique.values()), "matched": matched, "total": len(refs)}
