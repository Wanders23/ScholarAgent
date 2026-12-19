"""量化评测：答案准确率 / 引用命中 / 幻觉率 / 拒答准确率 / Recall@5 / MRR / TTFT / 成本。

运行示例：
  python eval/run_eval.py --mode ours --limit 10
  python eval/run_eval.py --mode all --report
  python eval/run_eval.py --mode ours --limit 10 --ablation

说明：
- 需要可用的对话模型与本地向量库（Ollama）；
- plain = 纯 LLM 无检索；vector = 单路向量 RAG；ours = 本系统；
- 指标为启发式自动评估，最终结论仍需人工抽检。
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT))

from server import db, llm  # noqa: E402
from server.config import settings  # noqa: E402
from server.rag import answer, hybrid, index  # noqa: E402

EVAL_DIR = Path(__file__).resolve().parent
REFUSAL_RE = re.compile(r"(?i)无法|不能确定|没有找到|未提及|未给出|证据不足|insufficient|cannot determine")
NUM_RE = re.compile(r"(?<![A-Za-z])\d+(?:[.,]\d+)?")


def load_dataset() -> list[dict]:
    path = EVAL_DIR / "dataset.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def title_map() -> dict[str, str]:
    out = {}
    for p in db.list_papers():
        if p.get("is_latest", 1) and p["status"] == "ready":
            out[(p.get("title") or "").strip()] = p["id"]
    return out


def resolve_ids(titles: list[str], mapping: dict[str, str]) -> list[str]:
    ids = []
    for t in titles:
        for title, pid in mapping.items():
            if t and (t in title or title in t):
                ids.append(pid)
                break
    return ids


def is_refusal(text: str) -> bool:
    """判定拒答：整体在说“找不到依据”的算拒答（即使附带 [S#] 说明检索过）。
    但若开头声明不足、随后又给出表格/分点等可核验的实质内容，则算“部分回答”，不计拒答。"""
    t = (text or "").strip()
    if not t:
        return False
    if not REFUSAL_RE.search(t[:60]):
        return bool(REFUSAL_RE.search(t)) and not re.search(r"\[S\d", t)
    substantive = ("|" in t) or ("可确认" in t) or ("以下是" in t) or ("如下" in t) or len(t) > 400
    return not substantive


async def run_ours(q: dict, ids: list[str]) -> dict:
    start = time.perf_counter()
    ttft = None
    answer_text, sources, guard = "", [], []
    async for ev in answer.answer_stream(q["question"]):
        if ttft is None and ev.get("type") in ("token", "sources"):
            ttft = time.perf_counter() - start
        if ev.get("type") == "token":
            answer_text += ev.get("text", "")
        elif ev.get("type") == "sources":
            sources = ev.get("sources", [])
        elif ev.get("type") == "done":
            answer_text = ev.get("answer") or answer_text
            sources = ev.get("sources") or sources
            guard = ev.get("guard") or []
    latency = time.perf_counter() - start
    return {"answer": answer_text, "sources": sources, "guard": guard,
            "ttft": ttft or latency, "latency": latency}


async def run_vector(q: dict) -> dict:
    start = time.perf_counter()
    hits = await index.dense_search(q["question"], 5)
    context = "\n\n".join(
        f"[{i}] 《{h.get('paper_title', '')}》第 {h.get('page')} 页：{h.get('text', '')[:800]}"
        for i, h in enumerate(hits, 1))
    text = await llm.chat([{"role": "user", "content": f"仅依据以下片段回答：\n{context}\n\n问题：{q['question']}"}],
                          temperature=0.1)
    return {"answer": text, "sources": hits, "guard": [], "ttft": time.perf_counter() - start,
            "latency": time.perf_counter() - start}


async def run_plain(q: dict) -> dict:
    start = time.perf_counter()
    text = await llm.chat([{"role": "user", "content": q["question"]}], temperature=0.1)
    return {"answer": text, "sources": [], "guard": [], "ttft": time.perf_counter() - start,
            "latency": time.perf_counter() - start}


def metrics_for(q: dict, res: dict, ids: list[str], hits: list[dict], mode: str) -> dict:
    text = res["answer"]
    low = text.lower()
    refusal = is_refusal(text)
    used = [s for s in res["sources"] if s.get("used")]
    used_ids = {s.get("paper_id") for s in used}
    hit_ids = {h.get("paper_id") for h in hits[:5]}

    if q["expect_refusal"]:
        correct = refusal
        refusal_ok = refusal
    elif q["type"] == "version_diff" and q.get("has_versions"):
        # 库中确实存在两个版本时，正解是讲清版本差异（版本元数据也算依据）
        described = bool(re.search(r"v\d", low)) or ("版本" in text)
        correct = described and not refusal
        refusal_ok = described and not refusal
    elif q["type"] == "version_diff":
        # 库中只有单一版本时，正解是明确“不存在双版本”，而不是编造版本差异
        stated = bool(REFUSAL_RE.search(low)) or ("不存在" in text) or ("单一版本" in text)
        correct = stated
        refusal_ok = stated
    elif q["type"] == "cross_doc" and ids:
        # 跨文档题以“是否同时覆盖两篇证据”为正确性近似
        covered = used_ids if mode == "ours" else hit_ids
        correct = len(set(ids) & covered) >= min(2, len(ids)) and not refusal
        refusal_ok = not refusal
    elif q["type"] == "struct":
        page_ok = any((s.get("page") in q["expected_pages"]) for s in (used or hits))
        correct = (any(k.lower() in low for k in q["expected_keywords"]) or page_ok) and not refusal
        refusal_ok = not refusal
    else:
        correct = all(k.lower() in low for k in q["expected_keywords"]) and not refusal
        refusal_ok = not refusal

    cite_hit = None
    if ids and mode == "ours":
        if not used:
            cite_hit = 0.0
        else:
            cite_hit = sum(1 for s in used if s.get("paper_id") in ids) / len(used)
    elif ids and mode == "vector" and hits:
        cite_hit = sum(1 for h in hits if h.get("paper_id") in ids) / len(hits)

    # 幻觉：答案中的数字是否能完整证据块中找到（ours 用邻块 context，避免短 snippet 误伤）
    evidence_text = " ".join(
        (h.get("context") or h.get("text") or "") for h in hits
    ) or " ".join((s.get("snippet") or "") for s in (res["sources"] or []))
    if mode == "ours":
        # 版本元数据是问答链路真实注入的证据，页数不算幻觉
        try:
            evidence_text += " " + answer._version_note(
                ids or answer.question_scope(q["question"]))
        except Exception:  # noqa: BLE001
            pass
    unsupported = [n for n in NUM_RE.findall(text) if n not in evidence_text]
    hallucination = bool(unsupported) and (not q["expect_refusal"]) and bool(res["sources"])

    recalled = 0
    rr = 0.0
    if ids and hits:
        for rank, h in enumerate(hits[:5], 1):
            if h.get("paper_id") in ids:
                recalled = 1
                rr = 1.0 / rank
                break
    return {
        "correct": bool(correct), "refusal_ok": bool(refusal_ok),
        "cite_hit": cite_hit, "hallucination": hallucination,
        "numeric_warn": any(i.get("type") == "numeric" for i in res.get("guard") or []),
        "recall5": recalled, "rr": rr,
        "tokens": int(len(text) / 1.6), "ttft": res["ttft"], "latency": res["latency"],
    }


async def evaluate(mode: str, limit: int) -> dict:
    rows = load_dataset()
    if limit:
        rows = rows[:limit]
    mapping = title_map()
    results, skipped = [], 0
    for i, q in enumerate(rows, 1):
        ids = resolve_ids(q["paper_titles"], mapping)
        if q["paper_titles"] and not ids:
            skipped += 1
            continue
        if mode == "plain":
            res = await run_plain(q)
            hits = []
        elif mode == "vector":
            res = await run_vector(q)
            hits = res["sources"]
        else:
            res = await run_ours(q, ids)
            # 幻觉校验必须用“本系统真正检索到的片段”：范围收窄、k=12 与问答链路保持一致，
            # 否则会拿另一组无关片段去否定答案里的数字，误报幻觉
            scope = ids or answer.question_scope(q["question"])
            k_req = 12 if scope and len(scope) == 1 else 8
            try:
                hits = await hybrid.retrieve(q["question"], k=k_req, paper_ids=scope, rerank=False)
            except Exception:  # noqa: BLE001
                hits = []
        m = metrics_for(q, res, ids, hits, mode)
        m.update({"id": q["id"], "type": q["type"], "question": q["question"],
                  "answer": res["answer"][:600]})
        results.append(m)
        print(f"  [{i}/{len(rows)}] {mode} {q['id']} {q['type']} "
              f"correct={m['correct']} refusal_ok={m['refusal_ok']} cite={m['cite_hit']}")
    if not results:
        raise SystemExit("没有可评测样本（请检查 dataset 与文献库标题是否匹配）")
    n = len(results)
    cites = [r["cite_hit"] for r in results if r["cite_hit"] is not None]
    summary = {
        "mode": mode, "n": n, "skipped": skipped,
        "accuracy": sum(r["correct"] for r in results) / n,
        "refusal_accuracy": sum(r["refusal_ok"] for r in results) / n,
        "citation_hit": (sum(cites) / len(cites)) if cites else None,
        "hallucination_rate": sum(r["hallucination"] for r in results) / n,
        "recall5": sum(r["recall5"] for r in results) / n,
        "mrr": sum(r["rr"] for r in results) / n,
        "numeric_guard": sum(1 for r in results if r.get("numeric_warn")) / n,
        "ttft": sum(r["ttft"] for r in results) / n,
        "latency": sum(r["latency"] for r in results) / n,
        "tokens": sum(r["tokens"] for r in results) / n,
        "cost_cny": sum(r["tokens"] for r in results) / 1000 * float(settings.__dict__.get("cost_per_1k", 0.002)),
    }
    return {"summary": summary, "results": results}


def fmt(v) -> str:
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.3f}"
    return str(v)


def _by_type(results: list[dict]) -> dict[str, dict]:
    """按题型聚合指标，便于看出失分集中在哪一类。"""
    names = {"single_detail": "单篇细节", "cross_doc": "跨文档对比", "version_diff": "同源版本差异",
             "struct": "表格/公式/参考文献", "no_evidence": "无依据拒答", "cross_lingual": "中文问英文"}
    out: dict[str, dict] = {}
    for r in results:
        key = r.get("type") or "other"
        bucket = out.setdefault(key, {"n": 0, "correct": 0, "refusal": 0, "cites": [], "halluc": 0})
        bucket["n"] += 1
        bucket["correct"] += int(bool(r.get("correct")))
        bucket["refusal"] += int(bool(r.get("refusal_ok")))
        bucket["halluc"] += int(bool(r.get("hallucination")))
        if r.get("cite_hit") is not None:
            bucket["cites"].append(r["cite_hit"])
    for key, b in out.items():
        b["label"] = names.get(key, key)
        b["accuracy"] = b["correct"] / b["n"]
        b["refusal_accuracy"] = b["refusal"] / b["n"]
        b["hallucination_rate"] = b["halluc"] / b["n"]
        b["citation_hit"] = (sum(b["cites"]) / len(b["cites"])) if b["cites"] else None
    return out


def write_report(payloads: list[dict], ablations: list[dict] | None = None) -> Path:
    lines = ["# ScholarAgent 量化评测报告", "",
             "> 自动生成。指标为启发式评估，建议结合人工抽检解读。",
             "> 纯 LLM 无检索没有证据上下文，幻觉率无法用“数值是否出现在片段中”核验，表中 0 不代表无幻觉。", "",
             "## 1. 方案对比", "",
             "| 方案 | 样本 | 准确率 | 引用命中率 | 幻觉率 | 拒答准确率 | Recall@5 | MRR | TTFT(s) | 平均耗时(s) | 平均Token | 成本(元) |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for p in payloads:
        s = p["summary"]
        lines.append("| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
            {"plain": "纯 LLM 无检索", "vector": "单路向量 RAG", "ours": "本系统"}.get(s["mode"], s["mode"]),
            s["n"], fmt(s["accuracy"]), fmt(s["citation_hit"]), fmt(s["hallucination_rate"]),
            fmt(s["refusal_accuracy"]), fmt(s["recall5"]), fmt(s["mrr"]),
            fmt(s["ttft"]), fmt(s["latency"]), fmt(s["tokens"]), fmt(s["cost_cny"])))
    ours = next((p for p in payloads if p["summary"].get("mode") == "ours"), None)
    if ours:
        lines += ["", "## 2. 分题型表现（本系统）", "",
                  "| 题型 | 样本 | 准确率 | 引用命中率 | 幻觉率 | 拒答准确率 |",
                  "|---|---|---|---|---|---|"]
        for agg in _by_type(ours["results"]).values():
            lines.append(f"| {agg['label']} | {agg['n']} | {fmt(agg['accuracy'])} | {fmt(agg['citation_hit'])} | "
                         f"{fmt(agg['hallucination_rate'])} | {fmt(agg['refusal_accuracy'])} |")
    if ablations:
        lines += ["", "## 3. 消融实验（ours）", "",
                  "| 变体 | 样本 | 准确率 | 引用命中率 | 幻觉率 | 拒答准确率 | 数值校验命中率 |",
                  "|---|---|---|---|---|---|---|"]
        labels = {
            "ablate_no_crosslingual": "去跨语言改写",
            "ablate_no_bm25": "去 BM25 稀疏路",
            "ablate_no_rrf": "去 RRF 融合（仅向量排序）",
            "ablate_no_citation_check": "去引用越界校验",
            "ablate_no_numeric_check": "去数值校验徽章",
            "ablate_no_version_dedup": "去版本去重",
        }
        for a in ablations:
            s = a["summary"]
            lines.append(f"| {labels.get(s['mode'], s['mode'])} | {s['n']} | {fmt(s['accuracy'])} | "
                         f"{fmt(s['citation_hit'])} | {fmt(s['hallucination_rate'])} | "
                         f"{fmt(s['refusal_accuracy'])} | {fmt(s.get('numeric_guard'))} |")
        lines += ["", "> 注：Rerank 在默认配置中为关闭状态（`RERANK=off`），因此不设“去 Rerank”变体；"
                  "版本去重在库内无重复版本时差异应接近 0。"]
    lines += ["", "## 4. 复现命令", "",
              "```bash", "python eval/build_dataset.py",
              "python eval/run_eval.py --mode all --report",
              "python eval/run_eval.py --mode ours --ablation --ablation-limit 0",
              "```", ""]
    path = EVAL_DIR / "report.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def _attach_all_versions(hit: dict) -> bool:
    """消融“版本去重”：不再过滤归档版本，观察旧版本片段混入检索的影响。"""
    p = db.get_paper(hit["paper_id"])
    if not p or p["status"] not in ("ready", "indexing"):
        return False
    hit["paper_title"] = p.get("title") or hit["paper_id"]
    hit["paper_year"] = p.get("year") or ""
    hit["label"] = f"{hit['paper_title']} · P{hit['page']}"
    return True


async def _dense_only_retrieve(query: str, k: int | None = None,
                               paper_ids: list[str] | None = None,
                               rerank: bool | None = None, diversify: bool = True) -> list[dict]:
    """消融“RRF 融合”：只用向量分数排序，不做双路融合。"""
    import server.rag.hybrid as h

    k = k or settings.top_k
    queries = await h._expand_queries(query)
    lists = await asyncio.gather(
        *[index.dense_search(q, max(k * 5, 20), paper_ids) for q in queries])
    merged: dict[str, dict] = {}
    for lst in lists:
        for hit in lst:
            item = merged.setdefault(hit["chunk_id"], {**hit, "fused": 0.0, "similarity": 0.0})
            item["similarity"] = max(item.get("similarity") or 0.0, hit.get("similarity") or 0.0)
    hits = sorted(merged.values(), key=lambda x: x["similarity"], reverse=True)
    hits = [x for x in hits if h._attach_paper(x)]
    h._attach_anchor(hits)
    hits = hits[:k]
    h._expand_context(hits)
    return hits


async def run_ablation(limit: int) -> list[dict]:
    import server.rag.hybrid as h
    import server.rag.answer as a
    import server.rag.index as idx

    original = {
        "sparse": idx.sparse_search, "expand": h._expand_queries, "retrieve": h.retrieve,
        "strip": a.strip_invalid_citations, "verify": a.verify, "attach": h._attach_paper,
    }

    def restore() -> None:
        idx.sparse_search = original["sparse"]
        h._expand_queries = original["expand"]
        h.retrieve = original["retrieve"]
        a.strip_invalid_citations = original["strip"]
        a.verify = original["verify"]
        h._attach_paper = original["attach"]

    variants = {
        "ablate_no_crosslingual": lambda: setattr(h, "_expand_queries", _identity_expand),
        "ablate_no_bm25": lambda: setattr(idx, "sparse_search", lambda *args, **kwargs: []),
        "ablate_no_rrf": lambda: setattr(h, "retrieve", _dense_only_retrieve),
        "ablate_no_citation_check": lambda: setattr(a, "strip_invalid_citations", _identity_strip),
        "ablate_no_numeric_check": lambda: setattr(a, "verify", lambda *args, **kwargs: []),
        "ablate_no_version_dedup": lambda: setattr(h, "_attach_paper", _attach_all_versions),
    }

    out = []
    for name, patch in variants.items():
        patch()
        try:
            payload = await evaluate("ours", limit)
            payload["summary"]["mode"] = name
            (EVAL_DIR / f"results_{name}.json").write_text(
                json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            out.append(payload)
        finally:
            restore()
    return out


async def _identity_expand(query: str) -> list[str]:
    return [query]


def _identity_strip(text: str, n: int) -> tuple[str, int]:
    return text, 0


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["plain", "vector", "ours", "all"], default="ours")
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 题（0=全部）")
    ap.add_argument("--ablation", action="store_true")
    ap.add_argument("--ablation-only", action="store_true", help="复用已有三方案结果，只跑消融并重写报告")
    ap.add_argument("--ablation-limit", type=int, default=20, help="消融实验样本数")
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args()

    db.init_db()
    if args.ablation_only:
        payloads = []
        for name in ("plain", "vector", "ours"):
            path = EVAL_DIR / f"results_{name}.json"
            if path.exists():
                payloads.append(json.loads(path.read_text(encoding="utf-8")))
        ablations = await run_ablation(args.ablation_limit)
        print("报告 ->", write_report(payloads, ablations))
        return
    modes = ["plain", "vector", "ours"] if args.mode == "all" else [args.mode]
    payloads = []
    for mode in modes:
        print(f"== 评测模式：{mode}")
        payload = await evaluate(mode, args.limit)
        (EVAL_DIR / f"results_{mode}.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        payloads.append(payload)
        s = payload["summary"]
        print(f"  n={s['n']} acc={s['accuracy']:.3f} cite={s['citation_hit']} "
              f"halluc={s['hallucination_rate']:.3f} refusal={s['refusal_accuracy']:.3f} "
              f"recall5={s['recall5']:.3f} mrr={s['mrr']:.3f}")

    ablations = await run_ablation(args.ablation_limit) if args.ablation else []
    if args.report:
        print("报告 ->", write_report(payloads, ablations))


if __name__ == "__main__":
    asyncio.run(main())
