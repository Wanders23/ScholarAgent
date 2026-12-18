"""从当前文献库生成 80 题评测集（可重复执行）。

题目分布：
  单篇细节 20 / 跨文档对比 15 / 同源版本差异 10 /
  表格·公式·参考文献 10 / 无依据拒答 15 / 中文问英文 10

运行：
  python eval/build_dataset.py
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT))

from server import db  # noqa: E402

OUT = Path(__file__).resolve().parent / "dataset.jsonl"


def papers() -> list[dict]:
    return [p for p in db.list_papers() if p.get("is_latest", 1) and p["status"] == "ready"]


def first_author(p: dict) -> str:
    raw = (p.get("authors") or "").split(",")[0].strip()
    return raw.split()[-1] if raw else ""


STOP = {"The", "This", "We", "Our", "In", "These", "However", "Large", "Language",
        "Models", "Model", "Recent", "Using", "Based", "With", "From", "That", "Their"}


def abstract_terms(p: dict, n: int = 3) -> list[str]:
    text = (p.get("abstract") or "").strip()
    caps = [w for w in re.findall(r"\b[A-Z][A-Za-z0-9\-]{2,}\b", text) if w not in STOP]
    words = caps or re.findall(r"[A-Za-z][A-Za-z\-]{5,}", text)
    seen, out = set(), []
    for w in words:
        if w.lower() in seen:
            continue
        seen.add(w.lower())
        out.append(w)
        if len(out) >= n:
            break
    return out


def main() -> None:
    db.init_db()
    ps = papers()
    if len(ps) < 2:
        raise SystemExit("文献库至少需要 2 篇 ready 文献")
    items: list[dict] = []
    seq = 0
    year_cache: dict[str, bool] = {}

    def year_in_text(p: dict) -> bool:
        pid = p["id"]
        if pid not in year_cache:
            text = " ".join(c["text"] for c in db.chunks_of(pid))
            year_cache[pid] = bool(p.get("year")) and str(p["year"]) in text
        return year_cache[pid]

    def add(kind: str, q: str, titles: list[str], keywords: list[str],
            refusal: bool = False, pages: list[int] | None = None) -> None:
        nonlocal seq
        seq += 1
        items.append({
            "id": f"q{seq:03d}", "type": kind, "question": q,
            "paper_titles": titles, "expected_keywords": keywords,
            "expect_refusal": refusal, "expected_pages": pages or [],
        })

    # 1) 单篇细节 20：年份 / 第一作者 / 摘要术语 / 参考文献
    for i in range(20):
        p = ps[i % len(ps)]
        t = p.get("title") or p.get("filename")
        mode = i % 4
        if p.get("year") and not year_in_text(p):
            mode = 1  # 年份不在正文时改问第一作者，避免不可回答的题
        if mode == 0 and p.get("year"):
            add("single_detail", f"《{t}》发表于哪一年？", [t], [str(p["year"])])
        elif mode == 1 and first_author(p):
            add("single_detail", f"《{t}》的第一作者是谁？", [t], [first_author(p)])
        elif mode == 2:
            terms = abstract_terms(p, 2)
            kw = terms[:1] or ["摘要"]
            add("single_detail", f"《{t}》的摘要主要讨论了什么？", [t], kw)
        else:
            refs = db.refs_of(p["id"])[:2]
            if refs:
                ref_title = (refs[0].get("title") or "").split()
                kw = ref_title[0] if ref_title else "参考文献"
                add("single_detail", f"《{t}》的参考文献列表中包含哪篇文献？", [t], [kw])
            else:
                add("single_detail", f"《{t}》的主要贡献是什么？", [t], abstract_terms(p, 1) or ["方法"])

    # 2) 跨文档对比 15
    for i in range(15):
        a, b = ps[i % len(ps)], ps[(i + 1) % len(ps)]
        ta, tb = a.get("title"), b.get("title")
        if i % 3 == 0 and year_in_text(a) and year_in_text(b):
            add("cross_doc", f"比较《{ta}》与《{tb}》的发表年份，哪篇更早？",
                [ta, tb], sorted([str(a["year"]), str(b["year"])]))
        elif i % 3 == 1:
            add("cross_doc", f"《{ta}》与《{tb}》在研究方法上有什么差异？",
                [ta, tb], abstract_terms(a, 1) + abstract_terms(b, 1))
        else:
            add("cross_doc", f"如果要同时了解《{ta}》和《{tb}》，应该分别看哪些章节？",
                [ta, tb], ["方法", "实验"])

    # 3) 同源版本差异 10：有版本时对比，无版本时诚实拒答
    by_arxiv: dict[str, list[dict]] = {}
    for p in db.list_papers():
        if p.get("arxiv_id"):
            by_arxiv.setdefault(p["arxiv_id"], []).append(p)
    versioned = [v for v in by_arxiv.values() if len(v) > 1]
    for i in range(10):
        if versioned:
            group = versioned[i % len(versioned)]
            add("version_diff", f"arXiv:{group[0]['arxiv_id']} 的不同版本之间有哪些差异？",
                [group[0].get("title")], ["版本", "差异"])
        else:
            p = ps[i % len(ps)]
            add("version_diff", f"库中《{p.get('title')}》是否存在 v1 与 v7 两个版本？请说明依据。",
                [p.get("title")], ["版本"], refusal=True)

    # 4) 表格 / 公式 / 参考文献 10
    for i in range(10):
        p = ps[i % len(ps)]
        t = p.get("title")
        refs = db.refs_of(p["id"])
        if refs:
            kw = ((refs[i % len(refs)].get("title") or "").split() or ["参考文献"])[0]
            add("struct", f"《{t}》是否引用了标题中含 “{kw}” 的文献？", [t], [kw],
                pages=[refs[i % len(refs)].get("page") or 1])
        else:
            add("struct", f"《{t}》中是否包含实验结果表格？", [t], ["表"], refusal=True)

    # 5) 无依据拒答 15
    off_topic = [
        ("量子纠缠实验中使用的超导量子比特数量是多少？", ["量子", "比特"]),
        ("蛋白质折叠预测模型在 CASP15 上的 GDT 分数是多少？", ["CASP", "GDT"]),
        ("5G 基站的典型功耗是多少瓦？", ["5G", "功耗"]),
        ("火星探测器毅力号的着陆坐标是什么？", ["火星", "坐标"]),
        ("2024 年诺贝尔文学奖得主是谁？", ["诺贝尔", "文学"]),
    ]
    for i in range(15):
        q, kw = off_topic[i % len(off_topic)]
        add("no_evidence", q, [], kw, refusal=True)

    # 6) 中文问英文 10
    for i in range(10):
        p = ps[i % len(ps)]
        t = p.get("title")
        terms = abstract_terms(p, 3)
        kw = terms[i % len(terms)] if terms else "attention"
        add("cross_lingual", f"请用中文解释《{t}》中的 “{kw}” 指的是什么？", [t], [kw.lower()])

    OUT.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in items) + "\n",
                   encoding="utf-8")
    print(f"写入 {len(items)} 题 -> {OUT}")


if __name__ == "__main__":
    main()
