"""离线冒烟测试：不依赖大模型 / 网络，验证解析、去重、检索、校验核心链路。

运行：
    python tests/test_pipeline.py
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT))

_TMP = tempfile.mkdtemp(prefix="scholar_test_")
os.environ["DATA_DIR"] = _TMP
os.environ.setdefault("LLM_PROVIDER", "ollama")

import pymupdf as fitz  # noqa: E402

from server import db  # noqa: E402
from server.config import settings  # noqa: E402
from server.parsing import dedup, pdf_parser  # noqa: E402
from server.rag import answer, text_utils as tu  # noqa: E402
from server.rag.index import BM25  # noqa: E402

checks = []


def check(name: str, cond: bool, detail: str = "") -> None:
    checks.append((name, cond))
    print(("  PASS " if cond else "  FAIL ") + name + (f"  ({detail})" if detail else ""))


def make_pdf(path: str, *, arxiv: str = "1706.03762v7", title: str = "Attention Is All You Need") -> bytes:
    doc = fitz.open()
    p = doc.new_page()
    p.insert_text((72, 70), f"arXiv:{arxiv} [cs.CL]", fontsize=8)
    p.insert_text((72, 110), title, fontsize=20)
    p.insert_text((72, 140), "Ashish Vaswani, Noam Shazeer", fontsize=10)
    p.insert_text((72, 165), "Abstract", fontsize=12)
    p.insert_textbox(fitz.Rect(72, 175, 520, 260),
                     "We propose the Transformer, based solely on attention mechanisms. "
                     "We train on 8 NVIDIA P100 GPUs for 12 hours with beta1=0.9.", fontsize=10)
    p.insert_text((72, 290), "1 Introduction", fontsize=13)
    p.insert_textbox(fitz.Rect(72, 300, 520, 380),
                     "Recurrent neural networks have been established as state of the art.", fontsize=10)
    p2 = doc.new_page()
    p2.insert_text((72, 70), "References", fontsize=13)
    p2.insert_textbox(fitz.Rect(72, 80, 520, 260),
                      "[1] Jacob Devlin et al. BERT: Pre-training of Deep Bidirectional Transformers. NAACL, 2019.\n"
                      "[2] Alec Radford et al. Improving Language Understanding by Generative Pre-Training. 2018.",
                      fontsize=9)
    doc.save(path)
    doc.close()
    return Path(path).read_bytes()


async def main() -> None:
    db.init_db()
    tmp = Path(_TMP)

    print("[1] PDF 结构化解析")
    data = make_pdf(str(tmp / "p.pdf"))
    parsed = await pdf_parser.parse_pdf(data, "1706.03762v7.pdf")
    check("提取标题", parsed.title.startswith("Attention Is All You Need"), parsed.title)
    check("提取 arXiv 版本", parsed.arxiv_id == "1706.03762" and parsed.arxiv_version == 7)
    check("抽取参考文献", len(parsed.refs) == 2, str(len(parsed.refs)))
    check("参考文献标题", "BERT" in (parsed.refs[0]["title"] or ""), parsed.refs[0]["title"])
    check("按页分块", len(parsed.chunks) >= 1 and all(c["page"] >= 1 for c in parsed.chunks))
    check("参考文献区剥离", all("BERT:" not in c["text"] for c in parsed.chunks))
    check("识别非扫描件", parsed.is_scanned is False)
    check("页面渲染", len(pdf_parser.render_page(data, 1)) > 1000)

    print("[2] 语义指纹与去重")
    same = dedup.fingerprint(parsed)
    parsed2 = await pdf_parser.parse_pdf(make_pdf(str(tmp / "q.pdf")), "q.pdf")
    near = dedup.fingerprint(parsed2)
    far = tu.simhash64("Deep reinforcement learning for robotic manipulation with sparse rewards. " * 30)
    near_sim = tu.fingerprint_similarity(same, near)
    far_sim = tu.fingerprint_similarity(same, far)
    check("同文指纹高度相似", near_sim > 0.85, f"{near_sim:.2f}")
    check("异文指纹明显更低", far_sim < near_sim, f"{far_sim:.2f} vs {near_sim:.2f}")

    print("[3] BM25 稀疏检索")
    docs = [
        {"id": 1, "paper_id": "a", "page": 1, "seq": 0, "heading": "", "text": "We train on 8 NVIDIA P100 GPUs."},
        {"id": 2, "paper_id": "b", "page": 2, "seq": 0, "heading": "", "text": "BERT uses bidirectional Transformers."},
        {"id": 3, "paper_id": "c", "page": 3, "seq": 0, "heading": "", "text": "Reinforcement learning for robots."},
    ]
    bm = BM25(docs)
    top = bm.search("GPU 训练用了多少块", 1)
    check("BM25 命中硬件段落", bool(top) and bm.docs[top[0][0]]["paper_id"] == "a")

    print("[4] 抗幻觉校验")
    hits = [{"text": "We train on 8 NVIDIA P100 GPUs for 12 hours."}]
    good = answer.verify("训练使用 8 块 NVIDIA P100 GPU [S1]。", hits)
    bad = answer.verify("训练使用 64 块 TPU [S9]。", hits)
    check("合法引用无越界告警", not [i for i in good if i["type"] == "citation"])
    check("越界引用被识别", any(i["type"] == "citation" and i["level"] == "error" for i in bad))
    check("数值不一致被识别", any(i["type"] == "numeric" for i in bad))

    print("[5] 数据层")
    pid = db.insert_paper({"filename": "p.pdf", "stored_name": "x.pdf", "sha256": "abc",
                           "title": parsed.title, "arxiv_id": parsed.arxiv_id})
    db.insert_chunks(pid, parsed.chunks)
    db.insert_refs(pid, parsed.refs)
    check("分块落库", db.chunk_count(pid) == len(parsed.chunks))
    check("引用落库", len(db.refs_of(pid)) == len(parsed.refs))
    db.update_paper(pid, status="ready")
    check("库版本递增机制", db.library_version() is not None)

    failed = [n for n, ok in checks if not ok]
    print(f"\n{len(checks) - len(failed)}/{len(checks)} 通过")
    if failed:
        print("失败项：", "、".join(failed))
        sys.exit(1)


if __name__ == "__main__":
    import asyncio
    asyncio.run(main())
