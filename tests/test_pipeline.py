"""离线冒烟测试：不依赖大模型 / 网络，验证解析、去重、检索、校验核心链路。

运行：
    python tests/test_pipeline.py
"""
from __future__ import annotations

import asyncio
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

from server import db, translate  # noqa: E402
from server.analysis import experiment  # noqa: E402
from server.config import settings  # noqa: E402
from server.graph import analysis as graph_analysis  # noqa: E402
from server.parsing import dedup, pdf_parser  # noqa: E402
from server.rag import answer, hybrid, index, text_utils as tu  # noqa: E402
from server.rag.index import BM25  # noqa: E402
from server.writing import copilot  # noqa: E402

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

    print("[6] 上下文截断与引用一致性")
    many = [{"paper_title": "P", "page": i, "heading": "", "text": "x" * 400,
             "context": "x" * 500} for i in range(1, 9)]
    ctx, used = hybrid.context_block(many, max_chars=1600)
    check("截断后 used_hits 与上下文编号一致",
          len(used) < len(many) and ctx.count("[S") == len(used) and len(used) >= 1)
    cleaned, removed = answer.strip_invalid_citations("A [S1, S9] B [S2,S3]", 1)
    check("多引用越界只保留合法编号",
          " ".join(cleaned.split()) == "A [S1] B" and removed == 3)
    spaced, spaced_removed = answer.strip_invalid_citations("A [S1 S9] B", 3)
    check("空格分隔的多引用可清理",
          " ".join(spaced.split()) == "A [S1] B" and spaced_removed == 1)

    from server.graph.analysis import _strip_numeric_citations
    from server.writing import copilot as writing

    num_clean, num_removed = _strip_numeric_citations("[1] [9] [1,9] [8-10]", 5)
    check("综述数字引用越界清理",
          num_clean.strip() == "[1]  [1]" and num_removed == 5)
    cite_clean, cite_removed = writing.strip_numeric_citations("[1] [1,2] [1-3] [9]", {1, 2, 3})
    check("写作 [1,2] 与 [1-3] 引用清理",
          cite_clean.strip() == "[1] [1, 2] [1, 2, 3]" and cite_removed == 1)

    print("[7] 拒答与数值校验")
    refuse_issues = answer.verify("无法从当前文献库中找到明确依据。", [{"text": "无关片段"}])
    check("拒答不误报未标注来源",
          not any(i["type"] == "citation" and i["level"] == "warn" for i in refuse_issues))
    num_issues = answer.verify("准确率 95.2% [12]", [{"text": "准确率 95.2%"}])
    check("引用编号不被当作数值", not any(i["type"] == "numeric" for i in num_issues))

    print("[8] 扫描件与实验容错")
    scan_path = str(tmp / "scan.pdf")
    doc = fitz.open()
    doc.new_page().insert_text((72, 72), "x", fontsize=8)
    doc.save(scan_path)
    doc.close()
    scanned = await pdf_parser.parse_pdf(Path(scan_path).read_bytes(), "scan.pdf")
    check("扫描件不生成占位 chunks", scanned.is_scanned and len(scanned.chunks) == 0)
    cell = experiment._verify_cell("8 NVIDIA P100 GPUs", {1}, {1: "we use 8 nvidia p100 gpus"})
    check("实验单元格非 dict 容错", isinstance(cell, dict) and cell["value"].startswith("8 NVIDIA"))

    print("[9] 翻译与导出")
    segs, _ = translate.segments_of([
        "Preprint. Under review.", "This is a sufficiently long paragraph about attention.",
        "123", "Copyright © 2024"])
    check("翻译段落清洗页眉页脚", len(segs) == 1, str(segs))
    md = "## 标题\n正文引用 [1]。"
    docx_bytes = copilot.export_document("主题", md, "docx")[0]
    tex_bytes = copilot.export_document("主题", md, "tex")[0]
    check("Word 导出有效", docx_bytes[:2] == b"PK" and len(docx_bytes) > 1000)
    check("LaTeX 导出有效", b"\\documentclass" in tex_bytes)

    print("[10] 版本判重 / RRF / 上传限制 / Future Work 页码")
    check("同源版本判重", dedup.is_same_work(
        {"arxiv_id": "1706.03762", "title": "Attention Is All You Need"},
        {"arxiv_id": "1706.03762", "title": "Attention Is All You Need (v7)"}))

    pid2 = db.insert_paper({"filename": "q.pdf", "stored_name": "y.pdf", "sha256": "def",
                            "title": "BERT", "arxiv_id": "1810.04805"})
    db.insert_chunks(pid2, [{"page": 1, "heading": "", "text": "BERT uses bidirectional Transformers.",
                             "bbox": None}])
    db.update_paper(pid2, status="ready")

    async def fake_expand(_q): return [_q]

    async def fake_dense(_q, _k, _pids=None):
        return [{"chunk_id": f"{pid}:0", "paper_id": pid, "page": 1,
                 "text": "We train on 8 NVIDIA P100 GPUs.", "similarity": 0.9},
                {"chunk_id": f"{pid2}:0", "paper_id": pid2, "page": 1,
                 "text": "BERT uses bidirectional Transformers.", "similarity": 0.8}]

    def fake_sparse(_q, _k, _pids=None):
        return list(reversed(awaitable_dense))

    awaitable_dense = await fake_dense("", 0)
    hybrid._expand_queries = fake_expand
    index.dense_search = fake_dense
    index.sparse_search = fake_sparse
    fused = await hybrid.retrieve("gpu bert", k=2, rerank=False)
    check("RRF 融合跨文献召回", {h["paper_id"] for h in fused} == {pid, pid2})

    from server import main as server_main
    check("上传限制已配置",
          server_main.MAX_FILES >= 1 and server_main.MAX_UPLOAD_BYTES >= 1024 * 1024)

    db.insert_chunks(pid, [{"page": 2, "heading": "5 Future Work",
                            "text": "Future work should explore multimodal pretraining.", "bbox": None}])

    async def fake_json(_system, _user, temperature=0.0):
        return '[{"text": "探索多模态预训练", "page": 2}]'

    graph_analysis.llm.json_chat = fake_json
    ideas = await graph_analysis._extract_ideas(
        {"id": pid, "title": parsed.title, "year": "2017"}, asyncio.Semaphore(1))
    check("Future Work 页码来自实际片段", bool(ideas) and ideas[0]["page"] == 2)

    failed = [n for n, ok in checks if not ok]
    print(f"\n{len(checks) - len(failed)}/{len(checks)} 通过")
    if failed:
        print("失败项：", "、".join(failed))
        sys.exit(1)


if __name__ == "__main__":
    import asyncio
    asyncio.run(main())
