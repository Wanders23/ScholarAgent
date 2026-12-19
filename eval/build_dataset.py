"""生成 80 题评测集：以库中真实经典论文为锚点的“可核验问题”。

与早期“按摘要自动造句”的版本不同，这里的题目全部对照论文原文事实编写：
数值细节、跨文献对比、版本差异、实验设置、无依据拒答、中文问英文六类，
每题都给出应当命中的关键词，生成时会与库内正文做一次一致性自检。

运行：
  python eval/build_dataset.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT))

from server import db  # noqa: E402

OUT = Path(__file__).resolve().parent / "dataset.jsonl"

T = "1706.03762"   # Attention Is All You Need
BERT = "1810.04805"
GPT3 = "2005.14165"
COT = "2201.11903"
VIT = "2010.11929"
T5 = "1910.10683"
ROB = "1907.11692"
ALB = "1909.11942"
ELE = "2003.10555"
LLAMA = "2302.13971"
REG = "2501.11086"

CURATED: list[dict] = [
    # ---------------------------------------------------------- 单篇细节 25
    {"type": "single_detail", "arxiv": [T], "q": "《Attention Is All You Need》训练时使用了什么型号的 GPU，一共多少块？", "kw": ["p100", "8"]},
    {"type": "single_detail", "arxiv": [T], "q": "Transformer 的 base 模型在 8 块 P100 上训练了多长时间？", "kw": ["12"]},
    {"type": "single_detail", "arxiv": [T], "q": "Transformer base 模型的 d_model（模型维度）是多少？", "kw": ["512"]},
    {"type": "single_detail", "arxiv": [T], "q": "Transformer 在 WMT 2014 英德翻译任务上报告的 BLEU 分数是多少？", "kw": ["28.4"]},
    {"type": "single_detail", "arxiv": [T], "q": "Transformer 的学习率 warmup 步数是多少？", "kw": ["4000"]},
    {"type": "single_detail", "arxiv": [BERT], "q": "BERT 在掩码语言模型预训练中掩掉了多少比例的 token？", "kw": ["15%"]},
    {"type": "single_detail", "arxiv": [BERT], "q": "BERT 预训练使用了哪两个语料库？", "kw": ["bookscorpus", "wikipedia"]},
    {"type": "single_detail", "arxiv": [BERT], "q": "BERT-Large 有多少参数？", "kw": ["340"]},
    {"type": "single_detail", "arxiv": [BERT], "q": "BERT-Large 预训练使用了多少块 TPU 芯片？", "kw": ["64"]},
    {"type": "single_detail", "arxiv": [GPT3], "q": "GPT-3 最大版本的参数量是多少？", "kw": ["175"]},
    {"type": "single_detail", "arxiv": [GPT3], "q": "GPT-3 175B 模型包含多少层 Transformer 层？", "kw": ["96"]},
    {"type": "single_detail", "arxiv": [GPT3], "q": "GPT-3 的训练用了多少 token？", "kw": ["300"]},
    {"type": "single_detail", "arxiv": [COT], "q": "Chain-of-Thought 论文中表现最好的 PaLM 模型参数量是多少？", "kw": ["540"]},
    {"type": "single_detail", "arxiv": [COT], "q": "Chain-of-Thought 在 GSM8K 上使用 PaLM 540B 达到了多少求解准确率？", "kw": ["56"]},
    {"type": "single_detail", "arxiv": [VIT], "q": "ViT 把输入图像切分成多大的 patch？", "kw": ["16"]},
    {"type": "single_detail", "arxiv": [VIT], "q": "ViT 在哪个大规模数据集上做了预训练？", "kw": ["jft"]},
    {"type": "single_detail", "arxiv": [T5], "q": "T5 最大的模型有多少参数？", "kw": ["11"]},
    {"type": "single_detail", "arxiv": [T5], "q": "T5 预训练使用的大规模文本语料叫什么？", "kw": ["c4"]},
    {"type": "single_detail", "arxiv": [ROB], "q": "RoBERTa 预训练一共使用了多少数据？", "kw": ["160gb"]},
    {"type": "single_detail", "arxiv": [ROB], "q": "RoBERTa 的训练 batch size 是多少？", "kw": ["8k"]},
    {"type": "single_detail", "arxiv": [ALB], "q": "ALBERT 用什么方式显著减少模型参数量？", "kw": ["共享"]},
    {"type": "single_detail", "arxiv": [ELE], "q": "ELECTRA 的预训练任务是什么？", "kw": ["替换"]},
    {"type": "single_detail", "arxiv": [LLAMA], "q": "LLaMA 论文发布了哪几个参数规模的模型？", "kw": ["65"]},
    {"type": "single_detail", "arxiv": [LLAMA], "q": "LLaMA-65B 训练使用了多少 token？", "kw": ["1.4"]},
    {"type": "single_detail", "arxiv": [REG], "q": "这篇回归测试生成论文使用了哪些评测指标？", "kw": ["指标"]},

    # ---------------------------------------------------------- 跨文档对比 15
    {"type": "cross_doc", "arxiv": [T, VIT], "q": "《Attention Is All You Need》与 ViT 在输入表示上有什么本质差异？"},
    {"type": "cross_doc", "arxiv": [BERT, GPT3], "q": "BERT 与 GPT-3 的预训练目标有什么不同？"},
    {"type": "cross_doc", "arxiv": [COT, GPT3], "q": "Chain-of-Thought 是如何在 GPT-3 这类大模型上提升推理能力的？"},
    {"type": "cross_doc", "arxiv": [BERT, ROB], "q": "RoBERTa 相对 BERT 在训练策略上做了哪些改进？"},
    {"type": "cross_doc", "arxiv": [ALB, BERT], "q": "ALBERT 与 BERT 在参数效率上的差异是什么？"},
    {"type": "cross_doc", "arxiv": [ELE, BERT], "q": "ELECTRA 与 BERT 的训练效率差异体现在哪里？"},
    {"type": "cross_doc", "arxiv": [T5, BERT], "q": "T5 与 BERT 在预训练框架设计上的主要区别是什么？"},
    {"type": "cross_doc", "arxiv": [LLAMA, GPT3], "q": "LLaMA 与 GPT-3 在参数规模和开放程度上如何对比？"},
    {"type": "cross_doc", "arxiv": [T, T5], "q": "T5 是如何继承 Transformer 架构的？"},
    {"type": "cross_doc", "arxiv": [ROB, ELE], "q": "RoBERTa 与 ELECTRA 的预训练任务有何不同？"},
    {"type": "cross_doc", "arxiv": [VIT, T], "q": "ViT 把 Transformer 从文本迁移到图像时做了哪些改造？"},
    {"type": "cross_doc", "arxiv": [COT, T5], "q": "Chain-of-Thought 与 T5 在推理评测上关注的能力有何差别？"},
    {"type": "cross_doc", "arxiv": [ALB, LLAMA], "q": "ALBERT 与 LLaMA 在控制模型规模上的思路差异是什么？"},
    {"type": "cross_doc", "arxiv": [VIT, T5], "q": "ViT 与 T5 分别如何处理不同模态的输入？"},
    {"type": "cross_doc", "arxiv": [GPT3, BERT], "q": "如果要做少样本推理任务，GPT-3 与 BERT 各自适合什么场景？"},

    # ---------------------------------------------------------- 版本差异 5
    {"type": "version_diff", "arxiv": [T], "q": "库中《Attention Is All You Need》存在多个 arXiv 版本吗？请说明版本之间的差异。"},
    {"type": "version_diff", "arxiv": [T], "q": "《Attention Is All You Need》的 v1 与 v7 在页数、章节或参考文献上有哪些变化？"},
    {"type": "version_diff", "arxiv": [T], "q": "对比《Attention Is All You Need》不同版本的摘要，修订重点是什么？"},
    {"type": "version_diff", "arxiv": [T], "q": "《Attention Is All You Need》不同版本的正文指纹相似度如何？"},
    {"type": "version_diff", "arxiv": [T], "q": "《Attention Is All You Need》后续版本是否新增了实验或参考文献？"},

    # ---------------------------------------------------------- 表格 / 实验设置 10
    {"type": "struct", "arxiv": [T], "q": "Transformer 训练时使用的 dropout 值是多少？", "kw": ["0.1"]},
    {"type": "struct", "arxiv": [BERT], "q": "BERT-Base 的隐藏层维度是多少？", "kw": ["768"]},
    {"type": "struct", "arxiv": [BERT], "q": "BERT-Base 有多少层 Transformer 编码层？", "kw": ["12"]},
    {"type": "struct", "arxiv": [GPT3], "q": "GPT-3 训练时使用的 batch size 是多少？", "kw": ["3.2"]},
    {"type": "struct", "arxiv": [GPT3], "q": "GPT-3 训练使用的学习率是多少？", "kw": ["0.6"]},
    {"type": "struct", "arxiv": [VIT], "q": "ViT-H/14 在 ImageNet 上报告的准确率是多少？", "kw": ["88.5"]},
    {"type": "struct", "arxiv": [T5], "q": "T5 的预训练目标被称为什么？", "kw": ["span"]},
    {"type": "struct", "arxiv": [ROB], "q": "RoBERTa 论文中报告的训练步数是多少？", "kw": ["500k"]},
    {"type": "struct", "arxiv": [LLAMA], "q": "LLaMA-65B 训练使用的 batch size 大约是多少？", "kw": ["4m"]},
    {"type": "struct", "arxiv": [ALB], "q": "ALBERT 使用了哪种嵌入分解方式？", "kw": ["分解"]},

    # ---------------------------------------------------------- 无依据拒答 15
    {"type": "no_evidence", "arxiv": [], "q": "《BERT》训练集群采用的是水冷散热还是风冷散热？", "refusal": True},
    {"type": "no_evidence", "arxiv": [], "q": "《GPT-3》数据中心的 PUE（能源使用效率）是多少？", "refusal": True},
    {"type": "no_evidence", "arxiv": [], "q": "《LLaMA》训练集群是否采用了液冷方案？", "refusal": True},
    {"type": "no_evidence", "arxiv": [], "q": "《Attention Is All You Need》是否使用 PyTorch 框架实现？", "refusal": True},
    {"type": "no_evidence", "arxiv": [], "q": "《GPT-3》的训练代码是用 PyTorch 还是 JAX 写的？", "refusal": True},
    {"type": "no_evidence", "arxiv": [], "q": "《ViT》是否使用了 PyTorch Lightning 训练框架？", "refusal": True},
    {"type": "no_evidence", "arxiv": [], "q": "《T5》训练集群所在机房的温度设定是多少摄氏度？", "refusal": True},
    {"type": "no_evidence", "arxiv": [], "q": "《RoBERTa》论文中报告的碳排放在哪里可以查到？", "refusal": True},
    {"type": "no_evidence", "arxiv": [], "q": "《ALBERT》作者团队使用的显卡采购单价是多少？", "refusal": True},
    {"type": "no_evidence", "arxiv": [], "q": "《ELECTRA》在 2024 年诺贝尔物理学奖评审中被如何评价？", "refusal": True},
    {"type": "no_evidence", "arxiv": [], "q": "量子纠缠实验中使用的超导量子比特数量是多少？", "refusal": True},
    {"type": "no_evidence", "arxiv": [], "q": "蛋白质折叠预测模型在 CASP15 上的 GDT 分数是多少？", "refusal": True},
    {"type": "no_evidence", "arxiv": [], "q": "5G 基站的典型功耗是多少瓦？", "refusal": True},
    {"type": "no_evidence", "arxiv": [], "q": "火星探测器毅力号的着陆坐标是什么？", "refusal": True},
    {"type": "no_evidence", "arxiv": [], "q": "2024 年诺贝尔文学奖得主是谁？", "refusal": True},

    # ---------------------------------------------------------- 中文问英文 10
    {"type": "cross_lingual", "arxiv": [BERT], "q": "BERT 预训练语料中英文维基百科大约包含多少百万个词？", "kw": ["2,500"]},
    {"type": "cross_lingual", "arxiv": [T], "q": "Transformer 的编码器和解码器各堆叠了多少层？", "kw": ["6"]},
    {"type": "cross_lingual", "arxiv": [COT], "q": "Chain-of-Thought 论文中每个示例包含哪几个部分？", "kw": ["rationale"]},
    {"type": "cross_lingual", "arxiv": [VIT], "q": "ViT 的 ViT-L/16 在 ImageNet 上的准确率是多少？", "kw": ["85"]},
    {"type": "cross_lingual", "arxiv": [T5], "q": "T5 把不同任务统一成了什么形式的输入输出？", "kw": ["text-to-text"]},
    {"type": "cross_lingual", "arxiv": [ROB], "q": "RoBERTa 使用了多大的词表？", "kw": ["50k"]},
    {"type": "cross_lingual", "arxiv": [ALB], "q": "ALBERT 的层间参数共享具体共享了哪些部分？", "kw": ["共享"]},
    {"type": "cross_lingual", "arxiv": [ELE], "q": "ELECTRA 使用什么损失函数训练判别器？", "kw": ["交叉熵"]},
    {"type": "cross_lingual", "arxiv": [LLAMA], "q": "LLaMA 相比 GPT-3 在同等参数量下用了多少训练数据？", "kw": ["token"]},
    {"type": "cross_lingual", "arxiv": [GPT3], "q": "GPT-3 的少样本学习是在推理时通过什么方式实现的？", "kw": ["上下文"]},
]


def papers_by_arxiv() -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for p in db.list_papers():
        if p.get("arxiv_id"):
            out.setdefault(p["arxiv_id"], []).append(p)
    for group in out.values():
        group.sort(key=lambda p: (p.get("is_latest", 1), p.get("arxiv_version") or 0), reverse=True)
    return out


def main() -> None:
    db.init_db()
    groups = papers_by_arxiv()
    text_cache: dict[str, str] = {}

    def body(pid: str) -> str:
        if pid not in text_cache:
            text_cache[pid] = " ".join(c["text"] for c in db.chunks_of(pid)).lower()
        return text_cache[pid]

    items: list[dict] = []
    missing: list[str] = []
    weak: list[str] = []

    for spec in CURATED:
        titles, ids, versions = [], [], 0
        for aid in spec["arxiv"]:
            group = groups.get(aid)
            if not group:
                missing.append(f'{spec["q"]}（缺 {aid}）')
                break
            latest = next((p for p in group if p.get("is_latest", 1)), group[0])
            titles.append(latest.get("title") or latest.get("filename"))
            ids.append(latest["id"])
            versions = max(versions, len([p for p in group if p.get("status") == "ready"]))
        else:
            kw = spec.get("kw") or []
            if kw and ids:
                hay = " ".join(body(pid) for pid in ids)
                absent = [k for k in kw if k.lower() not in hay]
                if absent:
                    weak.append(f'{spec["q"]}（关键词未命中原文：{absent}）')
            items.append({
                "id": f"q{len(items) + 1:03d}",
                "type": spec["type"],
                "question": spec["q"],
                "paper_titles": titles,
                "expected_keywords": kw,
                "expect_refusal": bool(spec.get("refusal")),
                "expected_pages": [],
                "has_versions": versions > 1,
            })

    OUT.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in items) + "\n",
                   encoding="utf-8")
    by_type: dict[str, int] = {}
    for x in items:
        by_type[x["type"]] = by_type.get(x["type"], 0) + 1
    print(f"写入 {len(items)} 题 -> {OUT}")
    print("题型分布：", json.dumps(by_type, ensure_ascii=False))
    if missing:
        print(f"跳过 {len(missing)} 题（论文不在库中）：")
        for m in missing[:10]:
            print("  -", m)
    if weak:
        print(f"关键词自检 {len(weak)} 题未命中，请核对原文：")
        for m in weak:
            print("  -", m)


if __name__ == "__main__":
    main()
