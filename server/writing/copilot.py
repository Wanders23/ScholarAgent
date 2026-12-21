"""学术 Copilot：无幻觉论文框架、架构图脚本生成、CSV 数据可视化与图注提炼。"""
from __future__ import annotations

import io
import json
import re
from typing import AsyncIterator

import pandas as pd

from .. import db, llm
from ..rag import hybrid

OUTLINE_PROMPT = """你是顶级学术导师。请基于给定主题与本地文献片段，输出一份可直接用于开题的中文论文框架：
1. 结构包含：标题、Abstract（150 字）、1 引言、2 相关工作、3 方法、4 实验设计、5 讨论、6 结论；
2. 每个小节给出 2-4 条写作要点，关键论断必须标注引用编号，如 [1][3]；
3. 引用编号只能来自“允许引用的文献列表”，禁止出现列表之外的编号；
4. 不得编造实验数据、指标或结论，缺失处写“待补充实验”；
5. 使用 Markdown 标题与列表，语言严谨、不要空话。"""


def strip_numeric_citations(text: str, valid: set[int]) -> tuple[str, int]:
    """清理 [1] / [1, 2] / [1-3] 形式的引用，只保留 valid 中的编号。"""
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
        keep = [x for x in nums if x in valid]
        removed += len(nums) - len(keep)
        if not keep:
            return ""
        return "[" + ", ".join(str(x) for x in keep) + "]"

    return re.sub(r"\[([0-9,\-\s]+)\]", repl, text), removed


async def outline_stream(topic: str) -> AsyncIterator[dict]:
    try:
        hits = await hybrid.retrieve(topic, k=6)
    except Exception:  # noqa: BLE001
        hits = []
    context, _ = hybrid.context_block(hits, max_chars=5000)
    context = context or "（当前文献库为空）"
    papers = [p for p in db.list_papers() if p.get("is_latest", 1) and p["status"] == "ready"]
    # 补全全部允许引用文献的摘要，避免框架引用了上下文里没出现过的文献
    supplements = []
    for p in papers:
        abstract = (p.get("abstract") or "").strip()
        if abstract:
            supplements.append(f"《{p.get('title')}》摘要：{abstract[:400]}")
    if supplements:
        context = (context + "\n\n【文献摘要补充（覆盖全部允许引用文献）】\n"
                   + "\n\n".join(supplements))[:12000]
    refs = [f"[{i}] {p.get('title')}（{p.get('authors') or '作者未知'}，{p.get('year') or '年份未知'}）"
            for i, p in enumerate(papers, start=1)]
    ref_text = "\n".join(refs) or "（无，请在正文中避免引用编号）"

    yield {"type": "status", "message": f"检索到 {len(hits)} 个支撑片段，生成框架中…"}
    messages = [
        {"role": "system", "content": OUTLINE_PROMPT},
        {"role": "user", "content": f"研究主题：{topic}\n\n【本地文献片段】\n{context}\n\n"
                                    f"【允许引用的文献列表】\n{ref_text}"},
    ]
    full = ""
    async for tok in llm.stream_chat(messages, temperature=0.35):
        full += tok
        yield {"type": "token", "text": tok}

    valid = {i for i in range(1, len(papers) + 1)}
    original = {int(x) for x in re.findall(r"\[(\d+)\]", full)}
    full, removed = strip_numeric_citations(full, valid)
    cited = {int(x) for x in re.findall(r"\[(\d+)\]", full)}
    yield {
        "type": "refs",
        "refs": [{"index": i, "title": p.get("title"), "authors": p.get("authors"),
                  "year": p.get("year"), "filename": p.get("filename"), "id": p.get("id")}
                 for i, p in enumerate(papers, start=1)],
        "citations": sorted(cited),
        "invalid": sorted(original - valid),
    }
    if removed:
        yield {"type": "guard", "removed": removed,
               "message": f"已移除 {removed} 个不在本地文献库中的引用编号"}
    yield {"type": "done", "answer": full}


DRAFT_PROMPT = """你是学术写作助手。请基于本地文献证据，写一篇中文论文草稿（Markdown）：
# 标题
## 摘要（150-200 字）
## 1 引言
## 2 相关工作
## 3 方法
## 4 实验与分析
## 5 结论与展望
要求：
1. 正文关键论断必须用 [n] 标注来源，n 只能来自“允许引用的文献列表”；
2. 不得编造实验数据、指标、论文或引用；证据不足处写“（文献中未给出）”；
3. 不要输出参考文献列表，系统会自动追加本地真实条目；
4. 语言学术化，总长度 900-1400 字。"""


def _ready_papers(paper_ids: list[str] | None = None) -> list[dict]:
    papers = [p for p in db.list_papers() if p.get("is_latest", 1) and p["status"] == "ready"]
    if paper_ids:
        order = {pid: i for i, pid in enumerate(paper_ids)}
        papers = sorted([p for p in papers if p["id"] in order], key=lambda p: order[p["id"]])
    return papers


def _ref_entry(i: int, p: dict) -> str:
    authors = (p.get("authors") or "作者未知").split(",")[0].strip()
    venue = p.get("venue") or "arXiv"
    return f"[{i}] {authors}. {p.get('title') or p.get('filename')}. {venue}, {p.get('year') or '年份未知'}."


async def draft_stream(topic: str, paper_ids: list[str] | None = None) -> AsyncIterator[dict]:
    topic = (topic or "").strip()
    if not topic:
        yield {"type": "error", "message": "请先填写研究主题"}
        return
    papers = _ready_papers(paper_ids)
    if not papers:
        yield {"type": "error", "message": "文献库中没有已就绪的文献，无法生成有依据的草稿"}
        return

    yield {"type": "status", "message": "检索本地文献证据…"}
    try:
        hits = await hybrid.retrieve(topic, k=8, paper_ids=[p["id"] for p in papers] or None)
    except Exception:  # noqa: BLE001
        hits = []
    context, _ = hybrid.context_block(hits, max_chars=8000)
    supplements = []
    for p in papers:
        abstract = (p.get("abstract") or "").strip()
        if abstract:
            supplements.append(f"《{p.get('title')}》摘要：{abstract[:450]}")
    if supplements:
        context = (context + "\n\n【文献摘要补充（覆盖全部允许引用文献）】\n"
                   + "\n\n".join(supplements))[:14000]
    if not context:
        context = "\n\n".join(
            f"《{p.get('title')}》摘要：{(p.get('abstract') or '')[:400]}" for p in papers)
    refs = [{"index": i, "title": p.get("title"), "authors": p.get("authors"),
             "year": p.get("year"), "venue": p.get("venue"), "id": p.get("id")}
            for i, p in enumerate(papers, start=1)]
    ref_text = "\n".join(_ref_entry(r["index"], p) for r, p in zip(refs, papers))
    yield {"type": "refs", "refs": refs}

    messages = [
        {"role": "system", "content": DRAFT_PROMPT},
        {"role": "user", "content": f"研究主题：{topic}\n\n【本地文献证据】\n{context}\n\n"
                                    f"【允许引用的文献列表】\n{ref_text}"},
    ]
    yield {"type": "status", "message": f"基于 {len(hits)} 个片段写作中…"}
    full = ""
    async for tok in llm.stream_chat(messages, temperature=0.35):
        full += tok
        yield {"type": "token", "text": tok}

    valid = {i for i in range(1, len(papers) + 1)}
    invalid = sorted({int(x) for x in re.findall(r"\[(\d+)\]", full)} - valid)
    full, removed = strip_numeric_citations(full, valid)
    full = full.strip()
    cited = {int(x) for x in re.findall(r"\[(\d+)\]", full)}
    references = "\n\n## 参考文献\n" + "\n".join(
        _ref_entry(r["index"], p) for r, p in zip(refs, papers))
    answer = full + references
    yield {
        "type": "guard",
        "citations": sorted(cited),
        "invalid": invalid,
        "removed": removed,
        "message": (f"已移除 {removed} 个不存在于文献库的引用" if removed else "引用全部可溯源"),
    }
    yield {"type": "done", "answer": answer, "refs": refs,
           "citations": sorted(cited), "invalid": invalid}


def export_document(topic: str, markdown: str, fmt: str = "md") -> tuple[bytes, str, str]:
    markdown = (markdown or "").strip()
    if fmt == "tex":
        return _markdown_to_tex(topic, markdown).encode("utf-8"), "application/x-tex; charset=utf-8", "tex"
    if fmt == "docx":
        return (_markdown_to_docx(markdown),
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document", "docx")
    return markdown.encode("utf-8"), "text/markdown; charset=utf-8", "md"


def _markdown_to_tex(topic: str, markdown: str) -> str:
    def inline(s: str) -> str:
        s = re.sub(r"\*\*(.+?)\*\*", r"\\textbf{\1}", s)
        s = re.sub(r"`([^`]+)`", r"\\texttt{\1}", s)
        s = s.replace("&", r"\&").replace("%", r"\%").replace("#", r"\#").replace("_", r"\_")
        return s

    body, in_list = [], False
    for raw in markdown.splitlines():
        line = raw.strip()
        if not line:
            continue
        m = re.match(r"^(#+)\s*(.+)$", line)
        if m:
            if in_list:
                body.append("\\end{itemize}")
                in_list = False
            level = min(len(m.group(1)), 3)
            cmd = ["section", "subsection", "subsubsection"][level - 1]
            body.append(f"\\{cmd}{{{inline(m.group(2))}}}")
        elif re.match(r"^[-*]\s+", line):
            if not in_list:
                body.append("\\begin{itemize}")
                in_list = True
            item = re.sub(r"^[-*]\s+", "", line)
            body.append("  \\item " + inline(item))
        else:
            body.append(inline(line) + "\n")
    if in_list:
        body.append("\\end{itemize}")
    title = inline(topic or "论文草稿")
    return ("\\documentclass[11pt]{ctexart}\n\\usepackage[margin=2.5cm]{geometry}\n"
            "\\usepackage{hyperref}\n\\title{" + title + "}\n\\date{}\n\\begin{document}\n"
            "\\maketitle\n" + "\n".join(body) + "\n\\end{document}\n")


def _markdown_to_docx(markdown: str) -> bytes:
    from docx import Document

    doc = Document()
    in_code = False
    for raw in markdown.splitlines():
        line = raw.rstrip()
        if line.strip().startswith("```"):
            in_code = not in_code
            continue
        if in_code or not line.strip():
            if in_code:
                doc.add_paragraph(line)
            continue
        m = re.match(r"^(#+)\s*(.+)$", line.strip())
        if m:
            doc.add_heading(re.sub(r"\*\*(.+?)\*\*", r"\1", m.group(2)), level=min(len(m.group(1)), 4))
            continue
        if re.match(r"^[-*]\s+", line.strip()):
            doc.add_paragraph(re.sub(r"^[-*]\s+", "", line.strip()), style="List Bullet")
            continue
        doc.add_paragraph(re.sub(r"\*\*(.+?)\*\*", r"\1", line.strip()))
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


DIAGRAM_PROMPTS = {
    "mermaid": "生成 Mermaid 流程图（graph TD 或 flowchart LR）。只输出 mermaid 代码，不要解释，节点文字使用中文。",
    "graphviz": "生成 Graphviz DOT 代码。只输出 dot 代码，节点文字使用中文，包含 rankdir 与节点样式。",
    "tikz": "生成 LaTeX TikZ 代码（使用 tikzpicture、node、draw、arrow），可直接放入论文。只输出代码。",
    "matplotlib": "生成 Python matplotlib 绘图脚本，演示该架构/流程的示意结构（可用框与箭头），包含中文注释。只输出代码。",
}


async def diagram(kind: str, description: str) -> dict:
    kind = kind if kind in DIAGRAM_PROMPTS else "mermaid"
    code = await llm.chat([
        {"role": "system", "content": DIAGRAM_PROMPTS[kind]},
        {"role": "user", "content": f"研究对象：{description}"},
    ], temperature=0.2, max_tokens=1200)
    code = _strip_fence(code)
    return {"kind": kind, "code": code, "description": description}


def _strip_fence(text: str) -> str:
    m = re.search(r"```[a-zA-Z]*\n([\s\S]*?)```", text)
    return (m.group(1) if m else text).strip()


# ------------------------------------------------------------------ CSV 可视化
MAX_CSV_BYTES = 8 * 1024 * 1024
MAX_CSV_ROWS = 20000


def profile_csv(data: bytes) -> dict:
    if len(data) > MAX_CSV_BYTES:
        raise ValueError(f"CSV 超过 {MAX_CSV_BYTES // (1024 * 1024)}MB 限制")
    df = pd.read_csv(io.BytesIO(data), nrows=MAX_CSV_ROWS)
    if df.empty:
        raise ValueError("CSV 没有数据行")
    df = df.dropna(how="all")
    numeric = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    return {
        "columns": [{"name": str(c), "dtype": str(df[c].dtype),
                     "missing": int(df[c].isna().sum()),
                     "numeric": c in numeric} for c in df.columns],
        "rows": int(len(df)),
        "truncated": len(df) >= MAX_CSV_ROWS,
        "numeric_columns": [str(c) for c in numeric],
        "preview": json.loads(df.head(8).to_json(orient="records", force_ascii=False)),
        "describe": json.loads(df[numeric].describe().to_json(force_ascii=False)) if numeric else {},
        "raw": df,
    }


CHART_TYPES = ("line", "bar", "area", "scatter", "pie", "radar")


def resolve_chart_axes(prof: dict, chart_type: str, x: str | None,
                       y: list[str] | None) -> tuple[str, list[str]]:
    """把前端传来的 X/Y 校正成可用坐标轴：排除 X=Y 退化、校验图类型对列的要求。"""
    chart_type = chart_type if chart_type in CHART_TYPES else "line"
    df: pd.DataFrame = prof["raw"]
    cols = [str(c) for c in df.columns]
    numeric = [str(c) for c in prof.get("numeric_columns", [])]
    y = [str(v) for v in (y or []) if str(v) in cols]

    # 排除 X 轴列，避免 epoch -> epoch 这种退化
    if x is None:
        cat = [c for c in cols if c not in numeric and c not in y]
        x = cat[0] if cat else next((c for c in cols if c not in y), cols[0])
    if x not in cols:
        x = cols[0]
    y = [c for c in y if c != x]

    if chart_type == "pie":
        if len(y) > 1:
            y = y[:1]
        if not y:
            y = [c for c in numeric if c != x][:1]
        if not y:
            raise ValueError("饼图需要至少 1 个数值指标列")
        if (pd.to_numeric(df[y[0]], errors="coerce").dropna() < 0).any():
            raise ValueError("饼图数值列不能包含负数")
        return x, y

    if chart_type == "radar":
        cand = [c for c in numeric if c != x]
        y = [c for c in y if c in cand]
        if len(y) < 2:
            for c in cand:
                if c not in y:
                    y.append(c)
                if len(y) >= 2:
                    break
        if len(y) < 2:
            raise ValueError("雷达图至少需要 2 个数值指标列")
        return x, y[:6]

    if chart_type == "scatter":
        if x not in numeric:
            raise ValueError("散点图横轴必须是数值列")
        if not y:
            y = [c for c in numeric if c != x][:1]
        if not y:
            raise ValueError("散点图至少需要 1 个数值 Y 列")
        return x, y[:5]

    # line / bar / area
    if not y:
        y = [c for c in numeric if c != x][:2]
    if not y:
        y = [c for c in cols if c != x][:1]
    if not y or y == [x]:
        raise ValueError("请选择与横轴不同的 Y 轴指标列")
    return x, y[:5]


def chart_option(prof: dict, chart_type: str, x: str | None, y: list[str]) -> dict:
    df: pd.DataFrame = prof["raw"]
    chart_type = chart_type if chart_type in CHART_TYPES else "line"
    numeric = prof["numeric_columns"]
    if not y:
        y = numeric[:1]
    if x is None:
        x = next((str(c) for c in df.columns if str(c) not in y), str(df.columns[0]))

    labels = [str(v) for v in df[x].tolist()]
    colors = ["#2563eb", "#0d9488", "#c2410c", "#7c3aed", "#b91c1c", "#65a30d"]

    if chart_type == "pie":
        value_col = y[0]
        return {
            "tooltip": {"trigger": "item"},
            "legend": {"bottom": 0},
            "series": [{
                "type": "pie", "radius": ["38%", "68%"],
                "itemStyle": {"borderRadius": 4, "borderColor": "#fff", "borderWidth": 1},
                "label": {"formatter": "{b}\n{d}%"},
                "data": [{"name": labels[i], "value": float(df[value_col].iloc[i])}
                         for i in range(len(df))],
            }],
        }

    if chart_type == "radar":
        cols = y[:6] or numeric[:6]
        max_vals = {c: float(df[c].max()) for c in cols}
        return {
            "tooltip": {},
            "legend": {"bottom": 0},
            "radar": {
                "radius": "66%",
                "center": ["50%", "52%"],
                "indicator": [{"name": c, "max": max_vals[c] * 1.1 or 1} for c in cols],
            },
            "series": [{
                "type": "radar",
                "data": [{
                    "name": labels[i],
                    "value": [float(df[c].iloc[i]) for c in cols],
                } for i in range(min(len(df), 8))],
            }],
        }

    series = []
    for i, col in enumerate(y[:5]):
        if chart_type == "scatter":
            item = {"type": "scatter", "name": col, "symbolSize": 9,
                    "data": [[float(a), float(b)] for a, b in zip(df[x], df[col])],
                    "itemStyle": {"color": colors[i % len(colors)]}}
            x_axis = {"type": "value", "name": x}
        else:
            item = {"type": "line" if chart_type in ("line", "area") else "bar", "name": col,
                    "data": [None if pd.isna(v) else float(v) for v in df[col]],
                    "smooth": chart_type != "bar",
                    "itemStyle": {"color": colors[i % len(colors)]},
                    "lineStyle": {"width": 2.4}}
            if chart_type == "area":
                item["areaStyle"] = {"opacity": 0.18}
            x_axis = {"type": "category", "data": labels, "boundaryGap": chart_type == "bar"}
        series.append(item)

    return {
        "tooltip": {"trigger": "axis"},
        "legend": {"bottom": 0, "type": "scroll"},
        "grid": {"left": 48, "right": 24, "top": 32, "bottom": 56},
        "xAxis": x_axis,
        "yAxis": {"type": "value", "splitLine": {"lineStyle": {"color": "#eef2f7"}}},
        "series": series,
    }


async def caption(prof: dict, chart_type: str, x: str, y: list[str]) -> str:
    df: pd.DataFrame = prof["raw"]
    y = [c for c in y if c and c != x]
    if not y:
        raise ValueError("没有可用的 Y 轴指标列")
    stats = {}
    for col in y[:5]:
        s = pd.to_numeric(df[col], errors="coerce").dropna()
        if len(s):
            stats[col] = {"min": round(float(s.min()), 3), "max": round(float(s.max()), 3),
                          "mean": round(float(s.mean()), 3),
                          "trend": round(float(s.iloc[-1] - s.iloc[0]), 3)}
    prompt = (
        "你是学术论文作者。根据统计结果，为该数据图写一条符合学术规范的英文 Figure Caption（30-50 词），"
        "并附一句中文结论。只输出两行：第一行以 Figure 1. 开头，第二行以“结论：”开头。"
        f"图表类型：{chart_type}；横轴 X={x}（仅作横轴，不是纵轴指标）；"
        f"纵轴 Y={', '.join(y)}；样本数：{len(df)}。"
        "trend 字段的定义是“末值减首值”：正值表示上升，负值表示下降，请据此描述趋势。"
        "不得编造统计量，不得把横轴当成纵轴指标描述。\n"
        f"统计：{json.dumps(stats, ensure_ascii=False)}"
    )
    text = await llm.chat([{"role": "user", "content": prompt}], temperature=0.2, max_tokens=220)
    text = (text or "").strip()
    # 后校验：模型偶尔会把横轴列当纵轴指标，命中则重写一次
    if x and any((x in line and ("纵轴" in line or "指标" in line)) for line in text.splitlines()):
        text = await llm.chat([{
            "role": "user",
            "content": prompt + "\n注意：上次回答误把横轴列当成纵轴指标，请只描述 Y 列趋势。"
        }], temperature=0.2, max_tokens=220)
        text = (text or "").strip()
    # 非空兜底：避免前端停留在空占位
    if not text:
        lines = [f"Figure 1. {chart_type.capitalize()} plot of {x} versus {', '.join(y)} ({len(df)} samples)."]
        parts = [f"{col} mean={st['mean']}, min={st['min']}, max={st['max']}, trend={st['trend']}"
                 for col, st in stats.items()]
        lines.append("结论：" + ("；".join(parts) if parts else "请结合数据核对趋势。"))
        text = "\n".join(lines)
    return text


def matplotlib_code(chart_type: str, x: str, y: list[str], title: str = "Figure 1") -> str:
    y = [c for c in y if c and c != x]
    if not y:
        y = ["value"]
    cols = ", ".join(repr(c) for c in y[:5])
    if chart_type == "pie":
        return f'''# 自动生成的复现脚本（ScholarAgent）
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("your_data.csv")
plt.figure(figsize=(6, 4.2), dpi=200)
plt.pie(df[{y[0]!r}], labels=df[{x!r}].astype(str), autopct="%1.1f%%")
plt.title("{title}")
plt.tight_layout()
plt.savefig("figure1.png", bbox_inches="tight")
'''

    if chart_type == "radar":
        return f'''# 自动生成的复现脚本（ScholarAgent）
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

df = pd.read_csv("your_data.csv")
cols = [{cols}]
labels = cols
row = df.iloc[0]

values = [float(pd.to_numeric(row[c], errors="coerce")) for c in cols]
angles = np.linspace(0, 2 * np.pi, len(cols), endpoint=False).tolist()
values += values[:1]
angles += angles[:1]

plt.figure(figsize=(6, 6), dpi=200)
ax = plt.subplot(111, polar=True)
ax.plot(angles, values, linewidth=1.8)
ax.fill(angles, values, alpha=0.15)
ax.set_xticks(angles[:-1])
ax.set_xticklabels(labels)
plt.title("{title}")
plt.tight_layout()
plt.savefig("figure1.png", bbox_inches="tight")
'''

    if chart_type == "scatter":
        return f'''# 自动生成的复现脚本（ScholarAgent）
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("your_data.csv")
plt.figure(figsize=(7, 4.2), dpi=200)
for c in [{cols}]:
    plt.scatter(df[{x!r}], df[c], s=24, label=c)
plt.xlabel({x!r})
plt.ylabel("Value")
plt.title("{title}")
plt.legend(frameon=False)
plt.tight_layout()
plt.savefig("figure1.png", bbox_inches="tight")
'''

    plot = (
        f"plt.plot(df[{x!r}], df[c], marker='o', label=c)"
        if chart_type in ("line", "area")
        else f"plt.bar(df[{x!r}].astype(str), df[c], label=c)"
    )
    return f'''# 自动生成的复现脚本（ScholarAgent）
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("your_data.csv")
plt.figure(figsize=(7, 4.2), dpi=200)
for c in [{cols}]:
    {plot}
plt.xlabel({x!r})
plt.ylabel("Value")
plt.title("{title}")
plt.legend(frameon=False)
plt.tight_layout()
plt.savefig("figure1.png", bbox_inches="tight")
'''
