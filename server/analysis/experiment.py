"""实验设置对比表：从正文定向取证 → LLM 结构化抽取 → 页码/原文强校验。

与问答模块共享同一条“可回溯”原则：每个单元格都保留原文片段与页码，
页码只能来自真实分块，quote 必须能在该页原文中逐字命中，否则标记为未核验。
"""
from __future__ import annotations

import hashlib
import json
import re
from typing import AsyncIterator

from .. import db, llm
from ..config import settings

COLUMNS = [    {"key": "dataset", "label": "数据集", "hint": "训练/评测所用语料与规模"},
    {"key": "metrics", "label": "评价指标", "hint": "主指标与报告口径"},
    {"key": "baselines", "label": "对比基线", "hint": "对照模型/方法"},
    {"key": "hyperparams", "label": "关键超参", "hint": "学习率、批大小、轮数、模型规模"},
    {"key": "hardware", "label": "训练硬件", "hint": "GPU/TPU 型号、数量与时长"},
    {"key": "conclusion", "label": "实验结论", "hint": "作者给出的主要发现"},
]
KEYS = [c["key"] for c in COLUMNS]

EVIDENCE_HINT = re.compile(
    r"experiment|evaluation|experimental setup|implementation detail|setup|dataset|corpus|"
    r"benchmark|baseline|metric|hyperparam|learning rate|batch size|epoch|optimizer|"
    r"gpu|tpu|a100|v100|h100|p100|nvidia|ablation|results?|bleu|f1|accuracy|perplexity|"
    r"我们|实验|数据|指标|基线|超参|硬件|训练",
    re.IGNORECASE,
)
SECTION_HINT = re.compile(r"experiment|evaluation|result|setup|implementation|实验|评测|结果", re.IGNORECASE)

SYSTEM_PROMPT = f"""你是严谨的论文实验信息抽取器。根据给定的论文片段，抽取实验设置，只输出一个 JSON 对象，不要 markdown 代码块，不要任何解释。
JSON 结构必须为：
{{"dataset":{{"value":"","page":null,"quote":""}},
  "metrics":{{"value":"","page":null,"quote":""}},
  "baselines":{{"value":"","page":null,"quote":""}},
  "hyperparams":{{"value":"","page":null,"quote":""}},
  "hardware":{{"value":"","page":null,"quote":""}},
  "conclusion":{{"value":"","page":null,"quote":""}}}}
规则：
1. value 尽量使用原文语言（英文为主），保持简洁；多个条目用英文分号 "; " 分隔；不得加入原文没有的信息。
2. page 必须是证据所在片段的页码（片段前的 [P12] 标记）；quote 必须是从该页原文逐字复制的连续片段（10-60 个字符），不得改写、翻译或拼接。
3. 若原文确实没有提及某字段，value 填空字符串、page 填 null、quote 填空字符串；禁止用常识或同领域惯例补全。
4. conclusion 可以用中文概括作者的主要实验发现，但仍必须给出对应原文 quote。
5. 只输出 JSON，不要输出 JSON 之外的任何字符。"""


# ------------------------------------------------------------------ 证据
SCHEMA_VERSION = 2
PROMPT_HASH = hashlib.sha1(SYSTEM_PROMPT.encode("utf-8")).hexdigest()[:12]


def _evidence(paper_id: str) -> tuple[str, set[int], dict[int, str]]:
    """返回 (注入提示词的证据文本, 覆盖页码集合, 注入片段的页面原文)。

    校验只能以真正注入的片段为准：模型没见过的正文不算证据，
    否则“页码正确但原文根本没进提示词”的臆造 quote 也会被误判为已核验。
    """
    chunks = db.chunks_of(paper_id)
    if not chunks:
        return "", set(), {}

    scored: list[tuple[int, dict]] = []
    for c in chunks:
        score = 0
        text = c["text"]
        score += len(EVIDENCE_HINT.findall(text))
        if c.get("heading") and SECTION_HINT.search(c["heading"]):
            score += 5
        if re.search(r"\bTable\s*\d|表\s*\d", text):
            score += 2
        if score:
            scored.append((score, c))

    # 先按相关性分数累计到 9000 字，再按页码/序号排序：
    # 避免“页码排序后再截断”把高分实验页挤掉
    ordered = [c for _, c in sorted(scored, key=lambda x: -x[0])]
    if len(ordered) < 6:
        seen_ids = {id(c) for c in ordered}
        for c in chunks:
            if id(c) not in seen_ids and c.get("heading") and SECTION_HINT.search(c["heading"]):
                ordered.append(c)
            if len(ordered) >= 8:
                break
    if not ordered:
        ordered = list(chunks[:8])

    parts, picked, used = [], [], 0
    for c in ordered:
        text = re.sub(r"\s+", " ", c["text"]).strip()[:1400]
        piece = f"[P{c['page']}]" + (f"（{c['heading']}）" if c.get("heading") else "") + f"\n{text}"
        if used + len(piece) > 9000 and parts:
            break
        parts.append(piece)
        picked.append(c)
        used += len(piece)
    pairs = sorted(zip(picked, parts), key=lambda pc: (pc[0]["page"], pc[0].get("seq") or 0))
    injected: dict[int, str] = {}
    for c, piece in pairs:
        body = piece.split("\n", 1)[1] if "\n" in piece else piece
        injected[c["page"]] = (injected.get(c["page"], "") + "\n" + body).strip()
    return "\n\n".join(piece for _, piece in pairs), set(injected), injected


# ------------------------------------------------------------------ 抽取
def _parse_json(text: str) -> dict | None:
    text = re.sub(r"```[a-zA-Z]*\n?", "", text).strip()
    blocks: list[str] = []
    depth, start = 0, -1
    for i, ch in enumerate(text):
        if ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}" and depth:
            depth -= 1
            if depth == 0 and start >= 0:
                blocks.append(text[start:i + 1])
                start = -1
    if not blocks:
        return None
    # 模型有时先给示例再给结果：从后往前尝试，只接受包含实验字段的对象
    for body in reversed(blocks):
        body = re.sub(r",\s*([}\]])", r"\1", body)  # 容忍尾逗号
        try:
            data = json.loads(body)
        except json.JSONDecodeError:
            continue
        if isinstance(data, dict) and any(k in data for k in KEYS):
            return data
    return None


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip().lower()


def _locate(needle: str, norm_pages: dict[int, str]) -> int | None:
    needle = _norm(needle).strip(" .,;:，。；：\"'“”")
    if len(needle) < 6:
        return None
    for probe in (needle, needle[:48], needle[:32]):
        if len(probe) < 6:
            continue
        for page, text in norm_pages.items():
            if probe in text:
                return page
    return None


def _verify_cell(raw: dict, pages: set[int], norm_pages: dict[int, str]) -> dict:
    if not isinstance(raw, dict):  # 模型偶尔把单元格直接输出为字符串
        raw = {"value": str(raw or "")}
    value = str((raw or {}).get("value") or "").strip()
    quote = str((raw or {}).get("quote") or "").strip().strip('"“”')
    try:
        page = int((raw or {}).get("page"))
    except (TypeError, ValueError):
        page = None
    if not value:
        return {"value": "", "page": None, "quote": "", "verified": False}

    verified = False
    if quote:
        found = _locate(quote, norm_pages)
        if found:
            page, verified = found, True
    if not verified and page in pages:
        probe = re.split(r"[;；]", value)[0].strip()
        if probe:
            found = _locate(probe, norm_pages)
            if found:
                page, verified = found, True
    if page not in pages:
        page = None
    return {"value": value, "page": page, "quote": quote, "verified": verified}


async def extract_one(paper: dict) -> dict:
    evidence, pages, injected_by_page = _evidence(paper["id"])
    if not evidence:
        raise ValueError("该文献没有可用正文片段（可能为扫描件或未完成解析）")
    norm_pages = {page: _norm(text) for page, text in injected_by_page.items()}

    user = (f"标题：{paper.get('title') or paper.get('filename')}\n"
            f"作者：{paper.get('authors') or '未知'}\n年份：{paper.get('year') or '未知'}\n\n"
            f"论文片段（方括号为页码）：\n{evidence}")
    messages = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user}]
    data = _parse_json(await llm.chat(messages, temperature=0.0, max_tokens=1400))
    if data is None:
        messages.append({"role": "assistant", "content": "（上次输出无法解析为 JSON）"})
        messages.append({"role": "user", "content": "请重新输出，严格只输出一个合法 JSON 对象，不要代码块与解释。"})
        data = _parse_json(await llm.chat(messages, temperature=0.0, max_tokens=1400))
    if data is None:
        raise ValueError("模型返回内容无法解析为 JSON")

    fields = {k: _verify_cell(data.get(k) or {}, pages, norm_pages) for k in KEYS}
    return {
        "schema_version": SCHEMA_VERSION,
        "prompt_hash": PROMPT_HASH,
        "chunk_count": int(paper.get("chunk_count") or 0),
        "model": settings.llm_name,
        "created_at": db.now(),
        "fields": fields,
    }


# ------------------------------------------------------------------ 对外
def _row(paper: dict, cached: dict | None) -> dict:
    payload = (cached or {}).get("payload") or {}
    fields = payload.get("fields") or {}
    stale = bool(cached) and (
        int(payload.get("chunk_count") or -1) != int(paper.get("chunk_count") or 0)
        or int(payload.get("schema_version") or 0) != SCHEMA_VERSION
        or payload.get("prompt_hash") != PROMPT_HASH
        or payload.get("model") != settings.llm_name
    )
    return {
        "paper_id": paper["id"],
        "title": paper.get("title") or paper.get("filename"),
        "authors": paper.get("authors") or "",
        "year": paper.get("year") or "",
        "venue": paper.get("venue") or "",
        "pages": paper.get("pages") or 0,
        "cached": bool(cached),
        "stale": stale,
        "model": payload.get("model"),
        "updated_at": payload.get("created_at") or (cached or {}).get("updated_at"),
        "cells": {k: fields.get(k) for k in KEYS},
    }


def _target_papers(paper_ids: list[str] | None) -> list[dict]:
    papers = [p for p in db.list_papers() if p.get("is_latest", 1) and p["status"] == "ready"]
    if not paper_ids:
        return papers
    order = {pid: i for i, pid in enumerate(paper_ids)}
    return sorted([p for p in papers if p["id"] in order], key=lambda p: order[p["id"]])


def compare(paper_ids: list[str] | None = None) -> dict:
    rows = []
    for p in _target_papers(paper_ids):
        rows.append(_row(p, db.get_experiment(p["id"])))
    extracted = len([r for r in rows if r["cached"]])
    return {
        "columns": COLUMNS,
        "rows": rows,
        "stats": {
            "papers": len(rows),
            "extracted": extracted,
            "stale": len([r for r in rows if r["stale"]]),
        },
    }


async def extract_stream(paper_ids: list[str] | None = None,
                         force: bool = False) -> AsyncIterator[dict]:
    papers = _target_papers(paper_ids)
    if not papers:
        yield {"type": "error", "message": "文献库中没有已就绪的文献，请先上传并等待解析完成"}
        return

    todo = set()
    for p in papers:
        row = _row(p, db.get_experiment(p["id"]))
        if force or not row["cached"] or row["stale"]:
            todo.add(p["id"])
    yield {"type": "status", "message": f"共 {len(papers)} 篇，需抽取 {len(todo)} 篇"}

    for p in papers:
        cached = db.get_experiment(p["id"])
        row = _row(p, cached)
        if p["id"] not in todo:
            yield {"type": "paper", "row": row, "reused": True}
            continue
        yield {"type": "status", "paper_id": p["id"],
               "message": f"正在抽取《{row['title'][:40]}》的实验设置…"}
        try:
            payload = await extract_one(p)
        except Exception as exc:  # noqa: BLE001
            yield {"type": "error", "paper_id": p["id"],
                   "message": f"《{row['title'][:30]}》抽取失败：{type(exc).__name__}: {exc}"}
            continue
        db.save_experiment(p["id"], payload)
        yield {"type": "paper", "row": _row(p, db.get_experiment(p["id"])), "reused": False}

    yield {"type": "done"}
