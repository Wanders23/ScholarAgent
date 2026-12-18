"""段落级双语对照翻译：按 PDF 文本块切段，逐段对齐，段数与顺序严格一致。

与整页翻译的区别：整页翻译输出一段连续译文，无法与原文逐段对应；
这里要求模型输出“编号 → 译文”的 JSON，前端按编号左右成行渲染，
因此两侧天然同频，不需要滚动比例同步。
"""
from __future__ import annotations

import json
import re

from . import llm

MAX_SEGMENTS = 40
MAX_CHARS = 6000

SYSTEM_PROMPT = """你是学术论文翻译器。输入是按编号给出的原文段落，请翻译为{lang}，并输出一个 JSON 对象：
{{"0": "第 0 段译文", "1": "第 1 段译文", ...}}
规则：
1. 键必须与输入编号一一对应，不得增删、合并或重排段落；
2. 保留公式、引用编号（如 [12]）、图表编号、URL、专有名词与专业术语；
3. 译文准确、学术化，不要解释、不要扩写、不要输出 JSON 之外的任何字符；
4. 只输出 JSON，不要 markdown 代码块。"""


def segments_of(blocks: list[str]) -> tuple[list[str], bool]:
    """过滤页眉页脚/页码，按字符预算截断，保证单次请求可控。

    返回 (段落列表, 是否因预算截断)——仅“确实有剩余段落未发送”时为 True。
    """
    segs: list[str] = []
    used = 0
    truncated = False
    for block in blocks:
        text = re.sub(r"\s+", " ", block or "").strip()
        if len(text) < 6 or re.fullmatch(r"[\d\s\-–—.]+", text):
            continue
        if re.match(r"(?i)^(preprint\.?\s*under review|under review|arxiv:\s*\d{4}\.\d{4,5}(v\d+)?|"
                    r"all rights reserved|copyright\s*©|©\s*\d{4})", text):
            continue
        if len(segs) >= MAX_SEGMENTS or used + len(text) > MAX_CHARS:
            truncated = True
            break
        segs.append(text)
        used += len(text)
    return segs, truncated


def _parse_mapping(raw: str) -> dict[int, str] | None:
    text = re.sub(r"```[a-zA-Z]*\n?", "", raw or "").strip()
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        data = json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return None
    if isinstance(data, list):
        return {i: str(v) for i, v in enumerate(data)}
    if not isinstance(data, dict):
        return None
    out: dict[int, str] = {}
    for k, v in data.items():
        try:
            out[int(str(k).strip(" []"))] = str(v).strip()
        except ValueError:
            continue
    return out


async def translate_segments(segs: list[str], target: str = "zh") -> tuple[list[str], bool]:
    """返回 (与 segs 等长的译文列表, 是否完整)。缺失段落用空字符串占位。"""
    if not segs:
        return [], True
    lang = "中文" if target != "en" else "英文"
    numbered = "\n".join(f"[{i}] {s}" for i, s in enumerate(segs))
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT.format(lang=lang)},
        {"role": "user", "content": numbered},
    ]
    budget = min(4000, 500 + sum(len(s) for s in segs))
    mapping = _parse_mapping(await llm.chat(messages, temperature=0.0, max_tokens=budget))

    if mapping is None or any(i not in mapping for i in range(len(segs))):
        messages.append({"role": "assistant",
                         "content": "（上次输出缺少编号或不是合法 JSON）"})
        messages.append({"role": "user",
                         "content": f"请重新翻译，必须输出包含 0 到 {len(segs) - 1} 全部编号的 JSON 对象，不要代码块。"})
        mapping = _parse_mapping(await llm.chat(messages, temperature=0.0, max_tokens=budget))

    if mapping is None:
        raise ValueError("模型没有返回可解析的段落译文，请重试")
    translations = [mapping.get(i, "") for i in range(len(segs))]
    return translations, all(translations)
