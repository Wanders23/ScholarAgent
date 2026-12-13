"""轻量文本工具：分词、SimHash 指纹、相似度。无第三方 NLP 依赖，中英文通用。"""
from __future__ import annotations

import re
from difflib import SequenceMatcher

import mmh3

WORD_RE = re.compile(r"[a-z0-9]+(?:[-_.][a-z0-9]+)*")
CJK_RE = re.compile(r"[\u4e00-\u9fff]")
WS_RE = re.compile(r"\s+")


def normalize(text: str) -> str:
    return WS_RE.sub(" ", (text or "").lower()).strip()


def tokenize(text: str) -> list[str]:
    """英文按词（做轻量复数归一）、中文按字与二元组切分，兼顾 BM25 与指纹稳定性。"""
    low = (text or "").lower()
    tokens: list[str] = []
    for w in WORD_RE.findall(low):
        if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
            w = w[:-1]
        tokens.append(w)
    cjk = CJK_RE.findall(low)
    if cjk:
        tokens.extend("".join(pair) for pair in zip(cjk, cjk[1:]))
        tokens.extend(cjk)
    return tokens


def shingles(text: str, k: int = 5) -> set[str]:
    words = normalize(text).split()
    if len(words) <= k:
        return {" ".join(words)} if words else set()
    return {" ".join(words[i:i + k]) for i in range(len(words) - k + 1)}


def simhash64(text: str) -> str:
    tokens = tokenize(text)
    if not tokens:
        return "0" * 16
    freq: dict[str, int] = {}
    for t in tokens:
        freq[t] = freq.get(t, 0) + 1
    vector = [0] * 64
    for tok, weight in freq.items():
        h = mmh3.hash64(tok, signed=False)[0]
        for i in range(64):
            vector[i] += weight if (h >> i) & 1 else -weight
    value = 0
    for i in range(64):
        if vector[i] > 0:
            value |= 1 << i
    return f"{value:016x}"


def hamming(a: str, b: str) -> int:
    try:
        return bin(int(a, 16) ^ int(b, 16)).count("1")
    except (TypeError, ValueError):
        return 64


def fingerprint_similarity(a: str, b: str) -> float:
    return 1.0 - hamming(a, b) / 64.0


def title_similarity(a: str, b: str) -> float:
    return SequenceMatcher(None, normalize(a), normalize(b)).ratio()


def jaccard(a: str, b: str, k: int = 5) -> float:
    sa, sb = shingles(a, k), shingles(b, k)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def cosine(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = sum(x * x for x in a) ** 0.5
    nb = sum(y * y for y in b) ** 0.5
    return dot / (na * nb + 1e-9)


def snippet(text: str, n: int = 160) -> str:
    clean = WS_RE.sub(" ", text or "").strip()
    return clean[:n] + ("…" if len(clean) > n else "")
