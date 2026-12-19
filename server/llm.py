"""模型接入层：OpenAI 兼容协议统一驱动 Ollama 与云端大模型。

- 对话 / 流式 / Function Calling / 多模态 OCR 全部走同一套客户端；
- 向量化同时兼容 Ollama 原生 /api/embed 与 OpenAI /embeddings；
- 通过 LLM_PROVIDER 一键切换，业务代码不感知后端差异。
"""
from __future__ import annotations

import asyncio
import base64
import time
from typing import Any, AsyncIterator

import httpx
from openai import AsyncOpenAI

from .config import settings

_client: AsyncOpenAI | None = None
_embed_client: AsyncOpenAI | None = None
_health: tuple[float, bool, str] | None = None

EMBED_BATCH = 32


def client() -> AsyncOpenAI:
    global _client
    if _client is None:
        _client = AsyncOpenAI(
            base_url=settings.llm_base_url,
            api_key=settings.llm_api_key or "none",
            timeout=httpx.Timeout(600.0, connect=15.0),
            max_retries=1,
        )
    return _client


def embed_client() -> AsyncOpenAI:
    """向量客户端独立配置：支持“对话走 DeepSeek、向量走本地 Ollama”。"""
    global _embed_client
    if _embed_client is None:
        _embed_client = AsyncOpenAI(
            base_url=settings.embed_base_url,
            api_key=settings.embed_api_key or "none",
            timeout=httpx.Timeout(300.0, connect=10.0),
            max_retries=1,
        )
    return _embed_client


# ------------------------------------------------------------------ 对话
async def chat(
    messages: list[dict],
    *,
    temperature: float = 0.2,
    max_tokens: int | None = None,
    model: str | None = None,
) -> str:
    resp = await _retry(lambda: client().chat.completions.create(
        model=model or settings.llm_name,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
    ))
    return (resp.choices[0].message.content or "").strip()


RETRYABLE_STATUS = {429, 500, 502, 503, 504}


def _status_of(exc: Exception) -> int | None:
    status = getattr(exc, "status_code", None)
    if status is None:
        status = getattr(getattr(exc, "response", None), "status_code", None)
    try:
        return int(status) if status is not None else None
    except (TypeError, ValueError):
        return None


def _classify(exc: Exception) -> str:
    status = _status_of(exc)
    if status == 402:
        return "模型账户余额不足（402）"
    if status == 429:
        return "模型接口限流（429），请稍后重试"
    if status and status >= 500:
        return f"模型服务端错误（{status}）"
    return f"{type(exc).__name__}"


async def _retry(factory, attempts: int = 3):
    """对 402/429/5xx 做有限重试；其它异常立即抛出并给出分类信息。"""
    last: Exception | None = None
    for i in range(attempts):
        try:
            return await factory()
        except Exception as exc:  # noqa: BLE001
            last = exc
            status = _status_of(exc)
            if status == 402:
                # 余额不足重试也无意义，立即给出可读原因
                raise RuntimeError(f"{_classify(exc)}：{exc}") from exc
            if status not in RETRYABLE_STATUS or i == attempts - 1:
                raise RuntimeError(f"{_classify(exc)}：{exc}") from exc
            await asyncio.sleep(1.2 * (i + 1))
    raise RuntimeError(str(last))


async def stream_chat(
    messages: list[dict],
    *,
    temperature: float = 0.2,
    max_tokens: int | None = None,
    model: str | None = None,
) -> AsyncIterator[str]:
    """Token 级流式输出，供 SSE 接口直接透传（仅建连阶段可重试）。"""
    stream = await _retry(lambda: client().chat.completions.create(
        model=model or settings.llm_name,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
        stream=True,
    ))
    async for chunk in stream:
        if not chunk.choices:
            continue
        delta = chunk.choices[0].delta
        if delta and delta.content:
            yield delta.content


async def chat_with_tools(
    messages: list[dict],
    tools: list[dict],
    *,
    temperature: float = 0.0,
    model: str | None = None,
) -> Any:
    """Function Calling：返回原始 message 对象（可能含 tool_calls）。"""
    resp = await _retry(lambda: client().chat.completions.create(
        model=model or settings.llm_name,
        messages=messages,
        tools=tools,
        tool_choice="auto",
        temperature=temperature,
    ))
    return resp.choices[0].message


async def json_chat(system: str, user: str, *, temperature: float = 0.0) -> str:
    """要求模型输出 JSON 文本（调用方负责解析与容错）。"""
    return await chat(
        [{"role": "system", "content": system}, {"role": "user", "content": user}],
        temperature=temperature,
    )


# ------------------------------------------------------------------ 向量化
async def embed_texts(texts: list[str]) -> list[list[float]]:
    if not texts:
        return []
    out: list[list[float]] = []
    for i in range(0, len(texts), EMBED_BATCH):
        batch = [t or " " for t in texts[i:i + EMBED_BATCH]]
        out.extend(await _embed_batch(batch))
    return out


async def _embed_batch(batch: list[str]) -> list[list[float]]:
    try:
        resp = await embed_client().embeddings.create(model=settings.embed_name, input=batch)
        ordered = sorted(resp.data, key=lambda d: d.index)
        return [list(d.embedding) for d in ordered]
    except Exception:
        # Ollama 兜底：走原生 /api/embed 接口
        if settings.embed_provider != "ollama":
            raise
        url = settings.ollama_base_url.rstrip("/") + "/api/embed"
        async with httpx.AsyncClient(timeout=300) as hc:
            r = await hc.post(url, json={"model": settings.embed_name, "input": batch})
            r.raise_for_status()
            return r.json()["embeddings"]


async def embed_query(text: str) -> list[float]:
    vectors = await embed_texts([text])
    return vectors[0]


# ------------------------------------------------------------------ 视觉 OCR
async def vision_extract(image_png: bytes, prompt: str) -> str:
    """用多模态模型识别扫描页（需在 .env 配置 VISION_MODEL）。"""
    model = settings.vision_model
    if not model:
        raise RuntimeError("未配置 VISION_MODEL，无法使用视觉 OCR")
    b64 = base64.b64encode(image_png).decode()
    resp = await client().chat.completions.create(
        model=model,
        messages=[{
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
            ],
        }],
        temperature=0.0,
    )
    return (resp.choices[0].message.content or "").strip()


# ------------------------------------------------------------------ 健康检查
async def health(force: bool = False) -> dict:
    global _health
    if not force and _health and time.time() - _health[0] < 10:
        return {"ok": _health[1], "detail": _health[2], "provider": settings.llm_provider,
                "model": settings.llm_name}
    ok, detail = False, ""
    try:
        if settings.llm_provider == "ollama":
            async with httpx.AsyncClient(timeout=5) as hc:
                r = await hc.get(settings.ollama_base_url.rstrip("/") + "/api/tags")
                r.raise_for_status()
                names = [m["name"] for m in r.json().get("models", [])]
                detail = f"Ollama 在线，模型：{', '.join(names)}"
                target = settings.llm_name
                ok = any(n == target for n in names)
                if not ok:
                    detail += f"（未找到 {target}）"
        else:
            await asyncio.sleep(0)
            resp = await client().models.list()
            names = [m.id for m in resp.data]
            ok = True
            detail = f"在线，可用模型 {len(names)} 个"
    except Exception as exc:  # noqa: BLE001
        detail = f"连接失败：{type(exc).__name__}: {exc}"
    _health = (time.time(), ok, detail)
    return {"ok": ok, "detail": detail, "provider": settings.llm_provider, "model": settings.llm_name}


_embed_health: tuple[float, dict] | None = None


async def embedding_health(force: bool = False) -> dict:
    global _embed_health
    if not force and _embed_health and time.time() - _embed_health[0] < 30:
        return _embed_health[1]
    try:
        vec = await embed_texts(["health check"])
        ok = bool(vec and vec[0])
        result = {"ok": ok, "provider": settings.embed_provider, "model": settings.embed_name,
                  "detail": "向量接口可用" if ok else "向量接口返回空"}
    except Exception as exc:  # noqa: BLE001
        result = {"ok": False, "provider": settings.embed_provider, "model": settings.embed_name,
                  "detail": f"向量接口不可用：{type(exc).__name__}: {exc}"}
    _embed_health = (time.time(), result)
    return result
