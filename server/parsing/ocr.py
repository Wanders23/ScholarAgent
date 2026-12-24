"""扫描件 OCR：优先 Tesseract，缺失时自动降级为视觉大模型。

比赛评分点包含“扫描版 PDF 的 OCR 识别”。真实环境中 Tesseract 不一定可用，
因此这里做了三级策略：Tesseract → 视觉模型 → 明确标记失败（不伪造文本）。
"""
from __future__ import annotations

import asyncio
import logging
from functools import lru_cache

from ..config import settings
from .. import llm

log = logging.getLogger(__name__)

OCR_PROMPT = (
    "你是学术文献 OCR 引擎。请逐行识别这张论文扫描页中的全部正文文字，"
    "保持原有的段落顺序与标题层级，公式用 LaTeX 行内形式表示，不要翻译、不要总结、不要补全。"
)


def _tesseract_available() -> bool:
    try:
        import pytesseract  # type: ignore
        from PIL import Image  # noqa: F401
        if settings.tesseract_cmd:
            pytesseract.pytesseract.tesseract_cmd = settings.tesseract_cmd
        pytesseract.get_tesseract_version()
        return True
    except Exception:  # noqa: BLE001
        return False


@lru_cache(maxsize=1)
def _tesseract_ok() -> bool:
    """探测结果缓存，避免每次健康检查都拉起子进程。"""
    return _tesseract_available()


def engine_name() -> str:
    """当前真正可用的 OCR 引擎，用于启动日志与 /api/health。"""
    if not settings.ocr_enabled:
        return "已关闭"
    if _tesseract_ok():
        return "tesseract"
    if settings.vision_model or settings.llm_provider == "openai":
        return "vision:%s" % (settings.vision_model or "gpt-4o-mini")
    return "未配置（仅影响扫描件）"



async def ocr_page(page, index: int) -> tuple[str, str] | tuple[None, None]:
    """返回 (text, engine)；失败返回 (None, None)。"""
    if not settings.ocr_enabled:
        return None, None

    # 1) Tesseract（本地、快、免费）
    if _tesseract_ok():
        try:
            pix = page.get_pixmap(dpi=220)
            import pytesseract  # type: ignore
            from PIL import Image
            import io
            if settings.tesseract_cmd:
                pytesseract.pytesseract.tesseract_cmd = settings.tesseract_cmd
            img = Image.open(io.BytesIO(pix.tobytes("png")))
            text = await asyncio.to_thread(pytesseract.image_to_string, img, lang=settings.ocr_lang)
            if text.strip():
                return text, "tesseract"
        except Exception as exc:  # noqa: BLE001
            log.warning("Tesseract OCR 失败 p%d: %s", index + 1, exc)

    # 2) 视觉大模型兜底
    if settings.vision_model or settings.llm_provider == "openai":
        try:
            pix = page.get_pixmap(dpi=160)
            text = await llm.vision_extract(pix.tobytes("png"), OCR_PROMPT)
            if text:
                return text, f"vision:{settings.vision_model or 'gpt-4o-mini'}"
        except Exception as exc:  # noqa: BLE001
            log.warning("视觉 OCR 失败 p%d: %s", index + 1, exc)

    return None, None


async def ocr_document(doc, max_pages: int = 40) -> tuple[dict[int, str], str | None]:
    """对扫描件逐页 OCR；返回 {页号: 文本} 与使用的引擎。"""
    texts: dict[int, str] = {}
    engine: str | None = None
    for i in range(min(len(doc), max_pages)):
        text, eng = await ocr_page(doc[i], i)
        if text:
            texts[i] = text
            engine = engine or eng
        else:
            break
    return texts, engine
