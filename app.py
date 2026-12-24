"""ScholarAgent 启动入口。

运行：
    python app.py                # 默认 http://localhost:8000
    uvicorn server.main:app --reload
"""
from __future__ import annotations

import os
import socket
import urllib.request

import uvicorn

from server import db
from server.config import settings


def _free(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind(("127.0.0.1", port))
            return True
        except OSError:
            return False


def _lan_ip() -> str:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            return s.getsockname()[0]
    except OSError:
        return ""


def _preflight() -> None:
    data = settings.data_path
    print(f"[ScholarAgent] 数据目录：{data}")
    print(f"[ScholarAgent] 数据库：{data / 'scholar.db'}")
    print(f"[ScholarAgent] 对话模型：{settings.llm_provider}/{settings.llm_name}｜"
          f"向量：{settings.embed_provider}/{settings.embed_name}")
    if not os.access(data.parent, os.W_OK):
        print("[ScholarAgent][警告] 数据目录父级不可写，请检查权限或 DATA_DIR")
    key = settings.openai_api_key or settings.deepseek_api_key
    if settings.llm_provider == "openai" and not key:
        print("[ScholarAgent][警告] 未检测到 API Key，问答会降级为抽取式兜底")
    if settings.embed_provider == "ollama":
        url = settings.ollama_base_url.rstrip("/") + "/api/tags"
        try:
            with urllib.request.urlopen(url, timeout=2) as r:
                if r.status != 200:
                    print(f"[ScholarAgent][警告] Ollama 返回 {r.status}")
        except Exception as exc:  # noqa: BLE001
            print(f"[ScholarAgent][警告] Ollama 不可达（{type(exc).__name__}），"
                  "请先启动 ollama serve")
    if settings.ocr_enabled:
        from server.parsing.ocr import engine_name

        print(f"[ScholarAgent] OCR 引擎：{engine_name()}")


def main() -> None:
    db.init_db()
    _preflight()
    port = settings.port
    if not _free(port):
        fallback = 8010
        while not _free(fallback) and fallback < 8030:
            fallback += 1
        print(f"[ScholarAgent] 端口 {port} 已被占用，自动切换到 {fallback}")
        port = fallback
    print(f"[ScholarAgent] 启动：http://localhost:{port}")
    if settings.host == "0.0.0.0":
        ip = _lan_ip()
        if ip:
            print(f"[ScholarAgent] 局域网访问：http://{ip}:{port}")
    uvicorn.run(
        "server.main:app",
        host=settings.host,
        port=port,
        reload=False,
        log_level="info",
    )


if __name__ == "__main__":
    main()
