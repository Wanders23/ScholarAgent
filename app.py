"""ScholarAgent 启动入口。

运行：
    python app.py                # 默认 http://localhost:8000
    uvicorn server.main:app --reload
"""
from __future__ import annotations

import socket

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


def main() -> None:
    db.init_db()
    port = settings.port
    if not _free(port):
        fallback = 8010
        while not _free(fallback) and fallback < 8030:
            fallback += 1
        print(f"[ScholarAgent] 端口 {port} 已被占用，自动切换到 {fallback}")
        port = fallback
    print(f"[ScholarAgent] 启动：http://localhost:{port}")
    uvicorn.run(
        "server.main:app",
        host=settings.host,
        port=port,
        reload=False,
        log_level="info",
    )


if __name__ == "__main__":
    main()
