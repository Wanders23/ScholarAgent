#!/usr/bin/env bash
# ScholarAgent 公网部署脚本（在服务器上、仓库根目录执行：bash deploy/deploy.sh）
# 幂等：可反复执行，仅重建变更的部分。
set -euo pipefail

APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$APP_DIR"

say() { printf '\033[1;36m[deploy]\033[0m %s\n' "$*"; }
fail() { printf '\033[1;31m[deploy]\033[0m %s\n' "$*" >&2; exit 1; }

COMPOSE="docker compose -f docker-compose.prod.yml"

[[ -f .env ]] || fail "缺少 .env：请先 cp .env.example .env 并填写 DEEPSEEK_API_KEY"
command -v docker >/dev/null 2>&1 || fail "未安装 Docker：curl -fsSL https://get.docker.com | sh"
docker compose version >/dev/null 2>&1 || fail "缺少 docker compose 插件"

EMBED_MODEL="$(grep -E '^EMBED_MODEL=' .env 2>/dev/null | head -n1 | cut -d= -f2 | tr -d '\r' || true)"
EMBED_MODEL="${EMBED_MODEL:-nomic-embed-text}"

say "构建镜像并启动容器"
$COMPOSE up -d --build

say "等待 Ollama 就绪"
for _ in $(seq 1 60); do
    if $COMPOSE ps ollama 2>/dev/null | grep -q healthy; then break; fi
    sleep 2
done

say "拉取向量模型 ${EMBED_MODEL}（约 274MB，仅首次需要）"
$COMPOSE exec -T ollama ollama pull "${EMBED_MODEL}"

say "等待应用通过健康检查"
ok=0
for _ in $(seq 1 60); do
    if $COMPOSE exec -T app python -c "import urllib.request,sys;sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/api/config',timeout=3).status==200 else 1)" >/dev/null 2>&1; then
        ok=1
        break
    fi
    sleep 3
done
[[ $ok -eq 1 ]] || { $COMPOSE logs --tail 60 app; fail "应用未通过健康检查，见上方日志"; }

PUBLIC_IP="$(curl -s --max-time 5 https://api.ipify.org || true)"
[[ -n "${PUBLIC_IP}" ]] || PUBLIC_IP="<服务器公网IP>"

say "部署完成：http://${PUBLIC_IP}:8000"
say "若外部打不开，请确认云厂商安全组已放行 TCP 8000 与系统防火墙："
say "  ufw allow 8000/tcp    # 或 firewall-cmd --add-port=8000/tcp --permanent && firewall-cmd --reload"
$COMPOSE ps
