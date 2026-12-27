# ScholarAgent · 意图驱动的全流程科研助手 Agent

> 第九届传智杯 AI 大模型创新应用挑战赛（智领科研·意图驱动）参赛作品  
> 面向「智领科研 · 意图驱动」赛题：从文献解析、抗幻觉问答、双语精读、自动追踪、引用图谱到学术写作的完整闭环。

---

## 评委快速入口

| 项目 | 内容 |
| --- | --- |
| **在线演示** | **http://121.43.225.249:8000** （阿里云 ECS · Docker 部署，7×24 在线，浏览器直接打开，无需登录） |
| **代码仓库** | https://github.com/Wanders23/ScholarAgent |
| **演示视频** | 提交包内 `ScholarAgent讲解视频.mp4`（5 分 35 秒） |
| **技术文档** | 提交包内 `技术文档.pdf`（14 页） |

**30 秒上手**：打开演示地址 → 顶部切到「问答」→ 输入「GPT-3 的 few-shot 和 BERT 的 fine-tuning 有什么区别？」→ 查看带 `[S#]` 页码引用的回答。
库内已备 14 篇就绪文献、1,790 分块、392 条引用，无需等待解析；云端向量接口单次调用约 20–50 秒，因此**首次健康检查与首个回答可能需要 1 分钟左右**，属正常现象，并非服务故障。
再问一句「BERT 训练集群用水冷还是风冷？」可看到无依据时的明确拒答与低置信度提示。

---

## 一、赛题评分点对照

| 赛题要求               | 本项目实现                                                    | 代码位置                                     |
| ------------------ | -------------------------------------------------------- | ---------------------------------------- |
| 多模态细粒度文档解析         | 元数据 / 标题树 / 章节 / 表格 / 参考文献 / 扫描件检测 / 三级 OCR 降级           | `server/parsing/pdf_parser.py`、`ocr.py`  |
| 语义级去重与版本管理         | SimHash 指纹 + 标题相似 + 摘要向量三重判定；v1/v7 版本差异对照与保留策略           | `server/parsing/dedup.py`                |
| 抗幻觉 RAG 与溯源        | Dense + BM25 双路召回、RRF 融合、可选 LLM 精排、`[S#]` 句级引用、数值校验      | `server/rag/`                            |
| 多文推理与演进对比          | 跨文献检索配额、对比表格提示词、图谱驱动的综述生成                                | `server/rag/`、`server/graph/analysis.py` |
| 自主工具调用与闭环          | Function Calling 工具集（检索 / arXiv / 入库 / 图谱 / 翻译）+ 规划器     | `server/agent/`                          |
| arXiv 检索 / 追踪 / 推荐 | 官方 Atom API、按语义中心推荐、开源复现性加权、反馈调权                         | `server/external/arxiv_client.py`        |
| 真实引用图谱挖掘           | 参考文献解析 → 库内标题匹配 → PageRank / 介数 / 社区 / 时间线               | `server/graph/`                          |
| Future Work 去重     | 未来方向抽取 → 语义聚类去重 → 比对后续论文判定是否已解决                          | `server/graph/analysis.py`               |
| 学术写作 Copilot       | 仅允许库内真实引用的论文框架、Mermaid / Graphviz / TikZ / Matplotlib 脚本 | `server/writing/copilot.py`              |
| CSV 数据可视化          | 自动类型推断 → ECharts 交互图 → 学术图注 → 可复现脚本                      | `server/writing/copilot.py`              |
| 前后端解耦 + 流式渲染       | FastAPI（REST + SSE） + 自研 Web 前端，全部生成过程 Token 级流式         | `server/main.py`、`web/`                  |
| 工程规范               | 分层模块、类型标注、SQLite 持久化、Docker、`.env`、冒烟测试                  | 全仓库                                      |

---

## 二、系统架构

```mermaid
flowchart LR
  U[浏览器 · 自研 Web 前端] -->|REST / SSE| API[FastAPI 接口层]
  API --> AG[Agent 规划器]
  API --> LIB[文献入库服务]
  API --> GR[引用图谱分析]
  API --> WR[写作 / 可视化 Copilot]
  AG --> T[工具集 Function Calling]
  T --> RAG
  LIB --> P[PDF 细粒度解析 + OCR]
  LIB --> D[语义去重 / 版本策略]
  LIB --> IDX[Chroma 向量库 + BM25]
  RAG --> IDX
  RAG --> LLM[OpenAI 兼容模型层]
  GR --> LLM
  WR --> LLM
  IDX --> DB[(SQLite 元数据 / 分块 / 引用)]
  API --> DB
  LLM --> O[Ollama 本地]
  LLM --> C[DeepSeek 等云端]
```

**分层原则**：解析、检索、图谱、写作四个领域层不直接依赖 Web 框架；模型访问统一收敛到 `server/llm.py`，通过 `.env` 切换 Ollama / 任意 OpenAI 兼容接口，业务代码零改动。

---

## 三、核心设计

### 1. Agent：规划（非流式）+ 终答（流式）两段式

- 规划阶段使用原生 Function Calling，模型自主决定是否调用 `search_library`、`arxiv_search`、`arxiv_add`、`citation_graph`、`translate`；
- 每次工具调用都通过 SSE 推送 `thinking / tool_call / tool_result` 事件，前端渲染可展开的“思考链”；
- 终答阶段复用同一上下文做 Token 流式输出，并挂载与普通 RAG 一致的引用与数值校验；
- 模型不支持工具调用时自动降级为标准抗幻觉 RAG，保证可用性。

### 2. 抗幻觉：检索融合 + 双重校验

```
问题 ─┬─ 中文问题改写为英文检索语句（跨语言召回，失败自动降级）
      ├─ Dense(Chroma, cosine) ─┐
      └─ Sparse(BM25, 中英分词) ─┴─ RRF 融合 ─ 单篇配额 ─ [可选 LLM 精排] ─ Top-K
```

- 回答只允许使用 `[S#]` 片段，越界引用会被标记；
- 数字校验：回答中未在原文出现的数值会触发告警，避免“看起来很合理”的虚构指标；
- 置信度由检索相似度、引用覆盖率与融合分共同给出；
- 中文提问检索英文文献时，多路召回显著优于单路：中文问题先改写为英文检索语句，与原问题一起做向量 + BM25 多路召回再 RRF 融合，召回的片段从摘要/参考文献页转为方法、实验等正文小节，回答由「无法找到依据」变为可溯源结论（量化差异见下方评测）。

### 3. 真实引用图谱，而不是“假连线”

1. 解析每篇 PDF 的 References 区，抽取条目、标题、年份、arXiv 号；
2. 与库内论文按 arXiv 编号 → 标题包含 → 模糊相似度三级匹配；
3. 以 `citing → cited` 建图，计算 PageRank（基石论文）、介数中心性（桥梁）、贪心模块度社区、年份时间线；
4. 库内论文引用到、但尚未入库的文献，作为灰色外部节点展开（按被引次数合并，最多 40 个），点击可一键 arXiv 入库，小库也能看清领域公因子；
5. 库内无互引时，退化为“摘要向量语义亲缘”虚线边，并在图例中明确标注，绝不伪装成引用。

### 4. 语义去重与版本演进

- SimHash 64 位正文指纹 + 标题相似度 + 摘要向量余弦，阈值分级为“重复 / 版本 / 相关”；
- 同一 arXiv 论文的不同版本自动识别先后，给出「保留新版 / 保留原版 / 都保留」策略；
- 提供结构化版本差异（页数、章节增删、摘要相似度、参考文献增量）与 AI 修订解读。

### 5. 扫描件与长文档

- 按“平均每页字符数”识别扫描件；OCR 采用 Tesseract → 视觉大模型 → 明确失败标记三级策略，绝不伪造文本；
- 500+ 页长文档：解析与向量化在后台任务执行，前端轮询状态；表格抽取在超长文档自动限量，避免卡死；
- 阅读器只渲染当前页；对照阅读把每页按版面文本块切段，左英右中逐段成行对齐，滚动到可视区才懒加载翻译，天然同频且控制内存与首屏时间。

### 6. 双向无损跳转

- PDF.js 文本层中识别 `[n]` 引用标记并高亮，点击即定位右侧 References 条目；
- 点击 References 条目，反查正文中首次出现位置并跳页闪烁标记；
- 目录、页码、缩放、适宽、划词翻译与整页翻译均在同一阅读上下文中完成。

---

## 四、快速开始

### 1. 环境

- **Python 3.11+，实测 3.13.15**（3.12 亦可；Windows / macOS / Linux 通用）
- 本地模型：Ollama，至少准备对话模型与向量模型
- 扫描件 OCR：`pip install -r requirements.txt` 已含 pytesseract；系统需装 Tesseract（Docker 镜像已内置 eng + chi_sim 语言包），未装时自动降级为视觉模型

```bash
ollama pull qwen2.5:7b
ollama pull nomic-embed-text
# 可选：未装 Tesseract 时的视觉 OCR 兜底
ollama pull qwen2.5vl:7b
```

### 2. 安装与启动

```bash
cd Agent
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
copy .env.example .env        # Windows
# cp .env.example .env        # macOS / Linux

python app.py                 # http://localhost:8000
```

> 若 8000 端口已被其他程序占用，启动时会自动切换到 8010 并打印实际地址；也可显式设置 `PORT`。  
> 生产部署建议：`uvicorn server.main:app --host 0.0.0.0 --port 8000`。

### 3. 切换到云端模型（公网演示推荐）

编辑 `.env`：

```ini
LLM_PROVIDER=openai
OPENAI_BASE_URL=https://api.deepseek.com/v1
OPENAI_MODEL=deepseek-chat
DEEPSEEK_API_KEY=sk-你的密钥

# DeepSeek 没有 Embedding 接口，向量仍用本地 Ollama
EMBED_PROVIDER=ollama
EMBED_MODEL=nomic-embed-text
```

DeepSeek / 通义 / vLLM / OneAPI 等任何 OpenAI 兼容服务均可，重启即生效。  
密钥变量名优先读 `DEEPSEEK_API_KEY`，其次 `OPENAI_API_KEY`（避免系统里其他工具残留的 `OPENAI_API_KEY` 覆盖本项目配置）。  
注意：切换向量模型会使用新的 Chroma 集合，需对已有文献「重建索引」。

---

## 五、Docker 部署

```bash
# 仅应用（模型用宿主机 Ollama）
docker build -t scholar-agent .
docker run -p 8000:8000 --env-file .env -v %cd%/data:/app/data scholar-agent

# 应用 + Ollama 一键编排
docker compose up -d --build
docker exec -it scholar-ollama ollama pull qwen2.5:7b
docker exec -it scholar-ollama ollama pull nomic-embed-text
```

`docker-compose.yml` 会把 `OLLAMA_BASE_URL` 指向容器内的 `ollama` 服务；若 `.env` 中显式写了该变量，会覆盖 compose 的设置，请按需删除。

### 公网服务器部署（在线演示）

面向评委的公网演示使用 `docker-compose.prod.yml`：对话走云端 API，Ollama 只在容器网络内提供 Embedding，不对外暴露端口；`data/` 挂载宿主机，镜像重建不丢文献库与向量索引。

```bash
# 1. 安装 Docker（Ubuntu 22.04 / 2 核 4G 起；已安装可跳过）
curl -fsSL https://get.docker.com | sh

# 2. 上传代码，并连同 data/ 一起上传（内含已建好的文献库与向量索引，无需重建）

# 3. 配置密钥：LLM_PROVIDER=openai、EMBED_PROVIDER=ollama，填入 DEEPSEEK_API_KEY
cp .env.example .env && vi .env

# 4. 一键部署：构建 → 拉取向量模型 → 健康检查 → 回显访问地址
bash deploy/deploy.sh
```

部署完成后访问 `http://<公网IP>:8000`。云厂商安全组需放行 TCP 8000；域名未备案时不能用 80/443，直接用「IP + 端口」访问即可。

---

## 六、配置项（`.env`）

| 变量                   | 说明                                        | 默认                            |
| -------------------- | ----------------------------------------- | ----------------------------- |
| `LLM_PROVIDER`       | 对话后端：`ollama` / `openai`（任意 OpenAI 兼容接口）  | `ollama`                      |
| `EMBED_PROVIDER`     | 向量后端：可与对话后端不同（DeepSeek 无向量接口，建议 `ollama`） | `ollama`                      |
| `LLM_MODEL`          | 本地对话模型                                    | `qwen2.5:7b`                  |
| `EMBED_MODEL`        | 本地向量模型                                    | `nomic-embed-text`            |
| `OPENAI_BASE_URL`    | 云端兼容接口地址                                  | `https://api.deepseek.com/v1` |
| `OPENAI_MODEL`       | 云端对话模型                                    | `deepseek-chat`               |
| `DEEPSEEK_API_KEY`   | DeepSeek 密钥（优先于 `OPENAI_API_KEY`）         | 空                             |
| `OPENAI_API_KEY`     | 其他 OpenAI 兼容服务的通用密钥                       | 空                             |
| `OPENAI_EMBED_MODEL` | 仅 `EMBED_PROVIDER=openai` 时使用             | `text-embedding-3-small`      |
| `TOP_K`              | 检索片段数                                     | `6`                           |
| `RERANK`             | `off` / `llm` 精排                          | `off`                         |
| `MAX_AGENT_STEPS`    | Agent 最大工具轮数                              | `4`                           |
| `OCR_ENABLED`        | 扫描件 OCR 开关                                | `true`                        |
| `VISION_MODEL`       | 视觉 OCR 模型                                 | 空                             |
| `ARXIV_API_URL`      | arXiv API                                 | 官方地址                          |

完整模板见 [.env.example](.env.example)。任何密钥都不写入代码或仓库。

---

## 七、接口一览

| 方法     | 路径                                      | 说明                                |
| ------ | --------------------------------------- | --------------------------------- |
| GET    | `/api/health`                           | 模型 / 索引 / 文献库健康状态                 |
| GET    | `/api/config`                           | 前端可读的非敏感配置                        |
| GET    | `/api/papers`                           | 文献列表与库统计                          |
| POST   | `/api/library/upload`                   | 批量上传 PDF，后台解析入库                   |
| GET    | `/api/papers/{id}`                      | 详情（目录 / 章节 / 表格 / 引用 / 去重结论）      |
| GET    | `/api/papers/{id}/refs`                 | 参考文献条目                            |
| DELETE | `/api/papers/{id}`                      | 删除文献并清理索引                         |
| POST   | `/api/papers/{id}/reindex`              | 重建索引                              |
| POST   | `/api/papers/{id}/resolve`              | 确认版本冲突处理策略                        |
| GET    | `/api/papers/{id}/file`                 | 原始 PDF（供 PDF.js）                  |
| GET    | `/api/papers/{id}/pages/{n}.png`        | 页面渲染                              |
| GET    | `/api/papers/{id}/page-text`            | 单页文本层                             |
| GET    | `/api/papers/{id}/diff/{other}`         | 版本差异                              |
| POST   | `/api/papers/{id}/diff/{other}/summary` | AI 解读版本修订（SSE）                    |
| POST   | `/api/rag/search`                       | 仅检索，不生成答案                         |
| POST   | `/api/rag/answer`                       | 抗幻觉问答（SSE）                        |
| POST   | `/api/agent/stream`                     | Agent 规划与工具调用（SSE）                |
| POST   | `/api/translate/stream`                 | 划词 / 段落翻译（SSE）                    |
| POST   | `/api/translate/page`                   | 整页翻译（带缓存）                         |
| POST   | `/api/translate/aligned`                | 段落级双语对照（SSE，逐段对齐）                 |
| GET    | `/api/experiments/compare`              | 跨论文实验设置对比表（单元格含页码与原文证据）           |
| POST   | `/api/experiments/extract`              | 定向取证抽取实验设置（SSE，可强制重抽）             |
| GET    | `/api/graph`                            | 引用图谱指标                            |
| POST   | `/api/graph/survey`                     | 领域综述（SSE）                         |
| POST   | `/api/graph/future`                     | Future Work 去重挖掘（SSE）             |
| POST   | `/api/writing/outline`                  | 论文框架（SSE）                         |
| POST   | `/api/writing/draft`                    | 完整草稿（SSE，仅本地引用 + 逐条校验）            |
| POST   | `/api/writing/export`                   | 导出 Word / Markdown / LaTeX        |
| POST   | `/api/writing/diagram`                  | Mermaid / DOT / TikZ / Matplotlib |
| POST   | `/api/viz/upload`                       | CSV 解析                            |
| POST   | `/api/viz/chart`                        | 生成 ECharts 配置与复现脚本                |
| POST   | `/api/viz/caption`                      | 学术图注                              |
| POST   | `/api/arxiv/search`                     | arXiv 检索                          |
| GET    | `/api/arxiv/latest`                     | 分类最新论文                            |
| GET    | `/api/arxiv/recommend`                  | 个性化推荐                             |
| POST   | `/api/arxiv/ingest`                     | 下载并入库                             |
| POST   | `/api/feedback`                         | 推荐反馈调权                            |

---

## 八、测试

```bash
python tests/test_pipeline.py
```

离线覆盖：PDF 结构与参考文献抽取、版面分块与参考文献区剥离、SimHash/版本判重、BM25 与 RRF 融合、上下文截断一致性、多引用越界清理、拒答与数值校验、扫描件不建占位块、实验抽取容错、翻译段清洗、Word/LaTeX 导出、上传限制、Future Work 页码。无需模型与网络，33 项断言全部通过。

**量化评测**（需要对话模型与 Ollama）：

```bash
python eval/build_dataset.py            # 生成 80 题：单篇细节25/跨文档15/版本5/实验设置10/拒答15/中问英10
python eval/run_eval.py --mode all --report
python eval/run_eval.py --mode ours --ablation --ablation-limit 40
```

指标：答案准确率、引用命中率、幻觉率、拒答准确率、Recall@5、MRR、TTFT、平均耗时、Token 与成本估算；报告写入 [eval/report.md](eval/report.md)，含三方案对比与消融实验表。

当前结果（80 题，同一模型 deepseek-chat）：

| 方案        | 准确率       | 引用命中率     | 幻觉率   | 拒答准确率     | Recall@5  | MRR       |
| --------- | --------- | --------- | ----- | --------- | --------- | --------- |
| 纯 LLM 无检索 | 0.588     | -         | 无法核验  | 0.812     | 0.000     | 0.000     |
| 单路向量 RAG  | 0.375     | 0.732     | 0.062 | 0.438     | 0.800     | 0.686     |
| 本系统       | **0.713** | **0.928** | 0.100 | **0.850** | **0.812** | **0.812** |

说明：本系统准确率是单路向量的 1.9 倍，引用命中率从 0.732 升到 0.928，无依据题 15/15 全部拒答（整体拒答准确率 0.850，单路向量仅 0.438）。幻觉率 0.100 高于单路向量，主要来自「版本差异」题：答案里的页数取自库内版本元数据而非正文片段，剔除这 5 题后为 0.047。短板是跨文档对比（0.333）：证据两篇都召回（引用命中 1.000），但生成端常只据一篇下结论。指标为启发式自动评估，结论需结合人工抽检。

联调建议：

1. `curl http://localhost:8000/api/health` 确认模型与索引在线；
2. 上传同一论文的 v1 / v7 两个版本，观察去重策略与差异对照；
3. 提问 “训练使用了多少块 GPU？型号是什么？”，检查 `[S#]` 溯源与数值校验徽章；
4. 打开图谱，生成综述并挖掘 Future Work；
5. 用任意 CSV（如 `epoch,accuracy,loss`）生成图表与图注。

---

## 九、目录结构

```
Agent/
├── app.py                     # 启动入口
├── server/
│   ├── main.py                # FastAPI 路由（REST + SSE）
│   ├── config.py              # .env 配置与双模型后端解析
│   ├── llm.py                 # 对话 / 流式 / 向量 / 视觉 OCR
│   ├── db.py                  # SQLite 持久层
│   ├── library.py             # 入库编排与版本策略
│   ├── sse.py                 # SSE 封装
│   ├── parsing/               # PDF 解析、OCR、语义去重
│   ├── rag/                   # 分块、双索引、融合检索、抗幻觉
│   ├── agent/                 # 工具集与规划器
│   ├── graph/                 # 引用抽取与图论分析
│   ├── writing/               # 框架 / 图表脚本 / CSV 可视化
│   └── external/              # arXiv 检索、下载、推荐
├── web/                       # 自研前端（HTML/CSS/JS + 本地 vendor）
├── tests/test_pipeline.py     # 离线冒烟测试（33 项）
├── eval/                      # 80 题评测集、三方案对比与消融实验
│   ├── build_dataset.py       # 人工对照原文出题 + 关键词自检
│   ├── run_eval.py            # 指标计算与报告生成
│   └── report.md              # 评测报告
├── data/                      # 运行时数据（gitignore）
├── requirements.txt
├── Dockerfile / docker-compose.yml
└── .env.example
```

---


## 十、从省赛版本到国赛版本

| 维度    | 省赛版本（v1）             | 国赛版本（v2）                                  |
| ----- | -------------------- | ----------------------------------------- |
| 形态    | 单文件 267 行 Streamlit  | FastAPI + 自研 Web，前后端解耦                    |
| Agent | 单次 LLM 调用            | 规划器 + 6 个 Function Calling 工具 + 思考链可视化    |
| 检索    | 仅 Chroma Top-K       | Dense + BM25 + RRF + 可选精排 + 单篇配额          |
| 图谱    | 全连接后算 PageRank（伪引用）  | 解析真实 References 并匹配库内论文                   |
| 去重    | 无                    | SimHash + 向量 + 版本差异                       |
| 解析    | 仅纯文本                 | 标题树 / 表格 / 参考文献 / 扫描件 / OCR 降级            |
| 翻译    | 无联动                  | 整页 + 划词 + 段落级同频对照 + 引用双向跳转                |
| 写作    | 无                    | 零编造引用框架 + 四种架构图脚本                         |
| 数据    | 无                    | CSV → 交互图 → 图注 → 复现脚本                     |
| 工程    | 无 Docker / 无测试 / 无模块 | Docker、`.env`、SSE 协议、33 项冒烟测试、80 题量化评测与消融 |

---

## 十一、已知限制

- 公式以 PDF 原生渲染与 OCR 文本保留，未做 LaTeX 结构化还原；
- 表格抽取基于 PyMuPDF 版面检测，超长文档仅扫描前 30 页；
- 标题 / 作者启发式抽取对特殊排版（双栏、竖排）可能需要人工校正；
- 扫描件 OCR 需要本机 Tesseract 或配置 `VISION_MODEL`，未配置时会明确标注而不是伪造正文；
- 引用图谱的完整性取决于 PDF 参考文献区可解析程度，未匹配条目会保留原始文本供人工确认；
- 分块按版面文本块（段落）切分，双栏重排、页眉页脚/参考文献区剥离，每块保留 bbox 物理锚点；检索命中时自动合并相邻块作为上下文，定长硬切的问题已消除。
- 评测集对照 arXiv 原文人工编写，准确率/幻觉率等为启发式自动指标，最终结论仍需人工抽检；纯 LLM 模式无证据上下文，其幻觉率不可自动核验。

---

## 十二、演示与提交材料

按大赛官网「作品提交要求」逐项对照：

| 官网要求                        | 本作品对应材料                                                                                              |
| --------------------------- | ---------------------------------------------------------------------------------------------------- |
| 技术文档（PDF，≤30 页）             | [技术文档.pdf](技术文档.pdf)：项目概述 / 需求分析 / 系统架构设计 / AI 技术方案 / 核心功能实现 / 创新点说明 / 测试与部署 / 总结与展望（源文件 `作品说明书.md`） |
| README（项目介绍、技术架构、安装运行、团队信息） | 本文件，团队信息见第十三节                                                                                        |
| 环境配置（环境变量模板 + 依赖清单）         | [.env.example](.env.example)、[requirements.txt](requirements.txt)                                    |
| 代码规范与完整工程                   | `server/`、`web/`、`app.py`，分层模块 + 类型标注 + 注释                                                           |
| 可复现部署（Docker）               | `Dockerfile` / `docker-compose.yml`，见第五节                                                             |
| 演示视频（MP4，5–8 分钟，≥1080p）     | [视频演示脚本.md](视频演示脚本.md)：8 段分镜（含数据模块）、逐字讲解词、字幕与兜底方案                          |
| 在线演示地址                      | **http://121.43.225.249:8000** （阿里云 ECS · Ubuntu 22.04 · Docker 部署，7×24 在线，无需登录；也可本地 `python app.py` 复现） |
| 测试与评测证据                     | `python tests/test_pipeline.py`（33/33）、`eval/report.md`（80 题三方案 + 6 组消融）                             |

演示前建议清空 `data/` 中除 `.gitkeep` 外的运行数据，保证从文献库为空的初始状态开始演示。

---

## 十三、团队信息

| 项目   | 内容                                                |
| ---- | ------------------------------------------------- |
| 参赛事项 | 第九届传智杯 AI 大模型创新应用挑战赛（智领科研·意图驱动）             |
| 参赛形式 | 个人赛                                               |
| 参赛者  | 王晨伊                                               |
| 作品形态 | 本地可运行的 Web 应用（FastAPI + 自研前端），支持 Ollama 离线与云端模型切换 |



>
