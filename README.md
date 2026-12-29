# 基于混合检索与重排序的企业知识库智能问答系统

从 PDF 和 TXT 中查制度条款、找错误码、核对跨页依据。系统把原文片段、文件版本和页码随回答返回，也可以只做检索，查看同一段文字在向量、BM25、RRF 和本地重排序中的名次。

在独立测试集的 **24 道可回答题**中，保持相同五条候选，重排使首位命中从 **17/24 提高到 22/24**。代价是 CPU 上缓存检索的中位耗时从约 1.5 ms 增至 1.07 s。四道主题相关但证据不足的问题仍全部放行。[查看实验口径与失败案例](docs/evaluation_report.md)

[无密钥体验](#quickstart) · [架构与版本管理](docs/architecture.md) · [检索与拒答](docs/retrieval.md) · [运行和 API](docs/operations.md) · [依赖许可](docs/third-party.md)

![实时问答返回年假申请条件，展开引用可核对 PDF 文件名、页码及原文](docs/images/live-answer-pdf-citation.png)

*实时服务截图。使用独立模拟企业资料，在线模型生成回答。引用编号用于核对原文。*

## 功能与界面

| 场景 | 可以核查的内容 |
| --- | --- |
| 文档管理 | 上传、内容去重、固定或递归分块、更新、重新索引、失败重试、删除与清理。新版本构建时保留旧版本可见性。 |
| 检索对比 | 一次向量召回供多组结果复用。查看编号匹配、分路排名、融合得分、重排前后变化和阶段耗时。 |
| 单轮问答 | 选择检索策略、Top-K、重排与拒答条件。查看引用、用量、降级原因及是否调用对话模型。 |
| 实验看板 | 分开查看开发集和独立测试集的检索、分块、拒答及开销。可离线回放选定的历史样本。 |

| 实时服务 · E701 的候选名次变化 | 实时服务 · 文档版本与索引状态 |
| --- | --- |
| [![重排前后的证据对比](docs/images/live-hybrid-reranking.png)](docs/images/live-hybrid-reranking.png) | [![文档与版本历史](docs/images/live-document-versions.png)](docs/images/live-document-versions.png) |
| **实时服务 · 无关问题提前拒答** | **离线回放 · 冻结候选排名** |
| [![无关问题未调用对话模型](docs/images/live-early-rejection.png)](docs/images/live-early-rejection.png) | [![历史案例的排名对照](docs/images/historical-rank-comparison.png)](docs/images/historical-rank-comparison.png) |

<a id="quickstart"></a>

## 快速启动

在项目根目录使用 **64 位 Python 3.12**。首次安装需要访问软件源。演示无需 `.env`、API 密钥、模型权重或预建数据库。

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-ui.txt -r requirements-evaluation.txt
.\.venv\Scripts\python.exe -m pip check
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\start.ps1
```

**Linux / Bash**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-ui.txt -r requirements-evaluation.txt
python -m pip check
python -m app.launcher --api-port 8000 --ui-port 8501
```

打开 [Streamlit](http://127.0.0.1:8501)，保留「模拟演示」。先在「检索策略对比」查看历史片段，再进入「知识库问答」选择「年假申请」并点「查阅」，最后在「实验评测看板」切换数据集。按 Ctrl+C 停止本次启动的服务。只看演示也可在虚拟环境中单独执行 `python -m streamlit run streamlit_app.py`。

演示读取仓库内的模拟语料和历史结果。自定义查询可使用本地关键词检索，回放不重新请求模型。实时知识库独立存储，新环境需要自行上传并索引文件。

### 开启实时问答

1. 若根目录没有 `.env`，复制 [.env.example](.env.example) 为 `.env`。填写 `ZHIPU_API_KEY` 和账户可用的 `ZHIPU_CHAT_MODEL`。请勿提交密钥。
2. 可选重排使用多语言 `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`。按[模型准备与校验](docs/operations.md#model)将三个文件放到 `models/mmarco-minilm-int8/`。服务按需加载，未提供权重时请检查降级提示。
3. 重启后切到「实时服务」，从「文档管理」上传并入库，在「知识库问答」提交问题。文档向量化、向量查询和回答生成会向外部服务发送内容并可能计费。仅使用获准处理的数据。

## 系统架构

```mermaid
flowchart LR
  U["Streamlit"] -->|实时 HTTP| A["FastAPI"]
  U -->|离线只读| P["V2 语料与历史结果"]
  A --> I["解析、分块与版本构建"]
  A --> Q["检索与问答"]
  I --> S[("SQLite 文档与版本")]
  I --> C[("ChromaDB 分块与向量")]
  Q --> S
  Q --> C
  Q --> K["进程内 BM25 与 ONNX 重排"]
  I --> E["智谱 Embedding"]
  Q --> E
  Q --> L["智谱对话模型"]
```

SQLite 负责发布状态，ChromaDB 存放向量、文本及定位信息。BM25 从可见分块按需构建，避免维护第三份持久索引。FastAPI 提供统一接口，Streamlit 同时支持在线交互和只读回放。

### 混合问答路径

```mermaid
flowchart LR
  Q["问题"] --> D["向量 Top-5"]
  Q --> B["BM25 Top-5"]
  D --> R["RRF 合并取 5"]
  B --> R
  R --> X["Cross-Encoder 取 3"]
  X --> G{"通过拒答判断？"}
  G -->|否| N["返回原因"]
  G -->|是| L["构建提示并生成"]
  L --> V["复核版本与引用编号"]
```

图示采用冻结实验配置。业务默认仍为固定 500/100、纯向量 Top-3、问答距离上限 0.65、重排关闭。BM25 保留完整编号，RRF 只组合排名，本地 ONNX 模型对问题和候选联合评分。[分数语义与回退规则](docs/retrieval.md)

## 独立测试集结果

30 份模拟企业文档，100 道 AI 生成、规则校验并经 AI 语义复核的问题，均未人工复核。70 道开发题用于选参，30 道独立测试题包含 24 道可回答、4 道证据不足、2 道无关。下表仅统计 **24 道可回答测试题，拒答过滤前**。

| 方案 | 固定分块 / 重叠 | Recall@3 | Hit@3 | MRR@3 | Hit@1 | 多证据完整 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A 原始向量 | 500/100 | 83.33% | 83.33% | 67.36% | 54.17% | 3/3 |
| B 优化向量 | 800/160 | 89.58% | 91.67% | 78.47% | 66.67% | 2/3 |
| C BM25 | 800/160 | 81.25% | 83.33% | 79.17% | 75.00% | 2/3 |
| D 混合 RRF | 800/160 | 85.42% | 87.50% | 79.17% | 70.83% | 2/3 |
| E 混合 + 重排序 | 800/160 | **93.75%** | **95.83%** | **93.75%** | **91.67%** | 2/3 |

Recall 按题平均标注证据覆盖比例，Hit 看是否命中任一证据，MRR 取首次命中名次的倒数再平均，未命中计零。多证据完整要求找齐该题全部标注证据。

- **归因**　A→B 只变分块配置。D→E 只变排序，Hit@3 从 21/24 升到 23/24，但 `cert_1` 从第 1 位退到第 2 位。A→E 同时改变分块与检索，三道多证据题中少了一道完整召回。
- **成本**　D / E 缓存检索 P50 为 1.503 / 1067.336 ms，不含在线 Embedding 和生成。512 Token 限制使 58/150 个输入对发生截断，影响 27/30 题。评测按返回的完整块匹配证据。
- **边界**　E 加 Logit −2.5 只拒绝了 2/6 道无答案题，误拒 1/24 道可回答题。主题相关的片段可能缺少作答条件，引用编号合法也无法保证回答正确。该实验未生成答案，不衡量问答准确率。

![历史实验看板，独立测试集及五组检索对照](docs/images/holdout-evaluation-dashboard.png)

数据来自[冻结参数](docs/evaluation_parameters.json)和[公开结果](ui/results.json)。实验后工程增加了客户端复用、带过滤条件的向量短返回兜底等修复，表中数字沿用冻结版本，未在当前实现重跑。见[完整实验报告](docs/evaluation_report.md)。

## API 与离线测试

服务启动后访问 [Swagger UI](http://127.0.0.1:8000/docs)。`GET /health` 检查进程存活。`POST /documents/upload` 上传，随后通过 `POST /documents/index/{filename}` 入库。`POST /rag/search` 只检索，`POST /rag/ask` 在调用对话模型前执行拒答策略。参见[请求示例、错误处理与容器启动](docs/operations.md)。

```powershell
# Windows，在项目根目录执行
.\.venv\Scripts\python.exe -B -m tests
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\start.ps1 -ApiPort 18127 -UiPort 18527 -Check
```

Linux 激活环境后执行 `python -B -m tests`。测试入口使用临时数据目录、禁用外部网络请求并隔离在线用例。[CI 配置](.github/workflows/offline-tests.yml)覆盖 Windows 和 Linux。请保留断言，不使用 `-O`。

## 代码与文档导航

| 路径 | 职责 |
| --- | --- |
| [main.py](main.py) · [app/api](app/api) · [app/schemas](app/schemas) | FastAPI 入口、路由与请求响应契约 |
| [app/services](app/services) · [app/core](app/core) | 文档与索引、检索生成、配置、资源和异常管理 |
| [streamlit_app.py](streamlit_app.py) · [ui](ui) | 演示入口、实时页面和公开回放数据 |
| [evaluation](evaluation) · [V2 数据集](evaluation/datasets/v2) | 指标、模拟语料、证据标注及历史实验执行器 |
| [tests](tests) · [start.ps1](start.ps1) | 隔离回归与 Windows 启动 |
| [架构与生命周期](docs/architecture.md) · [检索机制](docs/retrieval.md) | SQLite 表、版本切换、向量隔离、排序与拒答 |
| [实验报告](docs/evaluation_report.md) · [运行手册](docs/operations.md) · [第三方许可](docs/third-party.md) | 实验设计、复现范围、系统配置和许可边界 |

## 使用限制

面向本地单机演示，无内置用户鉴权和租户隔离，不应将接口直接暴露到公网。仅支持单轮问题和有可提取文本的 PDF / TXT，未集成 OCR。删除会撤销检索可见性，原文件仍可能保留。实验样本量小，公开数据支持回放，完整历史复算另需原始缓存及对应代码快照。
