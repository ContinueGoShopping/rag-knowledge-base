# 运行与 API 手册

[快速启动](../README.md#quickstart) · [架构与数据](architecture.md) · [检索参数](retrieval.md) · [许可说明](third-party.md)

## 安装与进程

从项目根目录使用 64 位 Python 3.12。`requirements.txt` 提供后端依赖，`requirements-ui.txt` 在此基础上增加 Streamlit，`requirements-evaluation.txt` 增加 openpyxl。完整回归安装后两份。直接依赖已固定版本，间接依赖由 pip 解析。

Windows 的 `start.ps1` 默认检查根目录 `.venv`，也可传 `-Venv` 指定环境目录。启动器核对两个运行依赖文件中的版本与端口占用，识别并复用同一工程的兼容服务。`-Check` 会在健康检查后关闭本次创建的进程。端口冲突时使用 `-ApiPort 18127 -UiPort 18527`。Linux 可执行 `python -m app.launcher --api-port 18127 --ui-port 18527 --check`。

也可在两个激活相同虚拟环境的终端分开启动。Windows 可以将 `python` 替换为 `.\.venv\Scripts\python.exe`。

```bash
python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

```bash
python -m streamlit run streamlit_app.py --server.address 127.0.0.1 --server.port 8501
```

访问 [界面](http://127.0.0.1:8501)、[接口文档](http://127.0.0.1:8000/docs) 或 [OpenAPI JSON](http://127.0.0.1:8000/openapi.json)。`GET /health` 正常应返回 `{"status":"ok"}`。该接口仅验证进程可用。Streamlit 健康路径为 `/_stcore/health`。

## 配置

后端优先使用进程环境变量，其次读取项目根目录的 `.env`。配置变更后重启相关服务。[模板](../.env.example)中不含凭据。不要将真实密钥写进代码、截图或请求示例。

| 变量 | 示例或默认 | 用途 |
| --- | --- | --- |
| `ZHIPU_API_KEY` | 留空 | 实时向量化和生成所需，仅交给后端 |
| `ZHIPU_CHAT_MODEL` | 模板示例 `glm-5.3-flash` | 使用账户可用的模型名。后端直接运行时未设置会阻止生成 |
| `RAG_MAX_DISTANCE` | `0.65` | 纯向量问答逐块距离上限 |
| `RAG_MODEL_TIMEOUT` | `90` | SDK 单项超时秒数，连接超时最多 8 秒 |
| `RAG_MODEL_RETRIES` | `0` | 允许 0–3 次重试，重试可能产生额外调用 |
| `RAG_DATA_DIR` | `data` | 上传文件、SQLite 和 Chroma 存储根，建议为不同实例指定独立目录 |
| `RAG_RERANK_MODEL_DIR` | `models/mmarco-minilm-int8` | 本地重排模型目录 |
| `RAG_API_URL` | `http://127.0.0.1:8000` | 独立启动的 Streamlit 访问后端所用地址。联合启动使用指定的本地端口 |

相对文件路径以项目根目录解析。模拟模式可在完全没有配置文件的环境中使用。实时上传会写磁盘。首次索引将文档片段送往 Embedding 服务，向量查询会发送问题，放行后还会把问题和候选资料提交给对话服务。

<a id="model"></a>

## 准备可选的本地重排模型

1. 核对 [模型卡与许可](https://huggingface.co/cross-encoder/mmarco-mMiniLMv2-L12-H384-v1) 和本机 CPU 对 AVX2 的支持。实验使用 ONNX Runtime CPU，4 个算子内线程，每批 5 对。
2. 从[指定修订的文件列表](https://huggingface.co/cross-encoder/mmarco-mMiniLMv2-L12-H384-v1/tree/1427fd652930e4ba29e8149678df786c240d8825)获取 `config.json`、`tokenizer.json`、`onnx/model_quint8_avx2.onnx`。把三个文件平放在同一模型目录，去掉中间的 `onnx/` 层。仓库不分发权重，服务也不自动下载。
3. 以下命令在根目录检查默认路径中的文件，逐一与[冻结参数](evaluation_parameters.json)的 SHA-256 比较。自定义路径时修改命令中的目录。

```bash
python -c "import hashlib,json,pathlib; p=pathlib.Path; h=json.loads(p('docs/evaluation_parameters.json').read_bytes())['fixed_parameters']['reranker']['hashes']; print({n: hashlib.sha256((p('models/mmarco-minilm-int8')/n).read_bytes()).hexdigest()==s for n,s in h.items()})"
```

三项均为 `True` 才与实验文件一致。实际查询应检查 `rerank_status`。权重缺失、格式错误或推理失败可能导致回退，详见[拒答策略](retrieval.md)。

<a id="api"></a>

## HTTP API

### 文档

| 方法与路径 | 输入与效果 |
| --- | --- |
| `POST /documents/upload` | multipart 字段 `file`，PDF 或 UTF-8 TXT，最大 10 MiB。关注 `filename`、`saved_filename`、`document_id`、`version_id`、`deduplicated` |
| `POST /documents/parse/{filename}` | 使用上传返回的 `saved_filename`，预览前 5000 字符 |
| `POST /documents/process/{filename}` | 预览前 10 块及总数，支持分块参数 |
| `POST /documents/index/{filename}` | 构建索引，支持分块参数。`reused=true` 时本次 `stored_count=0` |
| `GET /documents`、`GET /documents/{document_id}` | 列表、详情与版本历史，可加 `?include_deleted=true` |
| `PUT /documents/{document_id}` | multipart 上传新 `file` 并索引，保留文档 ID，支持分块参数 |
| `POST /documents/{document_id}/reindex` | 以指定分块参数重新构建，相同内容和配置可能复用 |
| `POST /documents/{document_id}/retry` | 使用失败版本的配置重试 |
| `DELETE /documents/{document_id}` | 撤销可见性并尝试清理向量，保留历史元数据及文件 |
| `POST /documents/{document_id}/cleanup` | 重试未完成的索引清理 |

分块参数放在 URL 查询串，默认 `?strategy=fixed&chunk_size=500&overlap=100`。可改用 `strategy=recursive`，`chunk_size` 为 1–4096，`0 ≤ overlap < chunk_size`。下例仅上传和预览，不执行向量化。请在独立数据目录运行，示例会登记一份文件。

```python
from pathlib import Path
import httpx

with httpx.Client(base_url="http://127.0.0.1:8000", trust_env=False) as api:
    sample = Path("evaluation/datasets/v2/corpus/leave.txt")
    upload = api.post("/documents/upload", files={"file": (sample.name, sample.read_bytes(), "text/plain")})
    upload.raise_for_status()
    saved = upload.json()["saved_filename"]
    params = {"strategy": "fixed", "chunk_size": 800, "overlap": 160}
    preview = api.post(f"/documents/process/{saved}", params=params)
    preview.raise_for_status()
    print(preview.json()["chunk_count"])
```

实时入库时使用相同参数请求 `POST /documents/index/{saved_filename}`。浏览器演示也可在「实时服务 → 文档管理」中完成上传与入库。即使只计划使用实时 BM25，当前入库过程仍需要 Embedding。

### 检索和问答

`POST /rag/search` 接收 JSON，返回未按拒答门限过滤的列表。只在已索引的业务库查询关键词时，可发送下面的请求体。空库会返回空列表。

```json
{"question":"年假申请需要提前几天？","strategy":"bm25","top_k":3}
```

`POST /rag/ask` 的混合问答示例如下。要采用实验中的分块配置，文件需事先以固定 800/160 入库。此请求可能调用外部模型。

```json
{
  "question": "年假申请需要提前几天？",
  "strategy": "hybrid",
  "dense_k": 5,
  "bm25_k": 5,
  "rrf_k": 60,
  "rerank": true,
  "rerank_pool": 5,
  "top_k": 3,
  "rejection": {"enabled": true, "rerank_min_score": -2.5}
}
```

- `question` 去除首尾空白后为 1–2000 字符，纯 BM25 搜索允许空串。`strategy` 可选 `vector`、`dense`、`bm25`、`hybrid`。`top_k` 为 1–20，默认 3。`dense_k` 与 `bm25_k` 为 1–100，`rrf_k` 为 1–10000。重排默认关闭，启用时 `rerank_pool` 不小于 `top_k` 且最多 20。
- `rejection` 仅用于问答。`/rag/ask` 返回 `answer`、`retrieved_sources`、`cited_sources`、`invalid_citations`、`rejection`、`llm_called`、`model` 和 `usage` 等。提前拒答时检查 `rejection.reason`，`llm_called=false` 只代表未调用对话模型。
- `GET /console/status` 只反映向量和对话配置是否齐备。`GET /console/documents` 返回文档列表。`POST /console/compare` 只接收 `question` 和 `top_k`，按 `max(5, top_k)` 召回，返回 `candidates`、`failures` 与 `timings`，不生成答案。`POST /console/ask` 附带证据正文、`cited_ids` 及阶段耗时，未调用对话模型时 `answer` 为空值。

### 排障

错误响应包含 `code`、`message` 和 `request_id`，后者与 `X-Request-ID` 一致。409 先刷新文档状态，413 检查文件或分块上限，422 检查请求和文本，503 检查模型配置及索引可用性，502 / 504 排查上游服务及超时。可在请求日志用 `stages_ms` 区分各阶段耗时。前端超时后先查版本状态，避免重复提交。不要公开含有凭据的配置或原文。

## Docker Compose

[镜像](../Dockerfile)使用 Python 3.12 和非 root 用户。[Compose](../compose.yaml) 的两个服务独立启动，宿主端口只绑定回环地址。当前方案未经本机 Docker 构建验证。

```bash
docker compose config --quiet
docker compose up --build -d
docker compose ps
docker compose down
```

构建需要访问系统和 Python 软件源。只看离线演示可单独启动 `docker compose up --build ui`。后端使用命名卷 `knowledge` 挂载 `/app/data`，常规 `down` 保留卷。UI 在容器网络通过 `http://api:8000` 访问后端。Compose 可从宿主环境或根目录 `.env` 读取模型变量并传入 API 服务，密钥不写入镜像。需要本地重排时，将已校验且可读的模型目录作为第二条挂载加入 `api.volumes`，如 `./models/mmarco-minilm-int8:/app/models/mmarco-minilm-int8:ro`。不要将业务库作为演示卷。

## 回归与实验复现的范围

安装完整依赖后运行 `python -m pip check`、`python -B -m tests`。[测试入口](../tests/__main__.py) 同时收集 unittest 用例和独立测试函数，禁用 dotenv、外部网络和 SDK，指定临时数据及模型路径。真实在线用例默认跳过。CI 安装依赖需要联网，测试无需模型服务。

本地启动、模拟案例、开发集和独立测试集看板都使用随仓库提供的数据。历史实验的全量向量和执行目录不随仓库发布。需要审计冻结实验时，请参阅[实验报告的复现条件](evaluation_report.md)，不要将执行测试集的历史命令作为安装或回归步骤。
