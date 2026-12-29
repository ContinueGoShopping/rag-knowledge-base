# 系统架构与文档生命周期

[项目首页](../README.md) · [检索与拒答](retrieval.md) · [API 与运行](operations.md)

## 运行边界

[main.py](../main.py) 挂载 `documents`、`rag`、`console` 三组路由。请求中间件生成 `X-Request-ID`，按路由模板记录状态、总耗时和各阶段计时。启动时执行 `document_lifecycle.recover()`，退出时清空 BM25、卸载重排模型、关闭模型客户端和 Chroma 客户端。

[Streamlit 入口](../streamlit_app.py)通过 [ui/common.py](../ui/common.py) 请求实时接口。模拟模式读取 V2 语料、问题和 [results.json](../ui/results.json)，先核对数据集摘要，用字符区间还原历史候选。内存关键词演示也只使用模拟语料。看板切换数据集仅改变展示范围。

## 上传与定位

1. [documents.py](../app/api/documents.py) 检查 PDF / TXT 扩展名和大小，写入 `RAG_DATA_DIR/uploads`，计算文件字节的 SHA-256。上传成功表示已登记，必须再索引才能通过正常检索访问。
2. [catalog.register](../app/services/catalog.py) 在未删除文档的最新或活跃版本中查找相同摘要。重传相同内容可复用文件并补记别名。同名不同内容的普通上传创建新文档。显式更新保留 `document_id`，若内容已属于另一文档则拒绝。
3. [document_parser.py](../app/services/document_parser.py) 以 UTF-8-SIG 文本模式读取 TXT，换行按 Python 文本读取规则处理。PDF 用 PyMuPDF 按页提取，再以一个 LF 连接各页，空页也参与连接。加密且需要密码的 PDF 无法解析。
4. [chunker.py](../app/services/chunker.py) 的固定窗口按字符推进，递归模式依次尝试段落、换行、中英文句末，无法切分时按长度兜底。默认长度 500、重叠 100，每块最多 4096 字符，每个文件最多 4096 个窗口。过滤纯空白块后重新编号。
5. [document_processor.py](../app/services/document_processor.py) 保留 `offset_reference=parsed_text`。`start_char` 从零开始，`end_char` 不包含在内，`text[start_char:end_char]` 对应分块正文。首尾空白只影响切片边界，坐标仍相对完整解析串，不能直接作为 PDF 字节位置。PDF 的 `start_page` 和 `end_page` 从 1 起算，按块内首尾非空白字符定位。TXT 及缺少页码的历史数据不补造页码。

## 元数据与索引

默认数据根为 `data/`，配置见 [config.py](../app/core/config.py)。[catalog.SCHEMA](../app/services/catalog.py) 在 `managed/catalog.sqlite3` 定义四张表。

| 表 | 键与字段 | 作用 |
| --- | --- | --- |
| `documents` | `document_id` 主键，`latest_version_id`、`active_version_id`、`created_at`、`deleted_at` | 最新尝试和对外可见版本分别记录，失败时可能不同 |
| `files` | `saved_filename` 主键，`document_id`、`original_filename`、`sha256`、`file_size`、`legacy` | 记录磁盘文件身份，摘要有索引 |
| `aliases` | `saved_filename` 与 `name` 联合主键 | 保留重复上传时的其他文件名 |
| `versions` | `version_id` 主键，`document_id`、`saved_filename`、`status`、`created_at` | 记录每次版本构建及状态 |
| `versions` 的构建字段 | `strategy`、`chunk_size`、`overlap`、`model`、`dimensions`、`chunk_count`、`page_count`、`char_count` | 判断能否复用活跃版本，记录成功后的规模 |
| `versions` 的补偿字段 | `failure`、`cleanup`、`cleanup_error` | 区分构建失败与旧索引清理失败 |

`versions` 的两个部分唯一索引分别限制每份文档至多一个 `active` 和一个 `building`。文件及版本以 SQLite 为准。旧上传的 `.meta.json` 仅供[兼容读取](../app/services/document_metadata.py)。

[VectorIndex.stage](../app/services/vector_store.py) 将文本、Embedding 和可用于引用的元数据写到 `managed/chroma`。集合名由模型名哈希前 16 位和维度组成，距离空间为 `l2`。每个 ID 形如 `{version_id}_{chunk_index}`，每批上限 256 条，写后用版本过滤回读 ID 集合。更新为更短文本时不复用旧分块 ID。

## 版本切换与补偿

```mermaid
flowchart TD
  U["登记 uploaded 或申请重新索引"] --> C{"活跃内容和配置可复用？"}
  C -->|是| H["返回现有版本"]
  C -->|否| B["claim 标记 building"]
  B --> P["解析、分块、批量 Embedding"]
  P --> W["新版本独立写入并回读校验"]
  W --> T{"publish 校验文档未删除且仍为最新构建"}
  T -->|通过| S["SQLite 事务切换 active_version_id"]
  S --> R["旧版本 retired，待清理"]
  T -->|冲突| F["放弃发布并处理残留"]
  P -->|异常| F
  W -->|异常| F
  D["删除请求"] --> X["标记 deleted_at 并撤销可见性"]
  X --> G["按版本移除索引"]
  R --> G
  F --> G
  G -->|清理失败| Y["记录 cleanup_error，重启或手动重试"]
```

- **写入**　[document_lifecycle.build](../app/services/document_lifecycle.py) 用按文档划分的文件锁串行构建。`claim` 在 SQLite 短写事务中校验预期版本。文件校验、外部模型调用和 Chroma 写入位于事务外，成功后 `publish` 再检查状态并切换指针。构建失败不清空先前活跃指针。
- **删除与恢复**　`tombstone` 先撤销可见性，不等待正在执行的模型调用。构建者不能重新发布已删除文档。清理和构建使用同一文件锁，失败可通过 `/cleanup` 重试。启动恢复取得锁后将遗留的 `building` 标记为 `INTERRUPTED` 并尝试清理。模型请求需要显式重试。
- **读取**　`catalog.visibility()` 返回活跃版本及需要屏蔽的旧文件名。[retriever.py](../app/services/retriever.py) 在查询前约束版本，结束后核对快照。生成后还会检查来源是否失效。旧库 `chroma/rag_knowledge_base` 中的记录按 `saved_filename` 或 `source` 匹配已接管或删除的文件，旧向量只按已知模型和维度读取。缺失可靠文件身份的旧数据无法凭文本推断归属。

SQLite 和 Chroma 之间没有跨库事务。该设计保证读取依据已发布版本，允许清理滞后。请在服务停止后统一备份上传目录、目录库和向量库，避免只恢复其中一项。
