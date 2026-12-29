# 检索、重排序与拒答

[项目首页](../README.md) · [实验报告](evaluation_report.md) · [请求示例](operations.md#api)

## 一次请求如何形成候选

[请求 Schema](../app/schemas/rag.py) 中 `strategy` 默认 `vector`，`dense` 是等价入口。`/rag/search` 直接调用 [retriever.search](../app/services/retriever.py)，返回拒答前候选。`/rag/ask` 由 [rag_service.ask_question](../app/services/rag_service.py) 选择候选并决定能否生成。

| 路径 | 分数含义 | 选择依据 |
| --- | --- | --- |
| 向量 | `distance` 为平方 L2 距离，越小越接近 | 语义改写可匹配不同措辞。使用 `embedding-3`、1024 维，默认每批 8 条。只查询同模型与维度的集合。 |
| BM25 | `raw_score` 越大表示词项匹配越强 | 适用制度编号、错误码和专有名词。无需为关键词查询生成向量。 |
| RRF | `rrf_score` 越大表示综合排名越靠前 | 只用名次组合两路结果。保留各路 `routes` 的 `rank` 与 `raw_score`。 |
| Cross-Encoder | `rerank_score` 是联合输入的原始 Logit，越大越相关 | 对有限候选做细排，不能找回候选池之外的证据。 |

### 向量与关键词

向量检索按活跃版本过滤后运行 Chroma 查询，避免失效版本占据名额。若有过滤条件、返回数小于预期且快照不变，当前实现会分页读取符合条件的向量，按平方 L2 重新取前 K。若实际数据不完整，不能将其当作知识库无答案。该兜底可能增加延迟，未纳入冻结实验。

[BM25Index](../app/services/bm25.py) 对文档和查询统一做 NFKC、大小写折叠和连字符归一化。正则保留 `HR-LV-21`、`FIN-EX-07B`、`E701` 等完整词项，中文使用 jieba 搜索模式并关闭 HMM。过滤停用词，查询词去重，未匹配则返回空列表。

以块为统计单位，`k1=1.5`、`b=0.75`，`IDF = ln(1 + (N - df + 0.5) / (df + 0.5))`。其中 N 为块数，df 为含该词的块数。倒排表预计算词频与长度归一化后的贡献，同分按块 ID 排序。进程内缓存键包含数据库路径与可见性快照，变化时在锁内重建并检查各活跃版本的块数。重建失败不会发布残缺索引。

### 融合与重排

[rrf.fuse](../app/services/rrf.py) 先按 `(chunk_id, document_id, version_id)` 合并。每一路从第 1 名开始，同一身份在同一路只保留最佳名次。各路对出现的块贡献 `1 / (k + rank)`，默认 `k=60`。按总分降序，同分依次比较最佳单路名次、分块 ID、文档 ID 和版本 ID。例如两路分别第 1、第 3 的分数为 `1/61 + 1/63`。单路有结果也能参与。混合召回不套用纯向量门限。

启用重排时默认候选池为 `max(5, top_k)`，否则池大小即 `top_k`。未显式指定的 `dense_k` 和 `bm25_k` 跟随池大小。冻结方案表示每路先取 5，合并后最多 5，最后输出 3。`/console/compare` 对同一问题分别召回一次，复用这两组候选计算融合与重排，单独返回耗时。

[reranker.py](../app/services/reranker.py) 复用按需加载的 CPU ONNX 模型，批量处理问题与正文。冻结模型最多接收 512 Token。记录 `rerank_original_tokens`、`rerank_tokens`、`rerank_truncated` 及 `pre_rerank_rank`。同分保留原始次序，返回文本仍是原块。加载或推理失败则保留原顺序，标记 `rerank_status=fallback` 及 `load_failed` 或 `inference_failed`。

## 放行条件与失败语义

[rejection.py](../app/services/rejection.py) 为问答和评测提供决策逻辑。阈值等号放行。所有模式遇到空候选均停止生成。

| 模式 | 默认行为 | 可选阈值 |
| --- | --- | --- |
| 纯向量 | 逐块保留距离不超过 0.65 的候选，再执行可选重排 | `dense_max_distance` 覆盖 `RAG_MAX_DISTANCE` |
| 纯 BM25，未重排 | 仅空拒答 | 最高分低于 `bm25_min_score` 整题拒答 |
| 混合且启用重排 | 仅空拒答 | 最高 Logit 低于 `rerank_min_score` 整题拒答，冻结值 −2.5 需显式指定 |
| 纯 BM25 已重排、混合未重排或 `enabled=false` | 仅空拒答 | 不将向量距离用于其他分数 |

单路异常且另一路有结果时混合检索可降级，查看 `failed_routes`。存在故障且没有可用候选时返回服务错误。启用 Logit 门限却无法重排时，`rerank_unavailable` 会阻止调用对话模型。缺失有效分数时为 `score_unavailable`。这些诊断说明服务或评分异常，不能据此判断资料不充分。

放行后 [prompt_builder.py](../app/services/prompt_builder.py) 编排资料，[llm.py](../app/services/llm.py) 生成答案，`check_sources` 复核版本，再由 [citation.py](../app/services/citation.py) 将 `[资料1]` 等编号映射到候选。`retrieved_sources` 表示提供给模型的资料，`cited_sources` 只列实际有效引用，`invalid_citations` 记录无效编号。还需人工核对引文是否支持结论及适用条件。任何一路分数都不能直接解释为回答正确的概率。
