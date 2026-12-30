from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.schemas.document import ChunkLocation
from app.services.rejection import validate_policy
from app.services.rrf import DEFAULT_K

Strategy = Literal["dense", "vector", "bm25", "hybrid"]
Route = Literal["dense", "bm25"]


class RetrievalRequest(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        json_schema_extra={"examples": [{"question": "连续请三个工作日的年假，需要提前多久申请？", "top_k": 3}]},
    )
    question: str = Field(strict=True, min_length=1, max_length=2000, description="去除首尾空白后的问题")
    top_k: int = Field(default=3, strict=True, ge=1, le=20, description="最多检索的文本块数")
    strategy: Strategy = Field("vector", description="vector 为原有 dense 别名")
    dense_k: int | None = Field(None, strict=True, ge=1, le=100, description="混合向量召回数，默认 top_k")
    bm25_k: int | None = Field(None, strict=True, ge=1, le=100, description="混合关键词召回数，默认 top_k")
    rrf_k: int = Field(DEFAULT_K, strict=True, ge=1, le=10000, description="RRF 排名平滑常数")
    rerank: bool = Field(False, strict=True, description="启用本地 Cross-Encoder 重排序")
    rerank_pool: int | None = Field(None, strict=True, ge=1, le=20, description="重排候选数，默认 max(5, top_k)")

    @model_validator(mode="after")
    def check_pool(self):
        if self.rerank and self.rerank_pool is not None and self.rerank_pool < self.top_k:
            raise ValueError("重排候选数不能小于 top_k")
        return self


class RejectionOptions(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    enabled: bool = Field(True, strict=True, description="关闭时只在候选为空时拒答")
    dense_max_distance: float | None = Field(None, strict=True, ge=0, description="纯向量逐块距离上限")
    bm25_min_score: float | None = Field(None, strict=True, ge=0, description="未重排的纯 BM25 最高分下限")
    rerank_min_score: float | None = Field(None, strict=True, description="混合重排最高 logit 下限")


class AskRequest(RetrievalRequest):
    rejection: RejectionOptions = Field(default_factory=RejectionOptions)

    @model_validator(mode="after")
    def check_rejection(self):
        validate_policy(self.strategy, self.rerank, self.rejection.model_dump())
        return self


class SearchRequest(RetrievalRequest):
    question: str = Field(strict=True, max_length=2000)

    @model_validator(mode="after")
    def check_vector_query(self):
        if self.strategy != "bm25" and not self.question:
            raise ValueError("向量或混合查询不能为空")
        return self


class RouteScore(BaseModel):
    rank: int
    raw_score: float


class FusionInfo(ChunkLocation):
    pre_rerank_rank: int | None = Field(None, exclude_if=lambda v: v is None)
    rerank_status: Literal["ok", "fallback"] | None = Field(None, exclude_if=lambda v: v is None)
    rerank_reason: Literal["load_failed", "inference_failed"] | None = Field(None, exclude_if=lambda v: v is None)
    rerank_score: float | None = Field(None, exclude_if=lambda v: v is None, description="重排原始 logit，越高越相关")
    rerank_original_tokens: int | None = Field(None, exclude_if=lambda v: v is None)
    rerank_tokens: int | None = Field(None, exclude_if=lambda v: v is None)
    rerank_truncated: bool | None = Field(None, exclude_if=lambda v: v is None)
    rrf_score: float | None = Field(None, exclude_if=lambda v: v is None)
    routes: dict[Route, RouteScore] | None = Field(None, exclude_if=lambda v: v is None)
    failed_routes: list[Route] | None = Field(None, exclude_if=lambda v: v is None)


class SearchHit(FusionInfo):
    chunk_id: str
    text: str
    rank: int
    raw_score: float = Field(description="BM25 和 RRF 分数越高越好，向量平方 L2 距离越低越好")
    retriever: Strategy


class Source(FusionInfo):
    reference_id: int = Field(description="本次回答中的资料编号，从 1 开始")
    distance: float | None = Field(description="向量距离，仅关键词命中时为空")
    chunk_id: str | None = Field(None, exclude_if=lambda v: v is None)
    rank: int | None = Field(None, exclude_if=lambda v: v is None)
    retriever: Strategy | None = Field(None, exclude_if=lambda v: v is None)
    raw_score: float | None = Field(None, exclude_if=lambda v: v is None)


class Usage(BaseModel):
    prompt_tokens: int | None = Field(description="输入 Token 数")
    completion_tokens: int | None = Field(description="输出 Token 数")
    total_tokens: int | None = Field(description="合计 Token 数")


class RejectionDecision(BaseModel):
    policy: Literal["dense_distance", "bm25_score", "rerank_logit", "empty_only"]
    rejected: bool
    reason: str | None
    threshold: float | None
    best_score: float | None
    candidates: int
    retained: int
    rerank_fallback: str | None
    failed_routes: list[Route] | None = Field(None, exclude_if=lambda v: v is None)


class AskResponse(BaseModel):
    rejection: RejectionDecision | None = None
    question: str = Field(description="用户问题")
    answer: str = Field(description="模型回答或拒答提示")
    retrieved_sources: list[Source] = Field(description="按最终排名提供给模型的候选资料")
    cited_sources: list[Source] = Field(description="回答中标注且编号有效的资料")
    invalid_citations: list[int] = Field(description="无法映射到候选资料的编号")
    model: str | None = Field(description="对话模型，提前拒答时为空")
    usage: Usage | None = Field(description="对话模型用量，未提供时为空")
    llm_called: bool = Field(description="是否调用了对话模型")
