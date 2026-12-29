import logging

from fastapi import APIRouter, Request

from app.api.errors import error_models
from app.schemas.rag import AskRequest, AskResponse, SearchHit, SearchRequest
from app.services.retriever import search
from app.services.rag_service import ask_question

router = APIRouter(prefix="/rag", tags=["知识库问答"])


@router.post("/search", response_model=list[SearchHit], responses=error_models(409, 422, 500, 502, 503, 504),
             summary="向量、BM25 或混合检索，返回未过滤的候选")
def search_documents(body: SearchRequest):
    return search(**body.model_dump())


@router.post("/ask", response_model=AskResponse, responses=error_models(409, 422, 500, 502, 503, 504),
             summary="提问并查看候选资料与实际引用")
def ask(body: AskRequest, request: Request):
    result = AskResponse.model_validate(ask_question(**body.model_dump()))
    logging.getLogger("rag").info(
        "request_id=%s retrieved_count=%d cited_count=%d invalid_count=%d llm_called=%s total_tokens=%s rejection=%s",
        request.state.request_id, len(result.retrieved_sources), len(result.cited_sources),
        len(result.invalid_citations), result.llm_called, result.usage.total_tokens if result.usage else None,
        result.rejection.reason if result.rejection else None,
    )
    return result
