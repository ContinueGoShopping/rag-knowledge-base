import logging
from contextlib import asynccontextmanager
from time import perf_counter
from uuid import uuid4

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from starlette.exceptions import HTTPException

from app.core.config import INSTANCE
from app.core.model_client import close_model_client
from app.core.timing import collect
from app.services.retriever import keywords, reranker
from app.api import console, documents, rag
from app.api.errors import error_response
from app.services.document_lifecycle import recover
from app.services.vector_store import close_clients

logger = logging.getLogger("rag")
logger.setLevel(logging.INFO)
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(levelname)s %(message)s"))
    logger.addHandler(handler)
logger.propagate = False
# 默认访问日志会输出真实路径和查询参数，改用下面的路由模板日志。
logging.getLogger("uvicorn.access").disabled = True

@asynccontextmanager
async def lifespan(app):
    try:
        recover()
        yield
    finally:
        keywords.clear()
        reranker.unload()
        try:
            close_model_client()
        finally:
            close_clients()


app = FastAPI(title="RAG Knowledge Base", description="本地文档知识库问答系统",
              version="0.2.0", lifespan=lifespan)
app.include_router(documents.router)
app.include_router(rag.router)
app.include_router(console.router)
app.add_exception_handler(RequestValidationError, error_response)
app.add_exception_handler(HTTPException, error_response)


@app.middleware("http")
async def trace_request(request: Request, call_next):
    request.state.request_id = uuid4().hex
    start = perf_counter()
    try:
        with collect() as times:
            response = await call_next(request)
    except Exception as exc:
        # 在同一层生成安全错误响应，确保 500 也带请求标识。
        response = error_response(request, exc)
    response.headers["X-Request-ID"] = request.state.request_id
    if request.url.path == "/health":
        response.headers["X-RAG-Instance"] = INSTANCE
    route = getattr(request.scope.get("route"), "path", None)
    if not route and request.url.path in {app.docs_url, app.redoc_url, app.openapi_url}:
        route = request.url.path
    logger.info(
        "request_id=%s method=%s path=%s status=%d duration_ms=%.2f stages_ms=%s",
        request.state.request_id, request.method, route or "unknown",
        response.status_code, (perf_counter() - start) * 1000,
        {name: round(value, 2) for name, value in times.items()},
    )
    return response


@app.get("/", summary="服务信息")
def root() -> dict[str, str]:
    return {"message": "RAG Knowledge Base is running!"}


@app.get("/health", summary="进程存活检查")
def health_check() -> dict[str, str]:
    return {"status": "ok"}
