import logging

from fastapi import Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from starlette.exceptions import HTTPException

from app.core.exceptions import ConfigurationError, DocumentError, ModelTimeout, ServiceError
from app.services.document_processor import EmptyDocumentError
from app.services.chunker import ChunkLimitError


class ErrorResponse(BaseModel):
    code: str = Field(description="错误标识")
    message: str = Field(description="可公开的错误提示")
    request_id: str = Field(description="与响应头一致的请求标识")


ERRORS = {
    "CONFIGURATION_ERROR": (503, "后端模型配置缺失或无效，请检查密钥、模型及参数"),
    "RETRIEVAL_UNAVAILABLE": (503, "混合检索发生故障且无可用候选，请稍后重试"),
    "BM25_UNAVAILABLE": (503, "关键词索引构建失败，请稍后重试"),
    "DOCUMENT_BUSY": (409, "该文档正在处理，请稍后重试"),
    "DUPLICATE_DOCUMENT": (409, "内容已属于其他文档"),
    "VERSION_CONFLICT": (409, "文档版本或状态已改变，请刷新后重试"),
    "CONTENT_CHANGED": (409, "文件内容与登记不符，请重新上传"),
    "CHUNK_LIMIT": (413, "分块长度或数量超过限制"),
    "INVALID_FILENAME": (400, "非法文件名"),
    "UNSUPPORTED_FORMAT": (400, "只支持 PDF 和 TXT 文件"),
    "INVALID_ENCODING": (400, "TXT 文件请使用 UTF-8 编码"),
    "DOCUMENT_NOT_FOUND": (404, "文件不存在"),
    "FILE_TOO_LARGE": (413, "文件不能超过 10MB"),
    "INVALID_REQUEST": (422, "请求参数校验失败，请检查字段、类型和范围"),
    "EMPTY_DOCUMENT": (422, "文档中没有可向量化的文本"),
    "INVALID_DOCUMENT": (422, "文档无法解析，请检查格式或密码保护"),
    "EMBEDDING_ERROR": (502, "向量模型服务异常"),
    "CHAT_ERROR": (502, "对话模型服务异常"),
    "MODEL_TIMEOUT": (504, "模型服务超时"),
    "DATABASE_ERROR": (500, "文档数据库或向量存储异常"),
    "INTERNAL_ERROR": (500, "服务器内部错误"),
}


def error_models(*statuses: int) -> dict:
    return {status: {"model": ErrorResponse} for status in statuses}


def error_response(request: Request, exc: Exception) -> JSONResponse:
    code = "INTERNAL_ERROR"
    if isinstance(exc, ServiceError) and exc.code in ERRORS:
        code = exc.code
    elif isinstance(exc, ConfigurationError):
        code = "CONFIGURATION_ERROR"
    elif isinstance(exc, RequestValidationError):
        code = "INVALID_REQUEST"
    elif isinstance(exc, EmptyDocumentError):
        code = "EMPTY_DOCUMENT"
    elif isinstance(exc, ChunkLimitError):
        code = "CHUNK_LIMIT"
    elif isinstance(exc, DocumentError):
        code = "INVALID_DOCUMENT"
    elif isinstance(exc, ModelTimeout):
        code = "MODEL_TIMEOUT"

    status, message = ERRORS[code]
    headers = None
    if isinstance(exc, HTTPException):
        status, code, message = exc.status_code, f"HTTP_{exc.status_code}", "请求失败"
        headers = exc.headers

    request_id = request.state.request_id
    logging.getLogger("rag").warning(
        "request_id=%s code=%s exception=%s", request_id, code, type(exc.__cause__ or exc).__name__
    )
    body = ErrorResponse(code=code, message=message, request_id=request_id)
    return JSONResponse(body.model_dump(), status_code=status, headers=headers)
