from contextlib import contextmanager

import httpx
from zai.core import APITimeoutError, ZaiError


class ConfigurationError(ValueError):
    """A required local setting is missing or malformed."""


class DocumentError(ValueError):
    """文档内容无法解析。"""


class ModelResponseError(ValueError):
    """模型返回的数据不符合约定。"""


class ModelTimeout(TimeoutError):
    """仅标记模型边界发生的超时。"""


class ServiceError(RuntimeError):
    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


@contextmanager
def model_call(service: str):
    """只转换模型边界上的已知错误，保留原异常链。"""
    try:
        yield
    except (TimeoutError, APITimeoutError, httpx.TimeoutException) as exc:
        raise ModelTimeout() from exc
    except (ZaiError, httpx.HTTPError, ModelResponseError) as exc:
        raise ServiceError(service) from exc


@contextmanager
def database_call():
    try:
        yield
    except Exception as exc:
        raise ServiceError("DATABASE_ERROR") from exc
