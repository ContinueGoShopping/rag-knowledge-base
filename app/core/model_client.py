"""One lazy synchronous SDK connection pool per backend process."""
import atexit
import math
import os
from threading import Lock

import httpx

from app.core.config import api_key
from app.core.exceptions import ConfigurationError
from app.core.timing import stage

_lock = Lock()
_client = None


def model_client(factory):
    global _client
    key = api_key()
    if not key:
        raise ConfigurationError("未找到 ZHIPU_API_KEY")
    # Configuration is process-scoped. Restart after changing credentials.
    with _lock:
        if _client is None:
            try:
                timeout = float(os.getenv("RAG_MODEL_TIMEOUT", "90"))
                retries = int(os.getenv("RAG_MODEL_RETRIES", "0"))
                if not math.isfinite(timeout) or timeout <= 0 or not 0 <= retries <= 3:
                    raise ValueError
            except ValueError:
                raise ConfigurationError("模型超时或重试配置无效") from None
            with stage("sdk_init"):
                _client = factory(api_key=key, timeout=httpx.Timeout(timeout, connect=min(timeout, 8)),
                                  max_retries=retries)
        return _client


def close_model_client():
    global _client
    with _lock:
        client, _client = _client, None
    if client is not None:
        client.close()


atexit.register(close_model_client)
