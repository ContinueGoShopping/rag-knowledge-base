import os

from zai import ZhipuAiClient

from app.core.exceptions import ConfigurationError, ModelResponseError
from app.core.model_client import model_client
from app.core.timing import stage


def get_llm_client() -> ZhipuAiClient:
    return model_client(ZhipuAiClient)


def generate_answer(messages: list[dict]) -> dict:
    """
    调用对话大模型，生成回答。
    """

    # 1. 检查消息
    if not messages:
        raise ValueError("消息列表不能为空")

    # 2. 获取模型名称
    model = os.getenv("ZHIPU_CHAT_MODEL", "").strip()

    if not model:
        raise ConfigurationError("未找到 ZHIPU_CHAT_MODEL")

    # 3. 创建客户端
    client = get_llm_client()

    # 4. 调用大模型
    with stage("llm_sdk"):
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            stream=False
        )

    # 5. 检查候选回答
    if not response.choices:
        raise ModelResponseError("大模型没有返回候选结果")

    # 6. 提取回答文本
    answer = response.choices[0].message.content

    if not isinstance(answer, str) or not answer.strip():
        raise ModelResponseError("大模型返回的回答为空")

    # 7. 提取 Token 消耗
    usage = None

    if response.usage:
        usage = {
            "prompt_tokens": response.usage.prompt_tokens,
            "completion_tokens": response.usage.completion_tokens,
            "total_tokens": response.usage.total_tokens
        }

    # 8. 返回结构化结果
    return {
        "answer": answer.strip(),
        "model": model,
        "usage": usage
    }