from tests.live import require_live, requires_live

import os

from app.services.llm import get_llm_client


@requires_live
def test_llm_basic():


    # 2. 获取 API Key 和模型名称
    api_key = os.getenv("ZHIPU_API_KEY")
    model = os.getenv("ZHIPU_CHAT_MODEL")

    # 3. 检查配置
    if not api_key:
        raise ValueError("未找到 ZHIPU_API_KEY")

    if not model:
        raise ValueError("未找到 ZHIPU_CHAT_MODEL")

    # 4. 创建智谱客户端
    client = get_llm_client()

    # 5. 设置用户问题
    question = "请用不超过100个字解释什么是RAG。"

    print("当前模型：", model)
    print("用户问题：", question)

    # 6. 调用对话大模型
    response = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": "你是一名专业的技术知识助手。"
            },
            {
                "role": "user",
                "content": question
            }
        ],
        stream=False
    )

    # 7. 检查返回结果
    if not response.choices:
        raise ValueError("大模型没有返回候选结果")

    # 8. 提取回答
    answer = response.choices[0].message.content

    if not isinstance(answer, str) or not answer.strip():
        raise ValueError("大模型返回的回答为空")

    # 9. 打印回答
    print("=" * 60)
    print("大模型回答：")
    print(answer)

    # 10. 查看 Token 使用情况
    print("=" * 60)

    if response.usage:
        print("输入 Token：", response.usage.prompt_tokens)
        print("输出 Token：", response.usage.completion_tokens)
        print("总 Token：", response.usage.total_tokens)

    print("对话模型调用测试通过！")


if __name__ == "__main__":
    require_live()
    test_llm_basic()
