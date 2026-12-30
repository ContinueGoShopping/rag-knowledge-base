from tests.live import require_live, requires_live

from app.services.rag_service import ask_question


@requires_live
def test_rag_service():

    question = "OPS-INC-42R 谁来建，需要写哪些内容？"

    result = ask_question(
        question=question,
        top_k=3
    )

    # 检查返回结构
    assert "question" in result
    assert "answer" in result
    assert "retrieved_sources" in result
    assert "model" in result
    assert "usage" in result

    assert result["question"] == question

    assert isinstance(result["answer"], str)
    assert result["answer"].strip()

    assert len(result["retrieved_sources"]) == 3
    assert result["model"]

    # 打印用户问题
    print("=" * 60)
    print("用户问题：")
    print(result["question"])

    # 打印大模型回答
    print("=" * 60)
    print("大模型回答：")
    print(result["answer"])

    # 打印检索资料来源
    print("=" * 60)
    print("检索资料来源：")

    for source in result["retrieved_sources"]:

        print("-" * 40)

        print("资料编号：", source["reference_id"])
        print("来源文件：", source["source"])
        print("分块编号：", source["chunk_index"])
        print("检索距离：", source["distance"])

    # 打印模型信息
    print("=" * 60)
    print("使用模型：", result["model"])

    # 打印 Token 消耗
    if result["usage"]:

        print("输入 Token：", result["usage"]["prompt_tokens"])

        print("输出 Token：", result["usage"]["completion_tokens"])

        print("总 Token：", result["usage"]["total_tokens"])

    print("=" * 60)
    print("RAG 问答服务结构测试通过！")


if __name__ == "__main__":
    require_live()
    test_rag_service()
