from tests.live import require_live

from app.services.rag_service import ask_question


def run_rag_test(question: str):
    require_live()

    result = ask_question(question)

    print("=" * 60)

    print("用户问题：", result["question"])

    print("是否调用对话模型：", result["llm_called"])

    print("回答内容：")
    print(result["answer"])

    print("-" * 60)

    print("检索资料数量：", len(result["retrieved_sources"]))

    print("有效引用数量：", len(result["cited_sources"]))

    print("非法引用编号：", result["invalid_citations"])

    print("有效引用详情：")

    for source in result["cited_sources"]:

        print(
            f"资料{source['reference_id']} | "
            f"文件：{source['source']} | "
            f"Chunk：{source['chunk_index']}"
        )

    if result["usage"]:

        print("总Token：", result["usage"]["total_tokens"])

    print("=" * 60)

    return result


if __name__ == "__main__":
    require_live()

    normal_result = run_rag_test(
        "连续请三个工作日的年假，需要提前多久申请？"
    )

    assert normal_result["llm_called"] is True

    assert len(normal_result["retrieved_sources"]) > 0

    assert normal_result["answer"].strip()

    unrelated_result = run_rag_test(
        "红烧肉怎么做？"
    )

    assert unrelated_result["llm_called"] is False

    assert unrelated_result["retrieved_sources"] == []

    assert unrelated_result["cited_sources"] == []

    assert unrelated_result["usage"] is None

    print("真实问答流程验收通过！")
