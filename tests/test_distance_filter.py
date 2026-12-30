from tests.live import require_live, requires_live

from unittest.mock import patch

from app.services.retriever import retrieve_chunks
from app.services.rag_service import ask_question


@requires_live
def test_relevant_question():

    chunks = retrieve_chunks(
        question="连续请三个工作日的年假，需要提前多久申请？",
        top_k=3,
        max_distance=0.65
    )

    assert len(chunks) > 0

    for chunk in chunks:
        assert chunk["distance"] <= 0.65

    print("相关问题过滤测试通过！")
    print("保留数量：", len(chunks))


@requires_live
def test_unrelated_question():

    chunks = retrieve_chunks(
        question="红烧肉怎么做？",
        top_k=3,
        max_distance=0.65
    )

    assert chunks == []

    print("无关问题过滤测试通过！")


@requires_live
def test_without_filter():

    chunks = retrieve_chunks(
        question="红烧肉怎么做？",
        top_k=3
    )

    assert len(chunks) == 3

    print("关闭距离过滤测试通过！")


@requires_live
def test_early_rejection():

    with patch(
        "app.services.rag_service.generate_answer"
    ) as mock_generate:

        result = ask_question(
            question="红烧肉怎么做？"
        )

        mock_generate.assert_not_called()

    assert result["llm_called"] is False
    assert result["model"] is None
    assert result["usage"] is None
    assert result["retrieved_sources"] == []

    print("提前拒答测试通过！")
    print("回答：", result["answer"])
    print("是否调用对话模型：", result["llm_called"])


def test_invalid_distance():

    invalid_values = [
        -0.1,
        "0.65",
        True,
        float("nan"),
        float("inf")
    ]

    for value in invalid_values:

        try:
            retrieve_chunks(
                question="测试问题",
                max_distance=value
            )

        except ValueError:
            continue

        raise AssertionError(
            f"非法距离阈值未被拒绝：{value}"
        )

    print("非法距离阈值测试通过！")


if __name__ == "__main__":
    require_live()

    test_relevant_question()

    test_unrelated_question()

    test_without_filter()

    test_early_rejection()

    test_invalid_distance()

    print("=" * 60)
    print("距离过滤测试全部通过！")
