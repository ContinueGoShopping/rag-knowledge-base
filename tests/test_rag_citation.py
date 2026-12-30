from unittest.mock import patch

from app.services.rag_service import ask_question


MOCK_CHUNKS = [
    {
        "text": "事件复盘表由当班负责人创建。",
        "source": "example.pdf",
        "chunk_index": 3,
        "distance": 0.43
    },
    {
        "text": "事件复盘表应包含原因、修复措施和跟进人。",
        "source": "example.pdf",
        "chunk_index": 5,
        "distance": 0.48
    }
]


@patch("app.services.catalog.visibility", new=lambda: ((), ()))
def test_valid_citations():

    with patch(
        "app.services.rag_service.retrieve_chunks",
        return_value=MOCK_CHUNKS
    ), patch(
        "app.services.rag_service.generate_answer",
        return_value={
            "answer": "事件复盘表由当班负责人创建。[资料1]",
            "model": "mock-model",
            "usage": None
        }
    ):

        result = ask_question("事件复盘表有什么要求？")

    assert len(result["retrieved_sources"]) == 2

    assert len(result["cited_sources"]) == 1

    assert result["cited_sources"][0]["reference_id"] == 1

    assert result["cited_sources"][0]["chunk_index"] == 3

    assert result["invalid_citations"] == []

    print("正常引用整合测试通过！")


@patch("app.services.catalog.visibility", new=lambda: ((), ()))
def test_invalid_citations():

    with patch(
        "app.services.rag_service.retrieve_chunks",
        return_value=MOCK_CHUNKS
    ), patch(
        "app.services.rag_service.generate_answer",
        return_value={
            "answer": "事件复盘要求见[资料1]和[资料9]。",
            "model": "mock-model",
            "usage": None
        }
    ):

        result = ask_question("事件复盘表有什么要求？")

    assert len(result["cited_sources"]) == 1

    assert result["invalid_citations"] == [9]

    print("非法引用整合测试通过！")


@patch("app.services.catalog.visibility", new=lambda: ((), ()))
def test_no_citations():

    with patch(
        "app.services.rag_service.retrieve_chunks",
        return_value=MOCK_CHUNKS
    ), patch(
        "app.services.rag_service.generate_answer",
        return_value={
            "answer": "事件复盘表由当班负责人创建。",
            "model": "mock-model",
            "usage": None
        }
    ):

        result = ask_question("事件复盘表有什么要求？")

    assert len(result["retrieved_sources"]) == 2

    assert result["cited_sources"] == []

    assert result["invalid_citations"] == []

    print("无引用整合测试通过！")


def test_early_rejection():

    with patch(
        "app.services.rag_service.retrieve_chunks",
        return_value=[]
    ), patch(
        "app.services.rag_service.generate_answer"
    ) as mock_generate:

        result = ask_question("红烧肉怎么做？")

        mock_generate.assert_not_called()

    assert result["retrieved_sources"] == []

    assert result["cited_sources"] == []

    assert result["invalid_citations"] == []

    assert result["llm_called"] is False

    print("提前拒答引用结构测试通过！")


if __name__ == "__main__":

    test_valid_citations()

    test_invalid_citations()

    test_no_citations()

    test_early_rejection()

    print("=" * 60)
    print("RAG引用整合测试全部通过！")
