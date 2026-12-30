import unittest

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


MOCK_LLM_RESULT = {
    "answer": "事件复盘表由当班负责人创建。[资料1]",
    "model": "mock-model",
    "usage": {
        "prompt_tokens": 100,
        "completion_tokens": 50,
        "total_tokens": 150
    }
}


class TestRagIntegration(unittest.TestCase):

    def setUp(self):
        self.enterContext(patch("app.services.catalog.visibility", return_value=((), ())))

    # 1. 空问题测试
    def test_empty_question(self):

        with self.assertRaises(ValueError):

            ask_question("")


    # 2. 纯空格问题测试
    def test_blank_question(self):

        with self.assertRaises(ValueError):

            ask_question("     ")


    # 3. 非字符串问题测试
    def test_invalid_question_type(self):

        with self.assertRaises(ValueError):

            ask_question(123)


    # 4. 非法 Top-K 测试
    def test_invalid_top_k(self):

        with self.assertRaises(ValueError):

            ask_question("事件复盘表有什么要求？", top_k=0)


    # 5. 无检索结果测试
    def test_empty_retrieval(self):

        with patch(
            "app.services.rag_service.retrieve_chunks",
            return_value=[]
        ), patch(
            "app.services.rag_service.generate_answer"
        ) as mock_generate:

            result = ask_question("测试问题")

            mock_generate.assert_not_called()

        self.assertFalse(result["llm_called"])

        self.assertEqual(result["retrieved_sources"], [])

        self.assertEqual(result["cited_sources"], [])

        self.assertEqual(result["invalid_citations"], [])

        self.assertIsNone(result["model"])

        self.assertIsNone(result["usage"])


    # 6. 检索服务异常测试
    def test_retrieval_error(self):

        with patch(
            "app.services.rag_service.retrieve_chunks",
            side_effect=RuntimeError("检索服务异常")
        ), patch(
            "app.services.rag_service.generate_answer"
        ) as mock_generate:

            with self.assertRaises(RuntimeError):

                ask_question("测试问题")

            mock_generate.assert_not_called()


    # 7. 对话模型超时测试
    def test_llm_timeout(self):

        with patch(
            "app.services.rag_service.retrieve_chunks",
            return_value=MOCK_CHUNKS
        ), patch(
            "app.services.rag_service.generate_answer",
            side_effect=TimeoutError("模型调用超时")
        ):

            with self.assertRaises(TimeoutError):

                ask_question("测试问题")


    # 8. 正常问答测试
    def test_normal_answer(self):

        with patch(
            "app.services.rag_service.retrieve_chunks",
            return_value=MOCK_CHUNKS
        ), patch(
            "app.services.rag_service.generate_answer",
            return_value=MOCK_LLM_RESULT
        ) as mock_generate:

            result = ask_question("事件复盘表有什么要求？")

            mock_generate.assert_called_once()

        self.assertTrue(result["llm_called"])

        self.assertEqual(result["model"], "mock-model")

        self.assertEqual(len(result["retrieved_sources"]), 2)

        self.assertEqual(len(result["cited_sources"]), 1)

        self.assertEqual(result["invalid_citations"], [])

        self.assertEqual(result["usage"]["total_tokens"], 150)


    # 9. 非法引用测试
    def test_invalid_citation(self):

        llm_result = {
            "answer": "事件复盘要求见[资料1][资料9]。",
            "model": "mock-model",
            "usage": None
        }

        with patch(
            "app.services.rag_service.retrieve_chunks",
            return_value=MOCK_CHUNKS
        ), patch(
            "app.services.rag_service.generate_answer",
            return_value=llm_result
        ):

            result = ask_question("测试问题")

        self.assertEqual(result["invalid_citations"], [9])

        self.assertEqual(len(result["cited_sources"]), 1)


    # 10. 返回字段一致性测试
    def test_response_structure(self):

        expected_keys = {
            "question",
            "answer",
            "retrieved_sources",
            "cited_sources",
            "invalid_citations",
            "model",
            "usage",
            "llm_called"
        }

        with patch(
            "app.services.rag_service.retrieve_chunks",
            return_value=MOCK_CHUNKS
        ), patch(
            "app.services.rag_service.generate_answer",
            return_value=MOCK_LLM_RESULT
        ):

            normal_result = ask_question("正常问题")

        with patch(
            "app.services.rag_service.retrieve_chunks",
            return_value=[]
        ):

            rejection_result = ask_question("无关问题")

        self.assertEqual(
            set(normal_result.keys()),
            expected_keys
        )

        self.assertEqual(
            set(rejection_result.keys()),
            expected_keys
        )


if __name__ == "__main__":
    unittest.main()
