import unittest

from unittest.mock import MagicMock, patch
from types import SimpleNamespace

from app.services.embedding import (
    embed_batch,
    embed_texts,
    get_embedding_client,
    EMBEDDING_DIMENSIONS
)
class TestEmbeddingValidation(unittest.TestCase):

    def setUp(self):
        self.client = MagicMock()
    def test_embedding_order(self):

        texts = ["文本A", "文本B", "文本C"]

        # 创建三个不同的模拟向量
        vector_a = [0.1] * EMBEDDING_DIMENSIONS
        vector_b = [0.2] * EMBEDDING_DIMENSIONS
        vector_c = [0.3] * EMBEDDING_DIMENSIONS

        # 模拟 API 乱序返回
        self.client.embeddings.create.return_value = SimpleNamespace(
            data=[
                SimpleNamespace(index=2, embedding=vector_c),
                SimpleNamespace(index=0, embedding=vector_a),
                SimpleNamespace(index=1, embedding=vector_b)
            ]
        )

        # 调用真实的业务函数
        result = embed_batch(self.client, texts)

        # 验证排序结果
        self.assertEqual(result[0], vector_a)
        self.assertEqual(result[1], vector_b)
        self.assertEqual(result[2], vector_c)

    def test_embedding_count_error(self):

        texts = ["文本A", "文本B", "文本C"]

        vector = [0.1] * EMBEDDING_DIMENSIONS

        # 输入三条文本，只返回两个向量
        self.client.embeddings.create.return_value = SimpleNamespace(
            data=[
                SimpleNamespace(index=0, embedding=vector),
                SimpleNamespace(index=1, embedding=vector)
            ]
        )

        with self.assertRaisesRegex(ValueError, "数量"):
            embed_batch(self.client, texts)

    def test_duplicate_index(self):

        texts = ["文本A", "文本B", "文本C"]

        vector = [0.1] * EMBEDDING_DIMENSIONS

        self.client.embeddings.create.return_value = SimpleNamespace(
            data=[
                SimpleNamespace(index=0, embedding=vector),
                SimpleNamespace(index=1, embedding=vector),
                SimpleNamespace(index=1, embedding=vector)
            ]
        )

        with self.assertRaisesRegex(ValueError, "索引"):
            embed_batch(self.client, texts)

    def test_embedding_dimension_error(self):

        texts = ["文本A"]

        # 故意创建错误维度
        wrong_vector = [0.1] * 768

        self.client.embeddings.create.return_value = SimpleNamespace(
            data=[
                SimpleNamespace(
                    index=0,
                    embedding=wrong_vector
                )
            ]
        )

        with self.assertRaisesRegex(ValueError, "维度"):
            embed_batch(self.client, texts)

    def test_missing_api_key(self):

        with patch.dict(
            "os.environ",
            {"ZHIPU_API_KEY": ""}
        ):

            with self.assertRaisesRegex(
                ValueError,
                "ZHIPU_API_KEY"
            ):
                get_embedding_client()

    def test_api_timeout(self):

        texts = ["文本A"]

        self.client.embeddings.create.side_effect = (
            TimeoutError("模拟 API 请求超时")
        )

        with self.assertRaises(TimeoutError):
            embed_batch(self.client, texts)

    def test_invalid_text(self):

        with patch(
            "app.services.embedding.get_embedding_client"
        ) as mock_client:

            with self.assertRaises(ValueError):
                embed_texts(["正常文本", ""])

            with self.assertRaises(ValueError):
                embed_texts(["正常文本", "   "])

            with self.assertRaises(ValueError):
                embed_texts(["正常文本", 123])

            mock_client.assert_not_called()


    def test_empty_list(self):

        with patch(
            "app.services.embedding.get_embedding_client"
        ) as mock_client:

            result = embed_texts([])

            self.assertEqual(result, [])

            mock_client.assert_not_called()

    