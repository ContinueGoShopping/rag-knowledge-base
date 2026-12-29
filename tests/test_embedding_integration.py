import unittest

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from app.services.embedding import (
    embed_texts,
    EMBEDDING_DIMENSIONS
)

from app.services.document_processor import (
    process_document_with_embeddings
)


class TestEmbeddingIntegration(unittest.TestCase):

    # 测试一：空文档处理
    def test_empty_document(self):

        with TemporaryDirectory() as temp_dir:

            file_path = Path(temp_dir) / "empty.txt"
            file_path.write_text("   \n  ", encoding="utf-8")

            with patch(
                "app.services.document_processor.embed_texts"
            ) as mock_embed:

                with self.assertRaisesRegex(
                    ValueError, "没有可向量化的文本"
                ):
                    process_document_with_embeddings(file_path)

                mock_embed.assert_not_called()

    # 测试二：跨批次向量对应关系
    def test_multiple_batches(self):

        texts = ["A", "B", "C", "D", "E"]

        client = MagicMock()

        def fake_create(model, input, dimensions):

            data = []

            for index, text in enumerate(input):

                value = float(texts.index(text) + 1)

                data.append(
                    SimpleNamespace(
                        index=index,
                        embedding=[value] * dimensions
                    )
                )

            # 故意让每批返回结果倒序
            data.reverse()

            return SimpleNamespace(data=data)

        client.embeddings.create.side_effect = fake_create

        with patch(
            "app.services.embedding.get_embedding_client",
            return_value=client
        ):

            result = embed_texts(texts, batch_size=2)

        # 5 条文本应该分成 3 批
        self.assertEqual(
            client.embeddings.create.call_count, 3
        )

        self.assertEqual(len(result), 5)

        # 检查每个向量是否对应原始文本
        for index, vector in enumerate(result):

            self.assertEqual(
                len(vector), EMBEDDING_DIMENSIONS
            )

            self.assertEqual(
                vector,
                [float(index + 1)] * EMBEDDING_DIMENSIONS
            )

    # 测试三：中间批次失败
    def test_middle_batch_failure(self):

        texts = ["A", "B", "C", "D", "E"]

        client = MagicMock()

        client.embeddings.create.side_effect = [
            SimpleNamespace(
                data=[
                    SimpleNamespace(
                        index=0,
                        embedding=[0.1] * EMBEDDING_DIMENSIONS
                    ),
                    SimpleNamespace(
                        index=1,
                        embedding=[0.2] * EMBEDDING_DIMENSIONS
                    )
                ]
            ),
            TimeoutError("模拟第二批请求超时")
        ]

        with patch(
            "app.services.embedding.get_embedding_client",
            return_value=client
        ):

            with self.assertRaises(TimeoutError):
                embed_texts(texts, batch_size=2)

        # 第二批失败后不再执行第三批
        self.assertEqual(
            client.embeddings.create.call_count, 2
        )


if __name__ == "__main__":
    unittest.main()