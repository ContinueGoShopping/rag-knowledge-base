from zai import ZhipuAiClient

from app.core.exceptions import ModelResponseError
from app.core.model_client import model_client
from app.core.timing import stage


# 模型相关配置
EMBEDDING_MODEL = "embedding-3"
EMBEDDING_DIMENSIONS = 1024
DEFAULT_BATCH_SIZE = 8


def split_batches(
    texts: list[str],
    batch_size: int = DEFAULT_BATCH_SIZE
) -> list[list[str]]:
    """
    将文本列表按照指定大小分批。
    """

    # 检查批次大小
    if batch_size <= 0:
        raise ValueError("batch_size 必须大于 0")

    # 保存所有批次
    batches = []

    # 按照固定步长遍历文本列表
    for start in range(0, len(texts), batch_size):

        # 获取当前批次
        batch = texts[start:start + batch_size]

        # 保存当前批次
        batches.append(batch)

    return batches


def get_embedding_client() -> ZhipuAiClient:
    return model_client(ZhipuAiClient)


def embed_batch(
    client: ZhipuAiClient,
    texts: list[str],
    *, model: str | None = None, dimensions: int | None = None,
) -> list[list[float]]:
    """
    对单个批次的文本进行向量化。
    """

    # 1. 处理空列表
    if not texts:
        return []

    # 2. 调用智谱 Embedding API
    dimensions = dimensions or EMBEDDING_DIMENSIONS
    with stage("embedding_sdk"):
        response = client.embeddings.create(
            model=model or EMBEDDING_MODEL,
            input=texts,
            dimensions=dimensions
        )

    # 3. 检查返回数量
    if len(response.data) != len(texts):
        raise ModelResponseError("返回的向量数量与文本数量不一致")

    # 4. 根据 index 排序
    sorted_data = sorted(
        response.data,
        key=lambda item: item.index
    )

    # 5. 检查索引完整性
    indices = [item.index for item in sorted_data]

    if indices != list(range(len(texts))):
        raise ModelResponseError("Embedding 返回索引异常")

    # 6. 提取并检查向量
    embeddings = []

    for item in sorted_data:

        embedding = item.embedding

        if len(embedding) != dimensions:
            raise ModelResponseError("Embedding 向量维度异常")

        embeddings.append(embedding)

    # 7. 返回向量列表
    return embeddings


def embed_texts(
    texts: list[str],
    batch_size: int = DEFAULT_BATCH_SIZE,
    *, model: str | None = None, dimensions: int | None = None,
) -> list[list[float]]:
    """
    对文本列表进行自动分批和向量化。
    """

    # 1. 检查批次大小
    if batch_size <= 0 or batch_size > 64:
        raise ValueError("batch_size 必须在 1 到 64 之间")

    # 2. 处理空列表
    if not texts:
        return []

    # 3. 检查文本内容
    for text in texts:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("输入文本必须是非空字符串")

    # 4. 创建客户端
    client = get_embedding_client()

    # 5. 自动分批
    batches = split_batches(
        texts,
        batch_size=batch_size
    )

    # 6. 保存全部向量
    all_embeddings = []

    # 7. 逐批调用 API
    for batch in batches:

        batch_embeddings = embed_batch(
            client=client,
            texts=batch, model=model, dimensions=dimensions
        )

        all_embeddings.extend(batch_embeddings)

    # 8. 检查最终向量数量
    if len(all_embeddings) != len(texts):
        raise ValueError("最终向量数量与原始文本数量不一致")

    # 9. 返回全部向量
    return all_embeddings
