from tests.live import require_live


if __name__ == "__main__":
    require_live()
    from app.services.embedding import get_embedding_client

    client = get_embedding_client()
    texts = [
        "分布式系统由多个独立节点组成。",
        "租约机制可以限制任务的执行时间。",
        "执行代次可以用于拒绝过期的任务结果。"
    ]

    print("输入文本数量：", len(texts))
    print("第一条文本：", texts[0])

    response = client.embeddings.create(
        model="embedding-3",
        input=texts,
        dimensions=1024
    )
    print("API 返回结果数量：", len(response.data))

    for item in response.data:
        print("向量索引：", item.index)
        print("向量维度：", len(item.embedding))
        print("前五个数值：", item.embedding[:5])
        print("-" * 40)


    # 按照原始输入索引排序
    sorted_data = sorted(
        response.data,
        key=lambda item: item.index
    )

    # 检查返回索引是否完整
    indices = [item.index for item in sorted_data]

    assert indices == list(range(len(texts)))

    # 提取所有向量
    embeddings = [
        item.embedding for item in sorted_data
    ]

    # 检查向量数量
    assert len(embeddings) == len(texts)

    # 检查每个向量的维度
    for embedding in embeddings:
        assert len(embedding) == 1024

    print("批量向量化测试通过！")
    print("向量数量：", len(embeddings))
    print("向量维度：", len(embeddings[0]))
