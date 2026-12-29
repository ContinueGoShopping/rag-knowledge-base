from tests.live import require_live, requires_live

from app.services.embedding import embed_texts


@requires_live
def test_embedding_service():

    # 准备测试文本
    texts = [
        "分布式系统由多个独立节点组成。",
        "租约机制可以限制任务执行时间。",
        "执行代次可以拒绝旧任务结果。",
        "FastAPI 是一个 Python Web 框架。",
        "SQLite 是一种轻量级数据库。"
    ]

    # 设置每批两条，验证自动分批
    embeddings = embed_texts(
        texts,
        batch_size=2
    )

    print("原始文本数量：", len(texts))
    print("最终向量数量：", len(embeddings))

    # 检查数量
    assert len(embeddings) == len(texts)

    # 检查每条向量
    for index, embedding in enumerate(embeddings):

        assert len(embedding) == 1024

        print(f"第 {index} 条文本：{texts[index]}")
        print("向量维度：", len(embedding))
        print("前五个数值：", embedding[:5])
        print("-" * 40)

    # 检查空列表
    assert embed_texts([]) == []

    # 检查非法文本
    try:
        embed_texts(["你好", ""])

    except ValueError:
        print("非法文本检查通过")

    else:
        raise AssertionError("没有正确拒绝空字符串")

    print("Embedding 服务测试全部通过！")


if __name__ == "__main__":
    require_live()
    test_embedding_service()
