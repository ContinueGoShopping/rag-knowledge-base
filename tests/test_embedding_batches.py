from app.services.embedding import split_batches


def test_split_batches():

    # 创建 100 条模拟文本
    texts = []

    for i in range(100):
        texts.append(f"这是第{i}条文本")

    # 执行分批
    batches = split_batches(
        texts,
        batch_size=8
    )

    # 打印结果
    print("原始文本数量：", len(texts))
    print("批次数量：", len(batches))

    for index, batch in enumerate(batches, start=1):
        print(f"第{index}批：{len(batch)}条文本")

    # 验证批次数量
    assert len(batches) == 13

    # 验证第一批和最后一批
    assert len(batches[0]) == 8
    assert len(batches[-1]) == 4

    # 验证每批大小
    for batch in batches:
        assert 0 < len(batch) <= 8

    # 验证分批后没有丢失文本或打乱顺序
    restored_texts = []

    for batch in batches:
        restored_texts.extend(batch)

    assert restored_texts == texts

    # 验证空列表
    assert split_batches([]) == []

    # 验证刚好整除的情况
    assert len(split_batches(texts[:16], 8)) == 2

    # 验证非法参数
    for invalid_size in [0, -1]:
        try:
            split_batches(texts, invalid_size)

        except ValueError:
            print("非法参数检查通过")

        else:
            raise AssertionError("未拒绝非法 batch_size")

    print("自动分批测试全部通过！")


if __name__ == "__main__":
    test_split_batches()