from app.services.citation import (
    extract_citation_ids,
    validate_citations
)


SOURCES = [
    {
        "reference_id": 1,
        "source": "example.pdf",
        "chunk_index": 3
    },
    {
        "reference_id": 2,
        "source": "example.pdf",
        "chunk_index": 2
    },
    {
        "reference_id": 3,
        "source": "example.pdf",
        "chunk_index": 5
    }
]


def test_extract_ids():

    answer = "事件分级见[资料1]，响应时限见[资料3]。"

    result = extract_citation_ids(answer)

    assert result == [1, 3]

    print("正常引用提取测试通过！")


def test_duplicate_ids():

    answer = "内容A[资料1]，内容B[资料1]，内容C[资料3]。"

    result = extract_citation_ids(answer)

    assert result == [1, 3]

    print("重复引用去重测试通过！")


def test_no_citation():

    answer = "当前知识库中没有足够的相关资料。"

    result = extract_citation_ids(answer)

    assert result == []

    print("无引用测试通过！")


def test_multiple_digits():

    answer = "参考[资料10]和[资料 12]。"

    result = extract_citation_ids(answer)

    assert result == [10, 12]

    print("多位数字引用测试通过！")


def test_valid_citations():

    answer = "事件分级见[资料1]，响应时限见[资料3]。"

    result = validate_citations(answer, SOURCES)

    assert len(result["cited_sources"]) == 2

    assert result["cited_sources"][0]["chunk_index"] == 3

    assert result["cited_sources"][1]["chunk_index"] == 5

    assert result["invalid_citations"] == []

    print("有效引用映射测试通过！")


def test_invalid_citations():

    answer = "事件复盘要求见[资料1]和[资料5]。"

    result = validate_citations(answer, SOURCES)

    assert len(result["cited_sources"]) == 1

    assert result["invalid_citations"] == [5]

    print("非法引用检测测试通过！")


def test_zero_citation():

    answer = "根据[资料0]可知。"

    result = validate_citations(answer, SOURCES)

    assert result["cited_sources"] == []

    assert result["invalid_citations"] == [0]

    print("编号为零的引用测试通过！")


if __name__ == "__main__":

    test_extract_ids()

    test_duplicate_ids()

    test_no_citation()

    test_multiple_digits()

    test_valid_citations()

    test_invalid_citations()

    test_zero_citation()

    print("=" * 60)
    print("引用处理模块测试全部通过！")