from tests.live import require_live, requires_live

from app.services.retriever import retrieve_chunks
from app.services.prompt_builder import (
    build_context,
    build_messages
)


def test_build_context():

    chunks = [
        {
            "text": "Python是一种编程语言。",
            "source": "example.pdf",
            "chunk_index": 3
        },
        {
            "text": "FastAPI是一个后端框架。",
            "source": "example.pdf",
            "chunk_index": 5
        }
    ]

    context = build_context(chunks)

    assert isinstance(context, str)
    assert "[资料1]" in context
    assert "[资料2]" in context
    assert "Python是一种编程语言。" in context
    assert "FastAPI是一个后端框架。" in context
    assert "example.pdf" in context
    assert "分块编号：3" in context
    assert "分块编号：5" in context

    print("上下文构建测试通过！")


def test_empty_context():

    context = build_context([])

    assert context == ""

    print("空上下文测试通过！")


def test_build_messages():

    question = "Python是什么？"

    chunks = [
        {
            "text": "Python是一种编程语言。",
            "source": "example.pdf",
            "chunk_index": 0
        }
    ]

    messages = build_messages(question, chunks)

    assert len(messages) == 2
    assert messages[0]["role"] == "system"
    assert messages[1]["role"] == "user"

    assert question in messages[1]["content"]
    assert "Python是一种编程语言。" in messages[1]["content"]

    print("消息构建测试通过！")


def test_empty_chunks():

    try:
        build_messages("Python是什么？", [])

    except ValueError:
        print("空资料校验测试通过！")
        return

    raise AssertionError("空资料没有被正确拒绝")


@requires_live
def test_real_prompt():

    question = "OPS-INC-42R 谁来建，需要写哪些内容？"

    chunks = retrieve_chunks(question, top_k=3)

    assert len(chunks) > 0

    messages = build_messages(question, chunks)

    print("=" * 60)
    print("系统提示词：")
    print(messages[0]["content"])

    print("=" * 60)
    print("用户提示词：")
    print(messages[1]["content"])

    print("=" * 60)
    print("真实文档 Prompt 构建测试通过！")


if __name__ == "__main__":
    require_live()

    test_build_context()

    test_empty_context()

    test_build_messages()

    test_empty_chunks()

    test_real_prompt()

    print("Prompt 构建测试全部通过！")
