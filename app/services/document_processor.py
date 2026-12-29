from bisect import bisect_right
from pathlib import Path

from app.core.exceptions import model_call
from app.services.document_parser import parse_document
from app.services.chunker import DEFAULT_OVERLAP, DEFAULT_SIZE, Strategy, indexable_chunks
from app.services.document_metadata import original_name
from app.services.embedding import embed_texts


class EmptyDocumentError(ValueError):
    """文档中没有可处理的文本。"""

    pass


def process_document(
    file_path: Path,
    chunk_size: int = DEFAULT_SIZE,
    overlap: int = DEFAULT_OVERLAP,
    strategy: Strategy = "fixed",
    *, file_info: dict | None = None,
) -> dict:
    """
    完成文档解析和文本分块。
    """

    # 第一步：解析文档
    parsed_result = parse_document(file_path)

    # 第二步：获取完整文本
    full_text = parsed_result["text"]

    # 第三步：执行文本分块
    chunks = indexable_chunks(
        text=full_text,
        chunk_size=chunk_size,
        overlap=overlap,
        strategy=strategy,
    )

    # 第四步：为每个 Chunk 补充来源信息
    name = file_info["original_filename"] if file_info else original_name(file_path)
    pages = parsed_result.get("pages", [])
    starts = [page["start_char"] for page in pages]
    for chunk in chunks:
        chunk.update(source=file_path.name, saved_filename=file_path.name,
                     original_filename=name, offset_reference="parsed_text",
                     start_page=None, end_page=None)
        if pages:
            # Ignore boundary whitespace and inter-page separators for page attribution.
            text = chunk["text"]
            first = chunk["end_char"] - len(text.lstrip())
            last = chunk["start_char"] + len(text.rstrip()) - 1
            chunk["start_page"] = pages[bisect_right(starts, first) - 1]["page_number"]
            chunk["end_page"] = pages[bisect_right(starts, last) - 1]["page_number"]

    # 第五步：返回完整处理结果
    return {
        "filename": parsed_result["filename"],
        "page_count": parsed_result["page_count"],
        "char_count": parsed_result["char_count"],
        "chunk_count": len(chunks),
        "chunks": chunks
    }


def process_document_with_embeddings(
    file_path: Path,
    chunk_size: int = DEFAULT_SIZE,
    overlap: int = DEFAULT_OVERLAP,
    strategy: Strategy = "fixed",
    *, file_info: dict | None = None,
) -> dict:
    """
    完成文档解析、文本分块和向量化。
    """

    # 第一步：复用已有的文档处理函数
    result = process_document(
        file_path=file_path,
        chunk_size=chunk_size,
        overlap=overlap,
        strategy=strategy,
        file_info=file_info,
    )

    # 第二步：获取所有 Chunk
    chunks = result["chunks"]

    # 第三步：检查是否存在可处理的文本
    if not chunks:
        raise EmptyDocumentError("文档中没有可向量化的文本")

    # 第四步：提取每个 Chunk 的文本
    texts = []

    for chunk in chunks:
        texts.append(chunk["text"])

    # 第五步：调用 Embedding 服务
    with model_call("EMBEDDING_ERROR"):
        if file_info:
            embeddings = embed_texts(texts, model=file_info["model"], dimensions=file_info["dimensions"])
        else:
            embeddings = embed_texts(texts)

    # 第六步：检查 Chunk 与向量数量
    if len(chunks) != len(embeddings):
        raise ValueError("Chunk 数量与向量数量不一致")

    # 第七步：将向量添加到对应的 Chunk
    for chunk, embedding in zip(chunks, embeddings):
        chunk["embedding"] = embedding

    # 第八步：返回完整结果
    return result
