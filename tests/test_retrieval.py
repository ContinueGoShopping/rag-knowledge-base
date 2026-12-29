from tests.live import require_live, requires_live

from app.services import catalog
from app.services.retriever import retrieve_chunks


@requires_live
def test_retrieval():
    """Run the application query path, including version and legacy visibility."""
    question = "红烧肉怎么做？"
    chunks = retrieve_chunks(question, top_k=3)
    if not chunks:
        raise ValueError("没有可检索的资料，请先存入文档")
    active, hidden = catalog.visibility()
    versions = {vid for _, _, vid in active}
    assert len(chunks) <= 3
    assert chunks == sorted(chunks, key=lambda chunk: chunk["distance"])
    for rank, chunk in enumerate(chunks, start=1):
        if chunk.get("version_id"):
            assert chunk["version_id"] in versions
        else:
            assert chunk["source"] not in hidden
        print(rank, chunk["source"], chunk["chunk_index"], chunk["distance"])
        print(chunk["text"])


if __name__ == "__main__":
    require_live()
    test_retrieval()
