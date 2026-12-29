from app.services.chunker import chunk_text


def test_chunk_text():
    text = "A" * 1200

    chunks = chunk_text(
        text,
        chunk_size=500,
        overlap=100
    )

    assert len(chunks) == 3

    assert len(chunks[0]["text"]) == 500
    assert len(chunks[1]["text"]) == 500
    assert len(chunks[2]["text"]) == 400

    assert chunks[0]["text"][-100:] == chunks[1]["text"][:100]

    print("Chunking test passed!")


if __name__ == "__main__":
    test_chunk_text()