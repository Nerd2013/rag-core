from rag_core.retrieval.ordering import order_chunks


def test_order_chunks_prefers_chunk_index():
    chunks = [
        {"text": "b", "metadata": {"chunk_index": 1}},
        {"text": "a", "metadata": {"chunk_index": 0}},
        {"text": "c", "distance": 0.1},
    ]

    ordered = order_chunks(chunks=chunks)

    assert [c["text"] for c in ordered] == ["a", "b", "c"]