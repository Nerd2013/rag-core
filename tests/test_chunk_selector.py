from rag_core.retrieval.selector import select_chunks
from rag_core.policies.context_policy import ContextPolicy


def test_select_chunks_max_chunks():
    chunks = [
        {"text": "aaa", "distance": 0.1},
        {"text": "bbb", "distance": 0.2},
        {"text": "ccc", "distance": 0.3},
    ]

    policy = ContextPolicy(max_chunks=2, min_chars=2)

    approved, dropped, stats = select_chunks(
        chunks=chunks,
        policy=policy,
    )

    assert len(approved) == 2
    assert len(dropped) == 1
    assert stats["approved_count"] == 2
    assert stats["is_valid"] is True