from rag_core.types.context import ContextPack


def test_context_pack_smoke():
    pack = ContextPack(
        query="test",
        policy=None,                 # policy is not under test here
        approved_chunks=[],
        dropped_chunks=[],
        is_valid=True,
        invalid_reason=None,
        stats={"approved_count": 0, "dropped_count": 0},
    )

    assert pack.query == "test"
    assert pack.approved_chunks == []
    assert pack.is_valid is True
    assert pack.invalid_reason is None