from rag_core.pipeline.build_context import build_context_pack
from rag_core.policies.context_policy import ContextPolicy


def test_build_context_pack_smoke():
    policy = ContextPolicy()
    stats = {
        "approved_count": 1,
        "dropped_count": 0,
        "is_valid": True,
        "invalid_reason": None,
    }

    pack = build_context_pack(
        query="test query",
        policy=policy,
        approved_chunks=[{"text": "hello"}],
        dropped_chunks=[],
        stats=stats,
    )

    assert pack.query == "test query"
    assert pack.policy is policy
    assert pack.is_valid is True
    assert pack.invalid_reason is None
    assert pack.stats["approved_count"] == 1