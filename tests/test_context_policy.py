from rag_core.policies.context_policy import ContextPolicy


def test_context_policy_defaults():
    policy = ContextPolicy()

    assert policy.max_chunks == 5
    assert policy.max_chars == 3000
    assert policy.min_chunks == 1
    assert policy.min_chars == 100


def test_context_policy_override():
    policy = ContextPolicy(max_chunks=10, min_chars=200)

    assert policy.max_chunks == 10
    assert policy.min_chars == 200