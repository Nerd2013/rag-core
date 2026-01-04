from rag_core.generation.answer_generator import generate_answer
from rag_core.llm.fake_llm import FakeLLM
from rag_core.types.context import ContextPack
from rag_core.policies.context_policy import ContextPolicy


def test_generate_answer_calls_llm():
    context = ContextPack(
        query="refund policy",
        policy=ContextPolicy(min_chars=1),
        approved_chunks=[{"text": "Refunds are processed within 5 days."}],
        dropped_chunks=[],
        is_valid=True,
        invalid_reason=None,
        stats={},
    )

    llm = FakeLLM("Refunds are processed within 5 days [1].")

    answer = generate_answer(
        query="refund policy",
        context=context,
        llm=llm,
    )

    assert "Refunds are processed" in answer