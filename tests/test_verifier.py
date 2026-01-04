from rag_core.validation.verifier import verify_answer
from rag_core.validation.entailment import KeywordEntailmentChecker
from rag_core.types.context import ContextPack
from rag_core.policies.context_policy import ContextPolicy


def test_verify_answer_passes():
    context = ContextPack(
        query="refund policy",
        policy=ContextPolicy(min_chars=1),
        approved_chunks=[{"text": "Refunds are processed within 5 days."}],
        dropped_chunks=[],
        is_valid=True,
        invalid_reason=None,
        stats={},
    )

    answer = "Refunds are processed within 5 days [1]."

    report = verify_answer(
        answer_text=answer,
        context=context,
        entailment_checker=KeywordEntailmentChecker(),
    )

    assert report.is_valid is True


def test_verify_answer_fails_on_missing_citation():
    context = ContextPack(
        query="refund policy",
        policy=ContextPolicy(min_chars=1),
        approved_chunks=[{"text": "Refunds are processed within 5 days."}],
        dropped_chunks=[],
        is_valid=True,
        invalid_reason=None,
        stats={},
    )

    answer = "Refunds are processed within 5 days."

    report = verify_answer(
        answer_text=answer,
        context=context,
        entailment_checker=KeywordEntailmentChecker(),
    )

    assert report.is_valid is False
    assert report.failed_stage == "entailment"