from rag_core.validation.entailment import (
    KeywordEntailmentChecker,
    verify_entailment,
)
from rag_core.types.citations import ClaimCitationResult, CitationSpan


def test_entailment_passes_on_overlap():
    checker = KeywordEntailmentChecker()

    citation_results = [
        ClaimCitationResult(
            claim_text="Refunds take 5 days",
            citations=[
                CitationSpan(
                    citation_id="1",
                    chunk_text="Refunds are processed within 5 days."
                )
            ],
            status="ok",
        )
    ]

    results = verify_entailment(
        citation_results=citation_results,
        checker=checker,
    )

    assert results[0].is_entailed is True


def test_entailment_fails_without_citation():
    checker = KeywordEntailmentChecker()

    citation_results = [
        ClaimCitationResult(
            claim_text="Refunds take 5 days",
            citations=[],
            status="missing",
        )
    ]

    results = verify_entailment(
        citation_results=citation_results,
        checker=checker,
    )

    assert results[0].is_entailed is False
    assert results[0].reason == "citation_missing"