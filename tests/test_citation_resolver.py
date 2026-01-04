from rag_core.validation.citation_resolver import resolve_citations
from rag_core.types.claims import Claim


def test_resolve_citations_ok():
    claims = [Claim(text="Refunds take 5 days", sentence_index=0)]
    answer = "Refunds take 5 days [1]."
    chunks = [{"text": "Refunds are processed within 5 days."}]

    results = resolve_citations(
        claims=claims,
        answer_text=answer,
        approved_chunks=chunks,
    )

    assert results[0].status == "ok"
    assert results[0].citations[0].chunk_text.startswith("Refunds")


def test_resolve_citations_missing():
    claims = [Claim(text="Refunds take 5 days", sentence_index=0)]
    answer = "Refunds take 5 days."
    chunks = [{"text": "Refunds are processed within 5 days."}]

    results = resolve_citations(
        claims=claims,
        answer_text=answer,
        approved_chunks=chunks,
    )

    assert results[0].status == "missing"