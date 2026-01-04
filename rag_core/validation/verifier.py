from rag_core.types.context import ContextPack
from rag_core.types.results import VerificationReport
from rag_core.validation.claim_extractor import extract_claims
from rag_core.validation.citation_resolver import resolve_citations
from rag_core.validation.entailment import (
    EntailmentChecker,
    verify_entailment,
)



def verify_answer(
    *,
    answer_text: str,
    context: ContextPack,
    entailment_checker: EntailmentChecker,
) -> VerificationReport:
    """
    Verify that an answer is fully supported by the provided context.

    This function orchestrates validation but does not perform
    semantic reasoning itself.
    """

    # 1. Extract claims
    claims = extract_claims(answer_text)

    if not claims:
        return VerificationReport(
            is_valid=True,
            failed_stage=None,
            entailment_results=[],
        )

    # 2. Resolve citations
    citation_results = resolve_citations(
        claims=claims,
        answer_text=answer_text,
        approved_chunks=context.approved_chunks,
    )

    # 3. Verify entailment
    entailment_results = verify_entailment(
        citation_results=citation_results,
        checker=entailment_checker,
    )

    # 4. Final verdict
    for result in entailment_results:
        if not result.is_entailed:
            return VerificationReport(
                is_valid=False,
                failed_stage="entailment",
                entailment_results=entailment_results,
            )

    return VerificationReport(
        is_valid=True,
        failed_stage=None,
        entailment_results=entailment_results,
    )