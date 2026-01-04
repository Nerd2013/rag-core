# rag_core/validation/entailment.py

from typing import List

from rag_core.types.citations import ClaimCitationResult
from rag_core.types.results import EntailmentResult


class EntailmentChecker:
    """
    Interface for entailment verification.
    """

    def verify(self, claim: str, context: str) -> EntailmentResult:
        raise NotImplementedError
    

class KeywordEntailmentChecker(EntailmentChecker):
    """
    Simple entailment checker using keyword overlap.
    Conservative by design.
    """

    def verify(self, claim: str, context: str) -> EntailmentResult:
        claim_tokens = set(claim.lower().split())
        context_tokens = set(context.lower().split())

        overlap = claim_tokens & context_tokens

        if overlap:
            return EntailmentResult(
                claim_text=claim,
                is_entailed=True,
                reason="keyword_overlap",
            )

        return EntailmentResult(
            claim_text=claim,
            is_entailed=False,
            reason="no_overlap",
        )
    

def verify_entailment(
    *,
    citation_results: List[ClaimCitationResult],
    checker: EntailmentChecker,
) -> List[EntailmentResult]:
    """
    Verify that each claim is entailed by its cited context.
    """

    results: List[EntailmentResult] = []

    for res in citation_results:
        if res.status != "ok":
            results.append(
                EntailmentResult(
                    claim_text=res.claim_text,
                    is_entailed=False,
                    reason=f"citation_{res.status}",
                )
            )
            continue

        combined_context = " ".join(
            span.chunk_text for span in res.citations
        )

        result = checker.verify(res.claim_text, combined_context)
        results.append(result)

    return results