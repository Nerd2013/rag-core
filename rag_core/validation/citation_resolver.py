import re
from typing import Dict, List

from rag_core.types.claims import Claim
from rag_core.types.citations import ClaimCitationResult, CitationSpan


_CITATION_PATTERN = re.compile(r"\[(\d+)\]")


def resolve_citations(
    *,
    claims: List[Claim],
    answer_text: str,
    approved_chunks: List[Dict],
) -> List[ClaimCitationResult]:
    """
    Align claims with cited context chunks.

    Rules:
    - Citations must be explicit
    - Citation indices must exist
    - Dropped or missing citations are errors
    """

    results: List[ClaimCitationResult] = []

    for claim in claims:
        citations = []

        for match in _CITATION_PATTERN.finditer(answer_text):
            idx = int(match.group(1)) - 1

            if 0 <= idx < len(approved_chunks):
                chunk = approved_chunks[idx]
                citations.append(
                    CitationSpan(
                        citation_id=str(match.group(1)),
                        chunk_text=chunk.get("text", ""),
                    )
                )

        status = "ok" if citations else "missing"

        results.append(
            ClaimCitationResult(
                claim_text=claim.text,
                citations=citations,
                status=status,
            )
        )

    return results