from dataclasses import dataclass
from typing import List


@dataclass(frozen=True)
class CitationSpan:
    """
    A resolved citation span pointing to a specific context chunk.
    """
    citation_id: str
    chunk_text: str


@dataclass(frozen=True)
class ClaimCitationResult:
    """
    Result of aligning a claim with citations.
    """
    claim_text: str
    citations: List[CitationSpan]
    status: str   # "ok", "missing", "invalid"