from dataclasses import dataclass
from typing import Optional, List


@dataclass(frozen=True)
class EntailmentResult:
    """
    Result of checking whether a claim is supported by cited context.
    """
    claim_text: str
    is_entailed: bool
    reason: Optional[str] = None

@dataclass(frozen=True)
class VerificationReport:
    """
    Final verdict on an answer's validity.
    """
    is_valid: bool
    failed_stage: Optional[str]
    entailment_results: List[EntailmentResult]