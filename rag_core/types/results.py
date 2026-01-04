from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class EntailmentResult:
    """
    Result of checking whether a claim is supported by cited context.
    """
    claim_text: str
    is_entailed: bool
    reason: Optional[str] = None