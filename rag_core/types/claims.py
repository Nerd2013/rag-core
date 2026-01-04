from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class Claim:
    """
    Represents a single atomic factual claim extracted from an answer.
    """
    text: str
    sentence_index: int
    citation: Optional[str] = None