from dataclasses import dataclass


@dataclass(frozen=True)
class ContextPolicy:
    """
    Configuration controlling how retrieval context is selected and constrained.

    This policy is intentionally immutable and side-effect free.
    """
    max_chunks: int = 5
    max_chars: int = 3000
    min_chunks: int = 1
    min_chars: int = 100
    header_max_chars: int = 40
    uppercase_header_max_chars: int = 80