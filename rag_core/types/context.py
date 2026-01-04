from dataclasses import dataclass, field
from typing import Any, Optional, List, Dict

@dataclass
class ContextPack:
    """
    Structured container representing the final, curated context
    produced by the Context Builder.

    Purpose:
    - Act as the formal boundary between retrieval and generation
    - Preserve full decision trace for debugging, audits, and UI
    - Prevent accidental leakage of raw retrieval noise to the LLM

    Fields:
    - query:
        The original user query that triggered retrieval.

    - policy:
        The ContextPolicy used to assemble this context.
        Stored for traceability and reproducibility.

    - approved_chunks:
        List of chunks selected for context.
        Each chunk includes:
        - text
        - metadata
        - inclusion reason (_reason)

    - dropped_chunks:
        List of chunks excluded from context.
        Each chunk includes:
        - original text
        - exclusion reason (_drop_reason)

    - stats:
        Summary statistics describing the context assembly process.

    Why this matters in RAG:
    - Context is evidence, not text
    - This object is the “case file” given to the LLM
    """

    query: str
    policy: Any
    approved_chunks: List[Dict]
    dropped_chunks: List[Dict]
    is_valid: bool
    invalid_reason: Optional[str]
    stats: Dict[str, Any] = field(default_factory=dict)
