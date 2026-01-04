from typing import Any, Dict, List, Optional

from rag_core.types.context import ContextPack
from rag_core.policies.context_policy import ContextPolicy


def build_context_pack(
    *,
    query: str,
    policy: ContextPolicy,
    approved_chunks: List[Dict[str, Any]],
    dropped_chunks: List[Dict[str, Any]],
    stats: Dict[str, Any],
) -> ContextPack:
    """
    Assemble an immutable ContextPack from retrieval outputs.

    This function performs no validation or selection logic.
    It exists solely to construct the ContextPack boundary object.
    """
    return ContextPack(
        query=query,
        policy=policy,
        approved_chunks=approved_chunks,
        dropped_chunks=dropped_chunks,
        is_valid=stats.get("is_valid", True),
        invalid_reason=stats.get("invalid_reason"),
        stats=stats,
    )