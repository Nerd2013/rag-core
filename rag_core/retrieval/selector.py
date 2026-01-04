from typing import Any, Dict, List, Tuple
import logging

from rag_core.policies.context_policy import ContextPolicy

logger = logging.getLogger(__name__)


def select_chunks(
    *,
    chunks: List[Dict[str, Any]],
    policy: ContextPolicy,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """
    Apply ContextPolicy to retrieved chunks and decide which are admissible.

    Returns:
        approved_chunks
        dropped_chunks
        stats
    """

    sorted_chunks = sorted(
        chunks,
        key=lambda c: c.get("distance", float("inf")),
    )

    approved: List[Dict[str, Any]] = []
    dropped: List[Dict[str, Any]] = []

    total_chars = 0

    for chunk in sorted_chunks:
        text = chunk.get("text", "")
        chunk_chars = len(text)

        # Enforce max_chunks
        if len(approved) >= policy.max_chunks:
            chunk["_drop_reason"] = "max_chunks_exceeded"
            dropped.append(chunk)
            logger.debug("Dropping chunk: max_chunks exceeded")
            continue

        # Enforce max_chars
        if total_chars + chunk_chars > policy.max_chars:
            chunk["_drop_reason"] = "max_chars_exceeded"
            dropped.append(chunk)
            logger.debug("Dropping chunk: max_chars exceeded")
            continue

        approved.append(chunk)
        total_chars += chunk_chars
        chunk["_reason"] = "policy_admitted"

    # Final validity checks
    is_valid = True
    invalid_reason = None

    if len(approved) < policy.min_chunks:
        is_valid = False
        invalid_reason = "min_chunks_not_met"
        logger.warning("Context invalid: min_chunks not met")

    if total_chars < policy.min_chars:
        is_valid = False
        invalid_reason = "min_chars_not_met"
        logger.warning("Context invalid: min_chars not met")

    stats = {
        "approved_count": len(approved),
        "dropped_count": len(dropped),
        "total_chars": total_chars,
        "is_valid": is_valid,
        "invalid_reason": invalid_reason,
    }

    return approved, dropped, stats