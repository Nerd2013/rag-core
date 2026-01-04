from typing import Dict, List, Any


def order_chunks(*, chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Decide the final ordering of context chunks.

    Ordering rules:
    1. Prefer document order when available (chunk_index)
    2. Fall back to semantic similarity (distance)

    This function is deterministic and side-effect free.
    """

    def order_key(c: Dict[str, Any]):
        meta = c.get("metadata", {})
        if "chunk_index" in meta:
            return (0, meta["chunk_index"])
        return (1, c.get("distance", float("inf")))

    return sorted(chunks, key=order_key)