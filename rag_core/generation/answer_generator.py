from typing import List

from rag_core.types.context import ContextPack
from rag_core.llm.interfaces import LLM


def generate_answer(
    *,
    query: str,
    context: ContextPack,
    llm: LLM,
) -> str:
    """
    Generate an answer using the provided context.

    This function:
    - calls the LLM exactly once
    - performs no validation
    - returns raw text only
    """

    context_texts: List[str] = [
        chunk.get("text", "") for chunk in context.approved_chunks
    ]

    prompt = _build_prompt(
        query=query,
        context_texts=context_texts,
    )

    return llm.generate(prompt)

def _build_prompt(
    *,
    query: str,
    context_texts: List[str],
) -> str:
    context_block = "\n\n".join(
        f"[{i+1}] {text}"
        for i, text in enumerate(context_texts)
    )

    return f"""
You are a question-answering system.

Answer the question using ONLY the context below.
Cite facts using [number] notation.

Context:
{context_block}

Question:
{query}

Answer:
""".strip()