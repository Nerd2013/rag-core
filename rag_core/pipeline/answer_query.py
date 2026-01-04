from rag_core.retrieval.ordering import order_chunks
from rag_core.retrieval.selector import select_chunks
from rag_core.pipeline.build_context import build_context_pack
from rag_core.generation.answer_generator import generate_answer
from rag_core.validation.verifier import verify_answer


def answer_query(
    *,
    query: str,
    retriever,
    llm,
    context_policy,
    entailment_checker,
) -> str:
    """
    End-to-end RAG query execution.

    This function orchestrates retrieval, generation, and verification.
    """

    # 1. Retrieve raw chunks
    retrieved_chunks = retriever.retrieve(query)

    # 2. Order chunks
    ordered_chunks = order_chunks(chunks=retrieved_chunks)

    # 3. Select chunks according to policy
    approved, dropped, stats = select_chunks(
        chunks=ordered_chunks,
        policy=context_policy,
    )

    # 4. Build context pack
    context = build_context_pack(
        query=query,
        policy=context_policy,
        approved_chunks=approved,
        dropped_chunks=dropped,
        stats=stats,
    )

    # 5. Generate answer (LLM boundary)
    answer_text = generate_answer(
        query=query,
        context=context,
        llm=llm,
    )

    # 6. Verify answer
    report = verify_answer(
        answer_text=answer_text,
        context=context,
        entailment_checker=entailment_checker,
    )

    if not report.is_valid:
        raise ValueError(
            f"Answer verification failed at stage: {report.failed_stage}"
        )

    return answer_text

def answer_query_with_context(
    *,
    query: str,
    retriever,
    llm,
    context_policy,
    entailment_checker,
):
    """
    End-to-end RAG query execution that also returns
    the ContextPack for explainability and monitoring.

    This does NOT change answer behavior.
    """

    # 1. Retrieve raw chunks
    retrieved_chunks = retriever.retrieve(query)

    # 2. Order chunks
    ordered_chunks = order_chunks(chunks=retrieved_chunks)

    # 3. Select chunks according to policy
    approved, dropped, stats = select_chunks(
        chunks=ordered_chunks,
        policy=context_policy,
    )

    # 4. Build context pack
    context = build_context_pack(
        query=query,
        policy=context_policy,
        approved_chunks=approved,
        dropped_chunks=dropped,
        stats=stats,
    )

    # 5. Generate answer (LLM boundary)
    answer_text = generate_answer(
        query=query,
        context=context,
        llm=llm,
    )

    # 6. Verify answer
    report = verify_answer(
        answer_text=answer_text,
        context=context,
        entailment_checker=entailment_checker,
    )

    if not report.is_valid:
        raise ValueError(
            f"Answer verification failed at stage: {report.failed_stage}"
        )

    return answer_text, context