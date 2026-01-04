from rag_core.pipeline.answer_query import answer_query, answer_query_with_context
from rag_core.llm.fake_llm import FakeLLM
from rag_core.validation.entailment import KeywordEntailmentChecker
from rag_core.policies.context_policy import ContextPolicy

from rag_core.policies.context_policy import ContextPolicy
from rag_core.pipeline.answer_query import answer_query_with_context

class FakeRetriever:
    def retrieve(self, query):
        return [
            {"text": "Refunds are processed within 5 days.", "distance": 0.1}
        ]


def test_answer_query_end_to_end():
    retriever = FakeRetriever()
    llm = FakeLLM("Refunds are processed within 5 days [1].")
    policy = ContextPolicy(min_chars=1)
    checker = KeywordEntailmentChecker()

    answer = answer_query(
        query="How long do refunds take?",
        retriever=retriever,
        llm=llm,
        context_policy=policy,
        entailment_checker=checker,
    )

    assert "Refunds are processed" in answer
    
def test_answer_query_with_context_returns_context():
    class FakeRetriever:
        def retrieve(self, query):
            return [
                {
                    "text": (
                        "Refunds are processed within five business days after approval. "
                        "Customers must submit a refund request within thirty days of purchase. "
                        "Refunds are issued to the original payment method used during checkout. "
                        "Proof of purchase is required for all refund requests."
                    ),
                    "distance": 0.1,
                    "metadata": {
                        "doc_id": "test_doc",
                        "chunk_index": 0,
                    },
                }
            ]

    class FakeLLM:
        def generate(self, prompt: str) -> str:
            return "Refunds are processed within five business days after approval. [1]"
    
    from rag_core.types.results import EntailmentResult


    class FakeEntailmentChecker:
        def verify(self, claim: str, context: str) -> EntailmentResult:
            return EntailmentResult(
                claim_text=claim,
                is_entailed=True,
                reason=None,
            )
    answer, context = answer_query_with_context(
            query="test",
            retriever=FakeRetriever(),
            llm=FakeLLM(),
            context_policy=ContextPolicy(),
            entailment_checker=FakeEntailmentChecker(),
        )

    assert isinstance(answer, str)
    assert context is not None
    assert hasattr(context, "approved_chunks")