from rag_core.pipeline.answer_query import answer_query
from rag_core.llm.fake_llm import FakeLLM
from rag_core.validation.entailment import KeywordEntailmentChecker
from rag_core.policies.context_policy import ContextPolicy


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