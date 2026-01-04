from rag_core.llm.interfaces import LLM


class FakeLLM(LLM):
    def __init__(self, response: str):
        self.response = response

    def generate(self, prompt: str) -> str:
        return self.response