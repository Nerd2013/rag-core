class LLM:
    """
    Minimal interface for text generation.
    """

    def generate(self, prompt: str) -> str:
        raise NotImplementedError