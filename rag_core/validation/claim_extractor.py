from typing import List

from rag_core.types.claims import Claim


def extract_claims(answer_text: str) -> List[Claim]:
    """
    Extract atomic factual claims from an answer.

    This function identifies declarative statements that
    assert facts which must later be validated.
    """
    if not answer_text.strip():
        return []

    sentences = [
        s.strip()
        for s in answer_text.split(".")
        if s.strip()
    ]

    claims = []
    for i, sentence in enumerate(sentences):
        claims.append(
            Claim(
                text=sentence,
                sentence_index=i,
            )
        )

    return claims