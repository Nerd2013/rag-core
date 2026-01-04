from rag_core.validation.claim_extractor import extract_claims


def test_extract_claims_simple():
    text = "Refunds are processed within 5 days. Customers must submit a request."

    claims = extract_claims(text)

    assert len(claims) == 2
    assert claims[0].text == "Refunds are processed within 5 days"
    assert claims[1].text == "Customers must submit a request"


def test_extract_claims_empty():
    assert extract_claims("") == []