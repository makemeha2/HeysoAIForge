from types import SimpleNamespace

from heyso_ai_forge.graph.nodes import _extract_token_usage


def test_extract_token_usage_from_usage_metadata():
    messages = [
        SimpleNamespace(usage_metadata={"input_tokens": 10, "output_tokens": 3}),
        SimpleNamespace(usage_metadata={"input_tokens": 7, "output_tokens": 2}),
    ]

    assert _extract_token_usage(messages) == (17, 5)


def test_extract_token_usage_unknown_when_absent():
    assert _extract_token_usage([SimpleNamespace(content="no usage")]) == (None, None)
