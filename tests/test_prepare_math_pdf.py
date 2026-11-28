from __future__ import annotations

from scripts.prepare_math_pdf import _normalise_markdown, _strip_code_fence


def test_normalise_markdown_replaces_invalid_characters() -> None:
    assert _normalise_markdown("f(x) = x_i + \ufffd\n\n\ntext") == (
        "f(x) = x_i + [НЕРАЗБОРЧИВО]\n\ntext"
    )


def test_strip_code_fence_handles_json_response() -> None:
    assert _strip_code_fence("```json\n{\"markdown\": \"x_i\"}\n```") == (
        '{"markdown": "x_i"}'
    )
