"""Tests for :mod:`repo_ready.markdown_frontmatter_splitter`."""

from __future__ import annotations

import pytest

from repo_ready.markdown_frontmatter_splitter import (
    FENCE,
    STATUS_MISSING,
    STATUS_PRESENT,
    STATUS_UNCLOSED,
    FrontmatterError,
    FrontmatterSplit,
    split_frontmatter,
)


def test_fence_constant() -> None:
    assert FENCE == "---"


def test_status_constants_are_distinct() -> None:
    assert len({STATUS_PRESENT, STATUS_MISSING, STATUS_UNCLOSED}) == 3


# --- happy paths -----------------------------------------------------------


def test_present_block_is_extracted() -> None:
    text = "---\ntitle: Hello\ntags: [a, b]\n---\n# Body\n\nText.\n"
    result = split_frontmatter(text)

    assert result.status == STATUS_PRESENT
    assert result.frontmatter == "title: Hello\ntags: [a, b]"
    assert result.body == "# Body\n\nText.\n"
    assert result.error is None
    assert result.open_line == 1
    assert result.close_line == 4
    assert result.has_frontmatter is True
    assert result.is_unclosed is False


def test_present_block_without_body() -> None:
    result = split_frontmatter("---\ntitle: x\n---")

    assert result.status == STATUS_PRESENT
    assert result.frontmatter == "title: x"
    assert result.body == ""


def test_present_block_with_trailing_newline_only() -> None:
    result = split_frontmatter("---\na: 1\n---\n")

    assert result.status == STATUS_PRESENT
    assert result.frontmatter == "a: 1"
    assert result.body == ""


def test_empty_frontmatter_block() -> None:
    result = split_frontmatter("---\n---\nbody")

    assert result.status == STATUS_PRESENT
    assert result.frontmatter == ""
    assert result.body == "body"
    assert result.close_line == 2


def test_frontmatter_preserves_internal_blank_lines_and_indentation() -> None:
    text = "---\nkey: value\n\nnested:\n  - one\n  - two\n---\nbody\n"
    result = split_frontmatter(text)

    assert result.frontmatter == "key: value\n\nnested:\n  - one\n  - two"
    assert result.body == "body\n"


def test_body_keeps_its_own_fences() -> None:
    text = "---\na: 1\n---\n```\ncode\n```\n---\nmore\n"
    result = split_frontmatter(text)

    assert result.status == STATUS_PRESENT
    assert result.frontmatter == "a: 1"
    assert result.body == "```\ncode\n```\n---\nmore\n"
    assert result.close_line == 3


def test_round_trip_reconstructs_document() -> None:
    text = "---\ntitle: t\n---\n# Heading\n"
    result = split_frontmatter(text)

    assert result.frontmatter is not None
    assert f"---\n{result.frontmatter}\n---\n{result.body}" == text


def test_fence_with_surrounding_whitespace_is_accepted() -> None:
    result = split_frontmatter("  ---  \na: 1\n\t---\t\nbody")

    assert result.status == STATUS_PRESENT
    assert result.frontmatter == "a: 1"
    assert result.body == "body"


def test_leading_byte_order_mark_is_tolerated() -> None:
    result = split_frontmatter("\ufeff---\na: 1\n---\nbody")

    assert result.status == STATUS_PRESENT
    assert result.frontmatter == "a: 1"
    assert result.body == "body"


def test_crlf_line_endings_are_handled() -> None:
    result = split_frontmatter("---\r\na: 1\r\n---\r\nbody\r\n")

    assert result.status == STATUS_PRESENT
    assert result.frontmatter == "a: 1\r"
    assert result.body == "body\r\n"


# --- missing frontmatter ---------------------------------------------------


def test_missing_when_document_starts_with_text() -> None:
    text = "# Title\n\n---\na: 1\n---\n"
    result = split_frontmatter(text)

    assert result.status == STATUS_MISSING
    assert result.frontmatter is None
    assert result.body == text
    assert result.error is None
    assert result.open_line is None
    assert result.close_line is None
    assert result.has_frontmatter is False
    assert result.is_unclosed is False


def test_missing_for_empty_document() -> None:
    result = split_frontmatter("")

    assert result.status == STATUS_MISSING
    assert result.frontmatter is None
    assert result.body == ""


def test_missing_for_blank_document() -> None:
    result = split_frontmatter("\n\n")

    assert result.status == STATUS_MISSING
    assert result.body == "\n\n"


def test_missing_when_fence_is_not_on_first_line() -> None:
    result = split_frontmatter("\n---\na: 1\n---\n")

    assert result.status == STATUS_MISSING
    assert result.body == "\n---\na: 1\n---\n"


def test_missing_when_first_line_is_not_a_bare_fence() -> None:
    for text in ("----\na: 1\n----\n", "--- yaml\na: 1\n---\n", "---a\n---\n"):
        result = split_frontmatter(text)
        assert result.status == STATUS_MISSING, text
        assert result.body == text


# --- unclosed frontmatter --------------------------------------------------


def test_unclosed_when_no_closing_fence() -> None:
    text = "---\ntitle: Hello\nbody text\n"
    result = split_frontmatter(text)

    assert result.status == STATUS_UNCLOSED
    assert result.frontmatter is None
    assert result.body == text
    assert result.error is not None
    assert "never closed" in result.error
    assert result.open_line == 1
    assert result.close_line is None
    assert result.is_unclosed is True
    assert result.has_frontmatter is False


def test_unclosed_for_lone_fence() -> None:
    result = split_frontmatter("---")

    assert result.status == STATUS_UNCLOSED
    assert result.body == "---"
    assert result.open_line == 1


def test_unclosed_for_fence_followed_by_newline() -> None:
    result = split_frontmatter("---\n")

    assert result.status == STATUS_UNCLOSED
    assert result.body == "---\n"


def test_unclosed_ignores_non_bare_fence_lines() -> None:
    text = "---\na: 1\n--- trailing\nmore\n"
    result = split_frontmatter(text)

    assert result.status == STATUS_UNCLOSED
    assert result.body == text


def test_missing_and_unclosed_are_distinguished() -> None:
    missing = split_frontmatter("text\n---\n")
    unclosed = split_frontmatter("---\ntext\n")

    assert missing.status != unclosed.status
    assert missing.status == STATUS_MISSING
    assert unclosed.status == STATUS_UNCLOSED
    assert missing.error is None
    assert unclosed.error is not None


# --- invalid input ---------------------------------------------------------


@pytest.mark.parametrize("value", [None, 1, 1.5, b"---\n---\n", ["---"], object()])
def test_non_string_input_raises(value: object) -> None:
    with pytest.raises(FrontmatterError):
        split_frontmatter(value)  # type: ignore[arg-type]


def test_frontmatter_error_is_value_error() -> None:
    assert issubclass(FrontmatterError, ValueError)


# --- determinism and result type ------------------------------------------


def test_result_is_frozen_dataclass() -> None:
    result = split_frontmatter("---\na: 1\n---\nbody")

    assert isinstance(result, FrontmatterSplit)
    with pytest.raises(Exception):
        result.status = "other"  # type: ignore[misc]


def test_repeated_calls_are_deterministic() -> None:
    text = "---\na: 1\n---\nbody\n"
    results = [split_frontmatter(text) for _ in range(5)]

    assert all(result == results[0] for result in results)


def test_equality_of_equivalent_results() -> None:
    assert split_frontmatter("---\na: 1\n---\nb") == split_frontmatter(
        "---\na: 1\n---\nb"
    )
    assert split_frontmatter("plain") == split_frontmatter("plain")
