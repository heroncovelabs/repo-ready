from __future__ import annotations

import dataclasses

import pytest

from repo_ready.markdown_frontmatter_splitter_c23p1 import (
    FENCE,
    FrontmatterError,
    FrontmatterSplit,
    MissingFrontmatterError,
    UnclosedFrontmatterError,
    require_frontmatter,
    split_frontmatter,
)


# --- happy paths -----------------------------------------------------------


def test_basic_frontmatter_is_extracted() -> None:
    result = split_frontmatter("---\ntitle: Hi\n---\n# Body\n")
    assert result == FrontmatterSplit(
        status="present", frontmatter="title: Hi\n", body="# Body\n"
    )


def test_fence_constant() -> None:
    assert FENCE == "---"


def test_multiple_frontmatter_lines_preserved() -> None:
    result = split_frontmatter("---\na: 1\nb: [2, 3]\n---\nbody")
    assert result.status == "present"
    assert result.frontmatter == "a: 1\nb: [2, 3]\n"
    assert result.body == "body"


def test_empty_frontmatter_block() -> None:
    result = split_frontmatter("---\n---\nbody\n")
    assert result.status == "present"
    assert result.frontmatter == ""
    assert result.body == "body\n"


def test_frontmatter_with_no_body() -> None:
    result = split_frontmatter("---\nk: v\n---")
    assert result.status == "present"
    assert result.frontmatter == "k: v\n"
    assert result.body == ""


def test_frontmatter_only_fences_no_trailing_newline_body_empty() -> None:
    result = split_frontmatter("---\n---")
    assert result == FrontmatterSplit(status="present", frontmatter="", body="")


def test_closing_fence_may_have_trailing_spaces_and_tabs() -> None:
    result = split_frontmatter("---  \nk: v\n---\t \nbody")
    assert result.status == "present"
    assert result.frontmatter == "k: v\n"
    assert result.body == "body"


def test_opening_fence_may_have_trailing_whitespace() -> None:
    result = split_frontmatter("--- \nk: v\n---\n")
    assert result.status == "present"
    assert result.frontmatter == "k: v\n"


def test_crlf_line_endings() -> None:
    result = split_frontmatter("---\r\ntitle: x\r\n---\r\nbody\r\n")
    assert result.status == "present"
    assert result.frontmatter == "title: x\r\n"
    assert result.body == "body\r\n"


def test_bom_is_ignored_before_opening_fence() -> None:
    result = split_frontmatter("\ufeff---\nk: v\n---\nbody")
    assert result.status == "present"
    assert result.frontmatter == "k: v\n"
    assert result.body == "body"


def test_first_closing_fence_wins() -> None:
    result = split_frontmatter("---\na: 1\n---\nmiddle\n---\nend")
    assert result.frontmatter == "a: 1\n"
    assert result.body == "middle\n---\nend"


def test_fence_inside_body_is_not_a_closing_fence_when_frontmatter_missing() -> None:
    text = "# Title\n---\nk: v\n---\n"
    result = split_frontmatter(text)
    assert result.status == "missing"
    assert result.body == text


def test_body_with_markdown_rule_is_preserved() -> None:
    result = split_frontmatter("---\nk: v\n---\n\n---\n\nmore")
    assert result.body == "\n---\n\nmore"


def test_lines_containing_fence_characters_are_not_fences() -> None:
    result = split_frontmatter("---\nkey: ---\n----\n---x\n---\nbody")
    assert result.status == "present"
    assert result.frontmatter == "key: ---\n----\n---x\n"
    assert result.body == "body"


def test_indented_fence_is_not_a_closing_fence() -> None:
    result = split_frontmatter("---\nk: v\n  ---\n---\nbody")
    assert result.frontmatter == "k: v\n  ---\n"
    assert result.body == "body"


def test_result_is_deterministic() -> None:
    text = "---\nk: v\n---\nbody"
    assert split_frontmatter(text) == split_frontmatter(text)


def test_result_is_frozen() -> None:
    result = split_frontmatter("---\n---\n")
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.status = "missing"  # type: ignore[misc]


# --- missing ---------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "",
        "# Just a heading\n",
        "plain text\n---\nk: v\n---\n",
        "\n---\nk: v\n---\n",
        "  ---\nk: v\n---\n",
        "--\nk: v\n--\n",
        "----\nk: v\n---\n",
        "---x\nk: v\n---\n",
        "\ufeff# heading\n",
    ],
)
def test_missing_frontmatter(text: str) -> None:
    result = split_frontmatter(text)
    assert result.status == "missing"
    assert result.frontmatter is None
    assert result.body == text


def test_missing_body_keeps_bom() -> None:
    text = "\ufeff# heading\n"
    assert split_frontmatter(text).body == text


# --- unclosed --------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "---",
        "---\n",
        "---\ntitle: x\n",
        "---\ntitle: x\n----\n",
        "---\ntitle: x\n--- extra\n",
        "---\ntitle: x\n  ---\n",
        "---\r\ntitle: x\r\n",
        "\ufeff---\ntitle: x\n",
    ],
)
def test_unclosed_frontmatter(text: str) -> None:
    result = split_frontmatter(text)
    assert result.status == "unclosed"
    assert result.frontmatter is None
    assert result.body == text


def test_unclosed_is_distinct_from_missing() -> None:
    assert split_frontmatter("---\nk: v\n").status != split_frontmatter("k: v\n").status


# --- require_frontmatter ---------------------------------------------------


def test_require_returns_present_result() -> None:
    result = require_frontmatter("---\nk: v\n---\nbody")
    assert result == FrontmatterSplit(
        status="present", frontmatter="k: v\n", body="body"
    )


def test_require_raises_missing() -> None:
    with pytest.raises(MissingFrontmatterError, match="no frontmatter block"):
        require_frontmatter("# no fence\n")


def test_require_raises_missing_for_empty_text() -> None:
    with pytest.raises(MissingFrontmatterError):
        require_frontmatter("")


def test_require_raises_unclosed() -> None:
    with pytest.raises(UnclosedFrontmatterError, match="never closed"):
        require_frontmatter("---\nk: v\n")


def test_error_hierarchy() -> None:
    assert issubclass(MissingFrontmatterError, FrontmatterError)
    assert issubclass(UnclosedFrontmatterError, FrontmatterError)
    assert issubclass(FrontmatterError, ValueError)


def test_missing_and_unclosed_are_distinguishable_by_type() -> None:
    with pytest.raises(MissingFrontmatterError):
        require_frontmatter("body")
    with pytest.raises(UnclosedFrontmatterError):
        require_frontmatter("---\nbody")
    assert not issubclass(MissingFrontmatterError, UnclosedFrontmatterError)
    assert not issubclass(UnclosedFrontmatterError, MissingFrontmatterError)


# --- invalid input ---------------------------------------------------------


@pytest.mark.parametrize("value", [None, b"---\nk: v\n---\n", 0, ["---"], 1.5])
def test_non_str_input_raises_type_error(value: object) -> None:
    with pytest.raises(TypeError, match="text must be str"):
        split_frontmatter(value)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="text must be str"):
        require_frontmatter(value)  # type: ignore[arg-type]


def test_str_subclass_is_accepted() -> None:
    class Text(str):
        pass

    result = split_frontmatter(Text("---\nk: v\n---\nbody"))
    assert result.status == "present"
    assert result.body == "body"
