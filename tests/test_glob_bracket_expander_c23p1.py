from __future__ import annotations

import pytest

from repo_ready.glob_bracket_expander_c23p1 import (
    DEFAULT_MAX_EXPANSIONS,
    BraceExpansionError,
    expand_braces,
)


# --- happy paths -----------------------------------------------------------


def test_no_braces_returns_pattern_unchanged() -> None:
    assert expand_braces("src/*.py") == ["src/*.py"]


def test_empty_pattern_returns_single_empty_string() -> None:
    assert expand_braces("") == [""]


def test_comma_alternatives_keep_order() -> None:
    assert expand_braces("{b,a,c}") == ["b", "a", "c"]


def test_comma_alternatives_with_prefix_and_suffix() -> None:
    assert expand_braces("pre-{x,y}-post") == ["pre-x-post", "pre-y-post"]


def test_integer_sequence_ascending() -> None:
    assert expand_braces("f{1..5}") == ["f1", "f2", "f3", "f4", "f5"]


def test_integer_sequence_descending() -> None:
    assert expand_braces("{3..1}") == ["3", "2", "1"]


def test_integer_sequence_with_step() -> None:
    assert expand_braces("{1..10..3}") == ["1", "4", "7", "10"]


def test_integer_sequence_negative_step_uses_direction_of_bounds() -> None:
    assert expand_braces("{1..7..-3}") == ["1", "4", "7"]
    assert expand_braces("{7..1..-3}") == ["7", "4", "1"]


def test_integer_sequence_negative_bounds() -> None:
    assert expand_braces("{-2..1}") == ["-2", "-1", "0", "1"]


def test_integer_sequence_single_value() -> None:
    assert expand_braces("v{4..4}") == ["v4"]


def test_zero_padded_sequence() -> None:
    assert expand_braces("{01..03}") == ["01", "02", "03"]


def test_zero_padded_sequence_width_from_wider_bound() -> None:
    assert expand_braces("{8..10}") == ["8", "9", "10"]
    assert expand_braces("{08..10}") == ["08", "09", "10"]


def test_zero_bound_alone_is_not_zero_padded() -> None:
    assert expand_braces("{0..2}") == ["0", "1", "2"]


def test_letter_sequence_ascending() -> None:
    assert expand_braces("{a..e}") == ["a", "b", "c", "d", "e"]


def test_letter_sequence_descending_and_step() -> None:
    assert expand_braces("{E..A..2}") == ["E", "C", "A"]


def test_letter_sequence_single_letter() -> None:
    assert expand_braces("{q..q}") == ["q"]


def test_multiple_groups_leftmost_varies_slowest() -> None:
    assert expand_braces("{a,b}{1,2}") == ["a1", "a2", "b1", "b2"]


def test_mixed_groups_cartesian_product() -> None:
    assert expand_braces("x.{py,md}.{1..2}") == [
        "x.py.1",
        "x.py.2",
        "x.md.1",
        "x.md.2",
    ]


def test_empty_alternative_is_allowed() -> None:
    assert expand_braces("a{,b}") == ["a", "ab"]
    assert expand_braces("{,}") == ["", ""]


def test_single_alternative_without_comma_is_literal() -> None:
    assert expand_braces("{a}") == ["{a}"]


def test_empty_braces_are_literal() -> None:
    assert expand_braces("{}") == ["{}"]


def test_literal_braces_mixed_with_real_group() -> None:
    assert expand_braces("{a}{x,y}") == ["{a}x", "{a}y"]


def test_group_body_with_glob_characters_is_kept_verbatim() -> None:
    assert expand_braces("{*.py,src/**}") == ["*.py", "src/**"]


def test_result_is_a_list_of_str() -> None:
    result = expand_braces("{a,b}")
    assert isinstance(result, list)
    assert all(isinstance(item, str) for item in result)


def test_output_is_deterministic_across_calls() -> None:
    assert expand_braces("{1..4}{a,b}") == expand_braces("{1..4}{a,b}")


def test_default_limit_is_applied() -> None:
    assert DEFAULT_MAX_EXPANSIONS == 1000
    assert len(expand_braces("{1..1000}")) == 1000
    with pytest.raises(BraceExpansionError):
        expand_braces("{1..1001}")


# --- expansion count limit -------------------------------------------------


def test_limit_equal_to_count_is_allowed() -> None:
    assert len(expand_braces("{a,b}{1,2}", max_expansions=4)) == 4


def test_limit_exceeded_raises() -> None:
    with pytest.raises(BraceExpansionError, match="max_expansions=3"):
        expand_braces("{a,b}{1,2}", max_expansions=3)


def test_limit_checked_before_materialising_large_sequence() -> None:
    with pytest.raises(BraceExpansionError):
        expand_braces("{1..100000000000}", max_expansions=10)


def test_limit_applies_to_product_of_groups() -> None:
    with pytest.raises(BraceExpansionError):
        expand_braces("{1..10}{1..10}{1..10}", max_expansions=999)
    assert len(expand_braces("{1..10}{1..10}{1..10}", max_expansions=1000)) == 1000


def test_limit_of_one_allows_plain_pattern() -> None:
    assert expand_braces("plain", max_expansions=1) == ["plain"]


def test_limit_of_one_rejects_any_real_group() -> None:
    with pytest.raises(BraceExpansionError):
        expand_braces("{a,b}", max_expansions=1)


# --- error paths ------------------------------------------------------------


@pytest.mark.parametrize(
    "pattern",
    ["{a,b", "x{1..3", "{", "{{a,b}}"],
)
def test_unbalanced_or_nested_braces_raise(pattern: str) -> None:
    with pytest.raises(BraceExpansionError):
        expand_braces(pattern)


@pytest.mark.parametrize("pattern", ["a}", "}", "{a,b}}", "x}{y,z}"])
def test_stray_closing_brace_raises(pattern: str) -> None:
    with pytest.raises(BraceExpansionError, match="unmatched '}'"):
        expand_braces(pattern)


def test_unclosed_brace_message_mentions_position() -> None:
    with pytest.raises(BraceExpansionError, match="unmatched '{' at position 2"):
        expand_braces("ab{cd")


def test_nested_group_raises() -> None:
    with pytest.raises(BraceExpansionError, match="nested"):
        expand_braces("{a,{b,c}}")


def test_nested_sequence_raises() -> None:
    with pytest.raises(BraceExpansionError, match="nested"):
        expand_braces("{{1..2},x}")


@pytest.mark.parametrize("pattern", ["{1..}", "{..5}", "{1..2..}", "{a..}", "{1...3}", "{ab..c}"])
def test_malformed_sequence_raises(pattern: str) -> None:
    with pytest.raises(BraceExpansionError, match="invalid sequence"):
        expand_braces(pattern)


def test_zero_step_raises() -> None:
    with pytest.raises(BraceExpansionError, match="non-zero"):
        expand_braces("{1..5..0}")


def test_negative_zero_step_raises() -> None:
    with pytest.raises(BraceExpansionError, match="non-zero"):
        expand_braces("{a..c..-0}")


def test_brace_error_is_value_error() -> None:
    assert issubclass(BraceExpansionError, ValueError)
    with pytest.raises(ValueError):
        expand_braces("{")


def test_non_string_pattern_raises_type_error() -> None:
    with pytest.raises(TypeError, match="pattern must be str"):
        expand_braces(None)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="pattern must be str"):
        expand_braces(b"{a,b}")  # type: ignore[arg-type]


@pytest.mark.parametrize("limit", [1.0, "10", None])
def test_non_int_limit_raises_type_error(limit: object) -> None:
    with pytest.raises(TypeError, match="max_expansions must be int"):
        expand_braces("{a,b}", max_expansions=limit)  # type: ignore[arg-type]


def test_bool_limit_raises_type_error() -> None:
    with pytest.raises(TypeError, match="max_expansions must be int"):
        expand_braces("{a,b}", max_expansions=True)  # type: ignore[arg-type]


@pytest.mark.parametrize("limit", [0, -1, -1000])
def test_non_positive_limit_raises_value_error(limit: int) -> None:
    with pytest.raises(ValueError, match="at least 1"):
        expand_braces("{a,b}", max_expansions=limit)


def test_limit_is_keyword_only() -> None:
    with pytest.raises(TypeError):
        expand_braces("{a,b}", 5)  # type: ignore[misc]
