import pytest

from repo_ready.text_word_wrap_preserver_a23p1_d23m2_136 import wrap_text


def test_simple_wrap_breaks_when_line_would_exceed_width() -> None:
    assert wrap_text("hello world", 5) == "hello\nworld"


def test_line_exactly_at_width_is_kept() -> None:
    assert wrap_text("aaa bbb ccc", 7) == "aaa bbb\nccc"


def test_short_paragraph_unchanged() -> None:
    assert wrap_text("short text", 80) == "short text"


def test_multiple_spaces_collapse_inside_paragraph() -> None:
    assert wrap_text("a    b\t c", 10) == "a b c"


def test_blank_line_between_paragraphs_preserved() -> None:
    assert wrap_text("one two\n\nthree four", 7) == "one two\n\nthree\nfour"


def test_whitespace_only_line_becomes_empty_line() -> None:
    assert wrap_text("a\n   \nb", 10) == "a\n\nb"


def test_multiple_blank_lines_preserved() -> None:
    assert wrap_text("a\n\n\nb", 10) == "a\n\n\nb"


def test_empty_input_returns_empty_string() -> None:
    assert wrap_text("", 10) == ""


def test_trailing_newline_preserved() -> None:
    assert wrap_text("a b\n", 3) == "a b\n"


def test_long_word_placed_alone_on_its_line() -> None:
    assert wrap_text("supercalifragilistic x", 5) == "supercalifragilistic\nx"


def test_prose_indent_kept_on_every_wrapped_line() -> None:
    assert wrap_text("  alpha beta gamma", 10) == "  alpha\n  beta\n  gamma"


def test_bullet_prefix_kept_and_continuation_aligned() -> None:
    assert wrap_text("- apple banana cherry", 15) == "- apple banana\n  cherry"


def test_bullet_continuation_lines_are_joined() -> None:
    assert wrap_text("- one two\n  three", 20) == "- one two three"


def test_consecutive_bullets_stay_separate() -> None:
    assert wrap_text("* a\n* b", 10) == "* a\n* b"


def test_indented_numbered_bullet_alignment() -> None:
    assert wrap_text("  1. first item here", 12) == "  1. first\n     item\n     here"


def test_bullet_followed_by_blank_line_then_prose() -> None:
    assert wrap_text("- x\n\ny z", 10) == "- x\n\ny z"


def test_bullet_with_no_text_keeps_marker() -> None:
    assert wrap_text("- ", 10) == "-"


def test_numbers_without_marker_are_prose() -> None:
    assert wrap_text("2024 was good", 8) == "2024 was\ngood"


def test_width_one_puts_each_word_on_own_line() -> None:
    assert wrap_text("a b c", 1) == "a\nb\nc"


def test_text_must_be_str() -> None:
    with pytest.raises(TypeError):
        wrap_text(None, 10)  # type: ignore[arg-type]


def test_width_must_be_int() -> None:
    with pytest.raises(TypeError):
        wrap_text("abc", "10")  # type: ignore[arg-type]


def test_width_must_not_be_bool() -> None:
    with pytest.raises(TypeError):
        wrap_text("abc", True)  # type: ignore[arg-type]


def test_width_zero_rejected() -> None:
    with pytest.raises(ValueError):
        wrap_text("abc", 0)


def test_negative_width_rejected() -> None:
    with pytest.raises(ValueError):
        wrap_text("abc", -3)
