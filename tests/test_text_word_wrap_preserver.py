import unittest

from repo_ready.text_word_wrap_preserver import DEFAULT_WIDTH, wrap_preserving_layout


class TestParagraphWrapping(unittest.TestCase):
    def test_long_paragraph_wraps_within_width(self) -> None:
        text = "alpha beta gamma delta epsilon zeta eta theta"
        result = wrap_preserving_layout(text, 12)
        self.assertEqual(result, "alpha beta\ngamma delta\nepsilon zeta\neta theta")
        for line in result.split("\n"):
            self.assertLessEqual(len(line), 12)

    def test_line_exactly_at_width_is_not_broken(self) -> None:
        self.assertEqual(wrap_preserving_layout("abc def", 7), "abc def")

    def test_line_one_over_width_is_broken(self) -> None:
        self.assertEqual(wrap_preserving_layout("abc def", 6), "abc\ndef")

    def test_short_paragraph_is_unchanged(self) -> None:
        self.assertEqual(wrap_preserving_layout("hello world"), "hello world")

    def test_multiple_source_lines_are_joined_into_one_paragraph(self) -> None:
        text = "one two\nthree four"
        self.assertEqual(wrap_preserving_layout(text, 80), "one two three four")

    def test_internal_whitespace_is_collapsed(self) -> None:
        self.assertEqual(wrap_preserving_layout("a   b\t c", 80), "a b c")

    def test_default_width_is_used_when_omitted(self) -> None:
        self.assertEqual(DEFAULT_WIDTH, 80)
        words = ["word"] * 30
        text = " ".join(words)
        result = wrap_preserving_layout(text)
        for line in result.split("\n"):
            self.assertLessEqual(len(line), DEFAULT_WIDTH)
        self.assertEqual(result.split(), words)

    def test_paragraph_indent_is_kept_on_every_line(self) -> None:
        text = "    alpha beta gamma delta"
        result = wrap_preserving_layout(text, 13)
        self.assertEqual(result, "    alpha\n    beta\n    gamma\n    delta")


class TestBlankLines(unittest.TestCase):
    def test_blank_line_separates_paragraphs(self) -> None:
        text = "first para\n\nsecond para"
        self.assertEqual(wrap_preserving_layout(text, 80), "first para\n\nsecond para")

    def test_multiple_blank_lines_are_preserved(self) -> None:
        text = "a\n\n\n\nb"
        self.assertEqual(wrap_preserving_layout(text, 80), "a\n\n\n\nb")

    def test_whitespace_only_lines_become_empty(self) -> None:
        text = "a\n   \nb"
        self.assertEqual(wrap_preserving_layout(text, 80), "a\n\nb")

    def test_paragraphs_wrap_independently(self) -> None:
        text = "aaa bbb ccc\n\nddd eee fff"
        self.assertEqual(
            wrap_preserving_layout(text, 7),
            "aaa bbb\nccc\n\nddd eee\nfff",
        )


class TestBulletPreservation(unittest.TestCase):
    def test_dash_bullet_continuation_aligns_under_text(self) -> None:
        text = "- alpha beta gamma delta"
        self.assertEqual(
            wrap_preserving_layout(text, 12),
            "- alpha beta\n  gamma\n  delta",
        )

    def test_star_and_plus_markers(self) -> None:
        self.assertEqual(wrap_preserving_layout("* alpha beta", 8), "* alpha\n  beta")
        self.assertEqual(wrap_preserving_layout("+ alpha beta", 8), "+ alpha\n  beta")

    def test_ordered_markers(self) -> None:
        self.assertEqual(wrap_preserving_layout("1. alpha beta", 8), "1. alpha\n   beta")
        self.assertEqual(wrap_preserving_layout("10) alpha beta", 9), "10) alpha\n    beta")

    def test_indented_bullet_prefix_is_preserved(self) -> None:
        text = "   - alpha beta gamma"
        self.assertEqual(
            wrap_preserving_layout(text, 12),
            "   - alpha\n     beta\n     gamma",
        )

    def test_nested_bullets_keep_their_own_indents(self) -> None:
        text = "- outer item text\n  - inner item text"
        result = wrap_preserving_layout(text, 14)
        self.assertEqual(result, "- outer item\n  text\n  - inner item\n    text")

    def test_consecutive_bullets_stay_separate(self) -> None:
        text = "- one\n- two"
        self.assertEqual(wrap_preserving_layout(text, 80), "- one\n- two")

    def test_bullet_continuation_lines_are_joined(self) -> None:
        text = "- alpha\n  beta gamma"
        self.assertEqual(wrap_preserving_layout(text, 80), "- alpha beta gamma")

    def test_unindented_line_after_bullet_starts_new_paragraph(self) -> None:
        text = "- item text\nplain text"
        self.assertEqual(wrap_preserving_layout(text, 80), "- item text\nplain text")

    def test_bullet_without_body_is_kept(self) -> None:
        self.assertEqual(wrap_preserving_layout("- \nnext", 80), "-\nnext")

    def test_dash_without_gap_is_not_a_bullet(self) -> None:
        self.assertEqual(wrap_preserving_layout("-5 degrees today", 80), "-5 degrees today")

    def test_bullet_wrapping_preserves_word_count(self) -> None:
        words = ["w{}".format(i) for i in range(20)]
        text = "- " + " ".join(words)
        result = wrap_preserving_layout(text, 15)
        self.assertEqual(result.split()[1:], words)
        self.assertTrue(result.startswith("- "))


class TestTrailingNewlines(unittest.TestCase):
    def test_trailing_newline_is_kept(self) -> None:
        self.assertEqual(wrap_preserving_layout("alpha beta\n", 80), "alpha beta\n")

    def test_no_trailing_newline_is_not_added(self) -> None:
        self.assertEqual(wrap_preserving_layout("alpha beta", 80), "alpha beta")

    def test_trailing_blank_line_is_kept(self) -> None:
        self.assertEqual(wrap_preserving_layout("alpha\n\n", 80), "alpha\n\n")

    def test_single_newline_input(self) -> None:
        self.assertEqual(wrap_preserving_layout("\n", 80), "\n")

    def test_empty_input_returns_empty(self) -> None:
        self.assertEqual(wrap_preserving_layout("", 80), "")


class TestEdgeCases(unittest.TestCase):
    def test_overlong_word_is_not_split(self) -> None:
        url = "https://example.com/a/very/long/path/segment"
        self.assertEqual(wrap_preserving_layout(url, 10), url)

    def test_overlong_word_gets_its_own_line(self) -> None:
        url = "https://example.com/a/very/long/path"
        result = wrap_preserving_layout("see " + url + " now", 10)
        self.assertEqual(result, "see\n" + url + "\nnow")

    def test_width_one_places_one_word_per_line(self) -> None:
        self.assertEqual(wrap_preserving_layout("ab cd ef", 1), "ab\ncd\nef")

    def test_fenced_code_block_is_untouched(self) -> None:
        text = "intro words here\n```\n  code   with    spaces that is long\n```\nafter words"
        result = wrap_preserving_layout(text, 10)
        self.assertEqual(
            result,
            "intro\nwords here\n```\n  code   with    spaces that is long\n```\nafter\nwords",
        )

    def test_tilde_fence_is_untouched(self) -> None:
        text = "~~~\n- not   a bullet\n~~~"
        self.assertEqual(wrap_preserving_layout(text, 5), text)

    def test_unclosed_fence_runs_to_end(self) -> None:
        text = "```\nlong code line that should stay put"
        self.assertEqual(wrap_preserving_layout(text, 5), text)

    def test_output_is_deterministic(self) -> None:
        text = "- alpha beta\n\nsome more words here"
        self.assertEqual(
            wrap_preserving_layout(text, 9),
            wrap_preserving_layout(text, 9),
        )

    def test_wrapping_is_idempotent(self) -> None:
        text = "- alpha beta gamma delta\n\n  indented paragraph with several words\n"
        once = wrap_preserving_layout(text, 12)
        self.assertEqual(wrap_preserving_layout(once, 12), once)

    def test_unicode_is_counted_by_characters(self) -> None:
        self.assertEqual(wrap_preserving_layout("héllo wörld", 5), "héllo\nwörld")


class TestInvalidInput(unittest.TestCase):
    def test_zero_width_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            wrap_preserving_layout("text", 0)

    def test_negative_width_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            wrap_preserving_layout("text", -5)

    def test_float_width_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            wrap_preserving_layout("text", 10.0)  # type: ignore[arg-type]

    def test_string_width_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            wrap_preserving_layout("text", "10")  # type: ignore[arg-type]

    def test_bool_width_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            wrap_preserving_layout("text", True)  # type: ignore[arg-type]

    def test_none_text_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            wrap_preserving_layout(None, 80)  # type: ignore[arg-type]

    def test_bytes_text_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            wrap_preserving_layout(b"text", 80)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
