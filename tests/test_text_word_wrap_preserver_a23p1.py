import unittest

from repo_ready.text_word_wrap_preserver_a23p1 import wrap_text


class TestWrapTextParagraphs(unittest.TestCase):
    def test_greedy_wrap_at_width(self) -> None:
        self.assertEqual(wrap_text("aaa bbb ccc", 7), "aaa bbb\nccc")

    def test_exact_fit_is_kept_on_one_line(self) -> None:
        self.assertEqual(wrap_text("aaa bbb", 7), "aaa bbb")

    def test_short_paragraph_unchanged(self) -> None:
        self.assertEqual(wrap_text("hello world"), "hello world")

    def test_joins_consecutive_lines_of_paragraph(self) -> None:
        self.assertEqual(wrap_text("alpha\nbeta\ngamma", 80), "alpha beta gamma")

    def test_collapses_extra_inner_whitespace(self) -> None:
        self.assertEqual(wrap_text("a   b\tc", 80), "a b c")

    def test_default_width_is_80(self) -> None:
        text = " ".join(["abcdefghij"] * 8)
        expected = " ".join(["abcdefghij"] * 7) + "\nabcdefghij"
        self.assertEqual(wrap_text(text), expected)

    def test_overlong_word_kept_whole(self) -> None:
        self.assertEqual(wrap_text("supercalifragilistic x", 5), "supercalifragilistic\nx")

    def test_indent_kept_on_every_wrapped_line(self) -> None:
        self.assertEqual(
            wrap_text("   alpha beta gamma", 13),
            "   alpha beta\n   gamma",
        )

    def test_wrap_is_idempotent(self) -> None:
        once = wrap_text("one two three four five six seven", 10)
        self.assertEqual(wrap_text(once, 10), once)


class TestWrapTextBlankLines(unittest.TestCase):
    def test_blank_line_between_paragraphs_preserved(self) -> None:
        self.assertEqual(wrap_text("a\n\nb"), "a\n\nb")

    def test_whitespace_only_line_becomes_empty(self) -> None:
        self.assertEqual(wrap_text("a\n   \nb"), "a\n\nb")

    def test_multiple_blank_lines_preserved(self) -> None:
        self.assertEqual(wrap_text("a\n\n\nb"), "a\n\n\nb")

    def test_blank_line_separates_paragraph_wrapping(self) -> None:
        self.assertEqual(wrap_text("aa bb\n\ncc dd", 5), "aa bb\n\ncc dd")


class TestWrapTextBullets(unittest.TestCase):
    def test_bullet_wrapped_with_hanging_indent(self) -> None:
        self.assertEqual(
            wrap_text("- one two three four", 10),
            "- one two\n  three\n  four",
        )

    def test_star_and_plus_markers(self) -> None:
        self.assertEqual(wrap_text("* alpha beta", 8), "* alpha\n  beta")
        self.assertEqual(wrap_text("+ alpha beta", 8), "+ alpha\n  beta")

    def test_numbered_marker_hanging_indent(self) -> None:
        self.assertEqual(wrap_text("1. alpha beta", 8), "1. alpha\n   beta")
        self.assertEqual(wrap_text("2) alpha beta", 8), "2) alpha\n   beta")

    def test_indented_bullet_keeps_indent(self) -> None:
        self.assertEqual(
            wrap_text("  - alpha beta", 9),
            "  - alpha\n    beta",
        )

    def test_bullet_continuation_lines_join_item(self) -> None:
        self.assertEqual(wrap_text("- alpha\n  beta"), "- alpha beta")

    def test_bullets_are_separate_items(self) -> None:
        self.assertEqual(
            wrap_text("- alpha\n- beta"),
            "- alpha\n- beta",
        )

    def test_blank_line_ends_bullet_item(self) -> None:
        self.assertEqual(wrap_text("- a\n\n  b"), "- a\n\n  b")

    def test_bare_marker_kept(self) -> None:
        self.assertEqual(wrap_text("-"), "-")

    def test_emphasis_is_not_a_bullet(self) -> None:
        self.assertEqual(wrap_text("*emphasis* word", 80), "*emphasis* word")

    def test_decimal_number_is_not_a_bullet(self) -> None:
        self.assertEqual(wrap_text("1.5 apples", 80), "1.5 apples")

    def test_paragraph_before_bullet_is_wrapped_separately(self) -> None:
        self.assertEqual(
            wrap_text("intro text here\n- item"),
            "intro text here\n- item",
        )


class TestWrapTextEdgeCases(unittest.TestCase):
    def test_empty_string(self) -> None:
        self.assertEqual(wrap_text(""), "")

    def test_trailing_newline_preserved(self) -> None:
        self.assertEqual(wrap_text("hello   \n"), "hello\n")

    def test_trailing_whitespace_removed(self) -> None:
        self.assertEqual(wrap_text("abc  "), "abc")

    def test_only_blank_lines(self) -> None:
        self.assertEqual(wrap_text("\n  \n"), "\n\n")


class TestWrapTextErrors(unittest.TestCase):
    def test_width_below_one_rejected(self) -> None:
        for bad in (0, -5):
            with self.subTest(width=bad), self.assertRaises(ValueError):
                wrap_text("abc", bad)

    def test_non_integer_width_rejected(self) -> None:
        for bad in ("80", 8.5, None, True):
            with self.subTest(width=bad), self.assertRaises(ValueError):
                wrap_text("abc", bad)  # type: ignore[arg-type]

    def test_non_string_text_rejected(self) -> None:
        for bad in (None, 5, ["a"]):
            with self.subTest(text=bad), self.assertRaises(ValueError):
                wrap_text(bad, 80)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
