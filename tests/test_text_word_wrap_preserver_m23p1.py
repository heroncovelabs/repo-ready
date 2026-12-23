import unittest

from repo_ready.text_word_wrap_preserver_m23p1 import DEFAULT_WIDTH, wrap_text


class TestParagraphWrapping(unittest.TestCase):
    def test_wraps_paragraph_greedily(self) -> None:
        self.assertEqual(
            wrap_text("the quick brown fox jumps over the lazy dog", 10),
            "the quick\nbrown fox\njumps over\nthe lazy\ndog",
        )

    def test_line_exactly_at_width_is_kept(self) -> None:
        self.assertEqual(wrap_text("aa bb cc", 8), "aa bb cc")
        self.assertEqual(wrap_text("aa bb cc", 7), "aa bb\ncc")

    def test_collapses_runs_of_inner_whitespace(self) -> None:
        self.assertEqual(wrap_text("a   b\t\tc", 20), "a b c")

    def test_short_text_is_unchanged_apart_from_whitespace(self) -> None:
        self.assertEqual(wrap_text("hello world", 80), "hello world")

    def test_long_word_is_never_split(self) -> None:
        self.assertEqual(
            wrap_text("supercalifragilistic short", 5),
            "supercalifragilistic\nshort",
        )

    def test_one_word_per_line_at_width_one(self) -> None:
        self.assertEqual(wrap_text("a bb ccc", 1), "a\nbb\nccc")

    def test_default_width_is_72(self) -> None:
        self.assertEqual(DEFAULT_WIDTH, 72)
        text = " ".join(["abcdefghij"] * 30)
        self.assertEqual(wrap_text(text), wrap_text(text, 72))
        self.assertEqual(
            wrap_text(text).split("\n"),
            [" ".join(["abcdefghij"] * 6)] * 5,
        )

    def test_every_line_respects_width_unless_single_long_word(self) -> None:
        text = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda"
        for width in range(4, 30):
            for line in wrap_text(text, width).split("\n"):
                self.assertTrue(
                    len(line) <= width or " " not in line,
                    f"{line!r} exceeds width {width}",
                )

    def test_wrapping_is_idempotent(self) -> None:
        text = "one two three four five six seven eight nine ten eleven"
        once = wrap_text(text, 13)
        self.assertEqual(wrap_text(once, 13), once)

    def test_output_is_deterministic(self) -> None:
        text = "- a b c d\n  e f g\n\nh i j k l m"
        self.assertEqual(wrap_text(text, 7), wrap_text(text, 7))


class TestBlankLines(unittest.TestCase):
    def test_single_blank_line_separates_paragraphs(self) -> None:
        self.assertEqual(
            wrap_text("alpha beta gamma\n\ndelta epsilon", 11),
            "alpha beta\ngamma\n\ndelta\nepsilon",
        )

    def test_multiple_blank_lines_are_preserved(self) -> None:
        self.assertEqual(wrap_text("a\n\n\nb", 10), "a\n\n\nb")

    def test_whitespace_only_line_becomes_empty(self) -> None:
        self.assertEqual(wrap_text("a\n   \t \nb", 10), "a\n\nb")

    def test_leading_and_trailing_blank_lines_are_preserved(self) -> None:
        self.assertEqual(wrap_text("\n\nx\n\n", 10), "\n\nx\n\n")

    def test_trailing_newline_is_preserved(self) -> None:
        self.assertEqual(wrap_text("a b c d\n", 3), "a b\nc d\n")

    def test_no_trailing_newline_is_not_added(self) -> None:
        self.assertEqual(wrap_text("a b c d", 3), "a b\nc d")

    def test_crlf_line_endings_fold_to_lf(self) -> None:
        self.assertEqual(wrap_text("a b\r\n\r\nc", 10), "a b\n\nc")

    def test_empty_and_newline_only_inputs(self) -> None:
        self.assertEqual(wrap_text(""), "")
        self.assertEqual(wrap_text("\n"), "\n")


class TestBullets(unittest.TestCase):
    def test_dash_bullet_continuation_aligns_with_text(self) -> None:
        self.assertEqual(
            wrap_text("- alpha beta gamma", 12),
            "- alpha beta\n  gamma",
        )

    def test_star_and_plus_markers(self) -> None:
        self.assertEqual(wrap_text("* one two", 6), "* one\n  two")
        self.assertEqual(wrap_text("+ one two", 6), "+ one\n  two")

    def test_indented_bullet_keeps_its_indent(self) -> None:
        self.assertEqual(
            wrap_text("  * one two three", 9),
            "  * one\n    two\n    three",
        )

    def test_numbered_bullets_with_dot_and_paren(self) -> None:
        self.assertEqual(wrap_text("1. alpha beta", 8), "1. alpha\n   beta")
        self.assertEqual(wrap_text("12) alpha beta", 9), "12) alpha\n    beta")

    def test_consecutive_bullets_are_separate_items(self) -> None:
        self.assertEqual(
            wrap_text("- one two\n- three four", 8),
            "- one\n  two\n- three\n  four",
        )

    def test_lazy_continuation_joins_bullet(self) -> None:
        self.assertEqual(
            wrap_text("- item one\ncontinued text", 40),
            "- item one continued text",
        )

    def test_blank_line_ends_bullet_item(self) -> None:
        self.assertEqual(
            wrap_text("- one two\n\nthree four", 7),
            "- one\n  two\n\nthree\nfour",
        )

    def test_bullet_with_no_text_is_kept(self) -> None:
        self.assertEqual(wrap_text("-", 10), "-")
        self.assertEqual(wrap_text("- ", 10), "-")

    def test_bullets_and_paragraph_mixed(self) -> None:
        text = "Intro words here.\n- first item text\n- second\n\nClosing line"
        self.assertEqual(
            wrap_text(text, 12),
            "Intro words\nhere.\n- first item\n  text\n- second\n\nClosing line",
        )

    def test_horizontal_rule_is_not_a_bullet(self) -> None:
        self.assertEqual(wrap_text("---\nabc", 10), "--- abc")

    def test_tab_indent_is_preserved(self) -> None:
        self.assertEqual(wrap_text("\tindented tab text", 12), "\tindented\n\ttab text")


class TestIndentedParagraphs(unittest.TestCase):
    def test_paragraph_indent_applies_to_continuations(self) -> None:
        self.assertEqual(
            wrap_text("   alpha beta gamma", 10),
            "   alpha\n   beta\n   gamma",
        )


class TestInvalidInput(unittest.TestCase):
    def test_rejects_non_string_text(self) -> None:
        for value in (None, b"bytes", 3, ["a"]):
            with self.subTest(value=value), self.assertRaises(TypeError):
                wrap_text(value)  # type: ignore[arg-type]

    def test_rejects_non_int_width(self) -> None:
        for width in (None, "10", 10.0, True, False):
            with self.subTest(width=width), self.assertRaises(TypeError):
                wrap_text("a b", width)  # type: ignore[arg-type]

    def test_rejects_width_below_one(self) -> None:
        for width in (0, -1, -100):
            with self.subTest(width=width), self.assertRaises(ValueError):
                wrap_text("a b", width)


if __name__ == "__main__":
    unittest.main()
