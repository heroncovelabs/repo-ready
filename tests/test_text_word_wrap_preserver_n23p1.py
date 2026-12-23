import unittest

from repo_ready.text_word_wrap_preserver_n23p1 import DEFAULT_WIDTH, wrap_text


class TestParagraphs(unittest.TestCase):
    def test_wraps_long_paragraph(self) -> None:
        text = "the quick brown fox jumps over the lazy dog"
        self.assertEqual(
            wrap_text(text, width=15),
            "the quick brown\nfox jumps over\nthe lazy dog",
        )

    def test_reflows_short_lines_into_one(self) -> None:
        self.assertEqual(wrap_text("alpha\nbeta\ngamma", width=40), "alpha beta gamma")

    def test_lines_never_exceed_width(self) -> None:
        text = " ".join(f"word{i}" for i in range(60))
        for line in wrap_text(text, width=20).split("\n"):
            with self.subTest(line=line):
                self.assertLessEqual(len(line), 20)

    def test_collapses_internal_whitespace(self) -> None:
        self.assertEqual(wrap_text("a   b \t c", width=20), "a b c")

    def test_default_width(self) -> None:
        text = " ".join(["abcd"] * 40)
        lines = wrap_text(text).split("\n")
        self.assertGreater(len(lines), 1)
        self.assertTrue(all(len(line) <= DEFAULT_WIDTH for line in lines))
        self.assertEqual(DEFAULT_WIDTH, 72)

    def test_indented_paragraph_keeps_indent(self) -> None:
        self.assertEqual(
            wrap_text("    one two three four", width=13),
            "    one two\n    three\n    four",
        )

    def test_exact_width_fits(self) -> None:
        self.assertEqual(wrap_text("abc def", width=7), "abc def")
        self.assertEqual(wrap_text("abc def", width=6), "abc\ndef")

    def test_long_word_is_not_split(self) -> None:
        self.assertEqual(
            wrap_text("a supercalifragilistic word", width=10),
            "a\nsupercalifragilistic\nword",
        )

    def test_hyphenated_word_is_not_split(self) -> None:
        self.assertEqual(wrap_text("well-known-thing x", width=10), "well-known-thing\nx")


class TestBlankLines(unittest.TestCase):
    def test_preserves_single_blank_line(self) -> None:
        self.assertEqual(
            wrap_text("one two\nthree\n\nfour five", width=40),
            "one two three\n\nfour five",
        )

    def test_preserves_multiple_blank_lines(self) -> None:
        self.assertEqual(wrap_text("a\n\n\n\nb", width=10), "a\n\n\n\nb")

    def test_whitespace_only_line_becomes_blank(self) -> None:
        self.assertEqual(wrap_text("a\n   \t\nb", width=10), "a\n\nb")

    def test_leading_and_trailing_blank_lines(self) -> None:
        self.assertEqual(wrap_text("\n\nword\n\n", width=10), "\n\nword\n\n")

    def test_trailing_newline_kept(self) -> None:
        self.assertEqual(wrap_text("a b\n", width=10), "a b\n")
        self.assertEqual(wrap_text("a b", width=10), "a b")

    def test_crlf_normalised(self) -> None:
        self.assertEqual(wrap_text("a\r\nb\r\n\r\nc\r\n", width=10), "a b\n\nc\n")


class TestBullets(unittest.TestCase):
    def test_bullet_hangs_wrapped_lines(self) -> None:
        self.assertEqual(
            wrap_text("- alpha beta gamma delta", width=12),
            "- alpha beta\n  gamma\n  delta",
        )

    def test_each_marker_kind(self) -> None:
        for marker in ("-", "*", "+", "1.", "12)"):
            with self.subTest(marker=marker):
                hang = " " * (len(marker) + 1)
                self.assertEqual(
                    wrap_text(f"{marker} aaa bbb", width=len(marker) + 5),
                    f"{marker} aaa\n{hang}bbb",
                )

    def test_indented_bullet_keeps_prefix(self) -> None:
        self.assertEqual(
            wrap_text("    * one two three", width=13),
            "    * one two\n      three",
        )

    def test_consecutive_bullets_stay_separate(self) -> None:
        self.assertEqual(
            wrap_text("- a\n- b\n  - c", width=20),
            "- a\n- b\n  - c",
        )

    def test_continuation_line_joins_bullet(self) -> None:
        self.assertEqual(
            wrap_text("- first part\n  second part", width=40),
            "- first part second part",
        )

    def test_unindented_line_after_bullet_starts_paragraph(self) -> None:
        self.assertEqual(
            wrap_text("- item\nplain text", width=40),
            "- item\nplain text",
        )

    def test_paragraph_followed_by_bullet(self) -> None:
        self.assertEqual(
            wrap_text("intro words\n- item one\n- item two", width=40),
            "intro words\n- item one\n- item two",
        )

    def test_multiple_spaces_after_marker_normalised(self) -> None:
        self.assertEqual(wrap_text("-    spaced", width=20), "- spaced")

    def test_marker_without_space_is_prose(self) -> None:
        self.assertEqual(wrap_text("-not\n1.5 units", width=40), "-not 1.5 units")

    def test_tab_indent_expanded(self) -> None:
        self.assertEqual(wrap_text("\t- a b", width=8), "    - a\n      b")


class TestMixedDocument(unittest.TestCase):
    def test_full_document(self) -> None:
        text = (
            "Intro paragraph that is long enough to wrap.\n"
            "\n"
            "- first bullet with several words\n"
            "  - nested bullet text here\n"
            "\n"
            "Closing line.\n"
        )
        expected = (
            "Intro paragraph that\n"
            "is long enough to\n"
            "wrap.\n"
            "\n"
            "- first bullet with\n"
            "  several words\n"
            "  - nested bullet\n"
            "    text here\n"
            "\n"
            "Closing line.\n"
        )
        self.assertEqual(wrap_text(text, width=20), expected)

    def test_deterministic_and_idempotent(self) -> None:
        text = "para one two three four five\n\n- bullet a b c d e f g\n"
        first = wrap_text(text, width=12)
        self.assertEqual(first, wrap_text(text, width=12))
        self.assertEqual(wrap_text(first, width=12), first)


class TestEdgeCases(unittest.TestCase):
    def test_empty_string(self) -> None:
        self.assertEqual(wrap_text("", width=10), "")

    def test_only_newline(self) -> None:
        self.assertEqual(wrap_text("\n", width=10), "\n")

    def test_width_one(self) -> None:
        self.assertEqual(wrap_text("a b", width=1), "a\nb")


class TestInvalidInput(unittest.TestCase):
    def test_text_must_be_str(self) -> None:
        for bad in (None, b"bytes", 3, ["a"]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                wrap_text(bad, width=10)  # type: ignore[arg-type]

    def test_width_must_be_int(self) -> None:
        for bad in (10.0, "10", None, True):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                wrap_text("a", width=bad)  # type: ignore[arg-type]

    def test_width_must_be_positive(self) -> None:
        for bad in (0, -5):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "positive"):
                wrap_text("a", width=bad)

    def test_width_too_narrow_for_bullet_prefix(self) -> None:
        with self.assertRaisesRegex(ValueError, "no room"):
            wrap_text("- a", width=2)

    def test_width_too_narrow_for_indent(self) -> None:
        with self.assertRaisesRegex(ValueError, "no room"):
            wrap_text("     a", width=5)

    def test_narrow_width_ok_for_blank_only_text(self) -> None:
        self.assertEqual(wrap_text("\n\n", width=1), "\n\n")


if __name__ == "__main__":
    unittest.main()
