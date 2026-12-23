import unittest

from repo_ready.text_word_wrap_preserver_a23p1_d23m2_016 import wrap_text


class TestParagraphs(unittest.TestCase):
    def test_wraps_single_paragraph(self) -> None:
        text = "the quick brown fox jumps over the lazy dog"
        self.assertEqual(
            wrap_text(text, 15),
            "the quick brown\nfox jumps over\nthe lazy dog",
        )

    def test_short_paragraph_unchanged(self) -> None:
        self.assertEqual(wrap_text("hello world", 80), "hello world")

    def test_joins_lines_within_paragraph(self) -> None:
        text = "one\ntwo\nthree four"
        self.assertEqual(wrap_text(text, 80), "one two three four")

    def test_collapses_internal_whitespace(self) -> None:
        self.assertEqual(wrap_text("a   b \t c", 80), "a b c")

    def test_exact_width_fits(self) -> None:
        self.assertEqual(wrap_text("abcde fghij", 11), "abcde fghij")
        self.assertEqual(wrap_text("abcde fghij", 10), "abcde\nfghij")

    def test_no_line_exceeds_width(self) -> None:
        text = " ".join(f"word{i}" for i in range(50))
        for line in wrap_text(text, 23).splitlines():
            self.assertLessEqual(len(line), 23)

    def test_indented_paragraph_keeps_indent(self) -> None:
        text = "    alpha beta gamma delta"
        self.assertEqual(wrap_text(text, 16), "    alpha beta\n    gamma delta")

    def test_long_word_not_broken(self) -> None:
        text = "a supercalifragilistic word"
        self.assertEqual(wrap_text(text, 10), "a\nsupercalifragilistic\nword")

    def test_hyphenated_word_not_split(self) -> None:
        self.assertEqual(wrap_text("aa well-known", 9), "aa\nwell-known")

    def test_tabs_expanded_in_indent(self) -> None:
        self.assertEqual(wrap_text("\talpha beta", 12), "    alpha\n    beta")


class TestBlankLines(unittest.TestCase):
    def test_blank_line_separates_paragraphs(self) -> None:
        text = "first para here\n\nsecond para here"
        self.assertEqual(
            wrap_text(text, 11),
            "first para\nhere\n\nsecond para\nhere",
        )

    def test_multiple_blank_lines_preserved(self) -> None:
        self.assertEqual(wrap_text("a\n\n\n\nb", 10), "a\n\n\n\nb")

    def test_whitespace_only_line_becomes_empty(self) -> None:
        self.assertEqual(wrap_text("a\n   \t\nb", 10), "a\n\nb")

    def test_leading_and_trailing_blank_lines(self) -> None:
        self.assertEqual(wrap_text("\n\na\n\n", 10), "\n\na\n\n")

    def test_trailing_newline_preserved(self) -> None:
        self.assertEqual(wrap_text("a b c\n", 3), "a b\nc\n")
        self.assertEqual(wrap_text("a b c", 3), "a b\nc")

    def test_crlf_line_endings_normalised(self) -> None:
        self.assertEqual(wrap_text("a\r\n\r\nb\r\n", 10), "a\n\nb\n")


class TestBullets(unittest.TestCase):
    def test_bullet_hanging_indent(self) -> None:
        text = "- alpha beta gamma delta"
        self.assertEqual(wrap_text(text, 13), "- alpha beta\n  gamma delta")

    def test_each_bullet_is_separate_block(self) -> None:
        text = "- one\n- two\n* three\n+ four"
        self.assertEqual(wrap_text(text, 80), text)

    def test_indented_bullet_prefix_preserved(self) -> None:
        text = "  * alpha beta gamma"
        self.assertEqual(wrap_text(text, 14), "  * alpha beta\n    gamma")

    def test_numbered_bullets(self) -> None:
        text = "1. alpha beta gamma\n10) delta epsilon"
        self.assertEqual(
            wrap_text(text, 12),
            "1. alpha\n   beta\n   gamma\n10) delta\n    epsilon",
        )

    def test_deeper_indented_line_continues_bullet(self) -> None:
        text = "- alpha\n  beta gamma"
        self.assertEqual(wrap_text(text, 80), "- alpha beta gamma")

    def test_unindented_line_after_bullet_starts_paragraph(self) -> None:
        text = "- alpha\nbeta gamma"
        self.assertEqual(wrap_text(text, 80), "- alpha\nbeta gamma")

    def test_nested_bullets(self) -> None:
        text = "- outer item text\n  - inner item text"
        self.assertEqual(
            wrap_text(text, 12),
            "- outer item\n  text\n  - inner\n    item\n    text",
        )

    def test_bullet_after_paragraph_starts_new_block(self) -> None:
        text = "intro text\n- item"
        self.assertEqual(wrap_text(text, 80), "intro text\n- item")

    def test_marker_without_space_is_prose(self) -> None:
        self.assertEqual(wrap_text("-dash\n*star", 80), "-dash *star")

    def test_bare_marker_is_prose(self) -> None:
        self.assertEqual(wrap_text("text\n-", 80), "text -")

    def test_bullet_long_word_stays_on_own_line(self) -> None:
        self.assertEqual(
            wrap_text("- a extraordinarily", 8),
            "- a\n  extraordinarily",
        )

    def test_bullets_and_blank_lines(self) -> None:
        text = "Intro words here.\n\n- first item\n\n- second item"
        self.assertEqual(
            wrap_text(text, 11),
            "Intro words\nhere.\n\n- first\n  item\n\n- second\n  item",
        )


class TestEdgeCases(unittest.TestCase):
    def test_empty_string(self) -> None:
        self.assertEqual(wrap_text("", 10), "")

    def test_single_newline(self) -> None:
        self.assertEqual(wrap_text("\n", 10), "\n")

    def test_width_one(self) -> None:
        self.assertEqual(wrap_text("a b", 1), "a\nb")

    def test_deterministic(self) -> None:
        text = "- alpha beta gamma\n\n  indented prose that wraps around"
        self.assertEqual(wrap_text(text, 10), wrap_text(text, 10))

    def test_idempotent(self) -> None:
        text = "para one goes on and on\n\n- bullet item that wraps\n  - nested one"
        once = wrap_text(text, 12)
        self.assertEqual(wrap_text(once, 12), once)


class TestInvalidInput(unittest.TestCase):
    def test_text_must_be_str(self) -> None:
        for bad in (None, b"bytes", 3, ["a"]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                wrap_text(bad, 10)  # type: ignore[arg-type]

    def test_width_must_be_int(self) -> None:
        for bad in (10.0, "10", None, True):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                wrap_text("text", bad)  # type: ignore[arg-type]

    def test_width_must_be_positive(self) -> None:
        for bad in (0, -5):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "at least 1"):
                wrap_text("text", bad)

    def test_width_too_narrow_for_bullet_prefix(self) -> None:
        with self.assertRaisesRegex(ValueError, "no room"):
            wrap_text("- item", 2)

    def test_width_too_narrow_for_paragraph_indent(self) -> None:
        with self.assertRaisesRegex(ValueError, "no room"):
            wrap_text("    text", 4)


if __name__ == "__main__":
    unittest.main()
