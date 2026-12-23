import unittest

from repo_ready.text_word_wrap_preserver_c23p1 import wrap_text


class TestParagraphs(unittest.TestCase):
    def test_long_line_is_wrapped(self) -> None:
        self.assertEqual(
            wrap_text("alpha beta gamma delta", 11), "alpha beta\ngamma delta"
        )

    def test_short_lines_are_joined(self) -> None:
        self.assertEqual(wrap_text("one\ntwo\nthree", 20), "one two three")

    def test_exact_width_fits(self) -> None:
        self.assertEqual(wrap_text("abcd efgh", 9), "abcd efgh")
        self.assertEqual(wrap_text("abcd efgh", 8), "abcd\nefgh")

    def test_default_width_is_eighty(self) -> None:
        lines = wrap_text(" ".join(["word"] * 40)).split("\n")
        self.assertEqual(len(lines[0]), 79)
        self.assertTrue(all(len(line) <= 80 for line in lines))

    def test_whitespace_runs_collapse(self) -> None:
        self.assertEqual(wrap_text("a  \t b   \nc", 20), "a b c")

    def test_non_breaking_space_is_not_a_break_point(self) -> None:
        self.assertEqual(wrap_text("aa 10\u00a0km", 6), "aa\n10\u00a0km")

    def test_long_words_and_hyphens_are_not_split(self) -> None:
        url = "https://example.com/a-very-long-path"
        self.assertEqual(wrap_text(f"see {url} now", 10), f"see\n{url}\nnow")

    def test_paragraph_indent_is_kept(self) -> None:
        self.assertEqual(
            wrap_text("    aaa bbb ccc", 11), "    aaa bbb\n    ccc"
        )

    def test_indent_change_starts_a_new_block(self) -> None:
        self.assertEqual(wrap_text("intro\n  quoted\nout", 40), "intro\n  quoted\nout")


class TestBlankLines(unittest.TestCase):
    def test_every_blank_line_is_kept(self) -> None:
        self.assertEqual(wrap_text("\na\n\n\nb\n\n", 20), "\na\n\n\nb\n\n")

    def test_whitespace_only_lines_become_empty(self) -> None:
        self.assertEqual(wrap_text("a\n \t \nb", 20), "a\n\nb")

    def test_empty_and_newline_only_input(self) -> None:
        self.assertEqual(wrap_text(""), "")
        self.assertEqual(wrap_text("\n"), "\n")
        self.assertEqual(wrap_text("\n\n"), "\n\n")

    def test_line_endings_are_normalized(self) -> None:
        self.assertEqual(wrap_text("a\r\n\r\nb\rc\r\n", 20), "a\n\nb c\n")


class TestBullets(unittest.TestCase):
    def test_markers_hang_under_their_text(self) -> None:
        for marker in ("-", "*", "+", "1.", "12)"):
            with self.subTest(marker=marker):
                prefix = f"{marker} "
                self.assertEqual(
                    wrap_text(f"{prefix}aaaa bbbb", len(prefix) + 4),
                    f"{prefix}aaaa\n{' ' * len(prefix)}bbbb",
                )

    def test_nested_bullets_keep_their_indent(self) -> None:
        text = "- top item here\n  - nested item here\n- next"
        self.assertEqual(
            wrap_text(text, 11),
            "- top item\n  here\n  - nested\n    item\n    here\n- next",
        )

    def test_extra_marker_spacing_is_kept(self) -> None:
        self.assertEqual(wrap_text("-   aa bb", 6), "-   aa\n    bb")

    def test_tab_prefixes(self) -> None:
        self.assertEqual(wrap_text("\t- aa bb", 12), "\t- aa\n          bb")
        self.assertEqual(wrap_text("\taa bb", 10), "\taa\n\tbb")

    def test_indented_continuation_joins_bullet(self) -> None:
        self.assertEqual(wrap_text("- aa\n  bb\n    cc", 20), "- aa bb cc")

    def test_unindented_line_ends_bullet(self) -> None:
        self.assertEqual(wrap_text("- aa\nbb", 20), "- aa\nbb")

    def test_blank_line_ends_bullet(self) -> None:
        self.assertEqual(wrap_text("- aa\n\n  bb", 20), "- aa\n\n  bb")

    def test_bullet_interrupts_paragraph(self) -> None:
        self.assertEqual(wrap_text("intro:\n- aa", 20), "intro:\n- aa")

    def test_empty_bullets(self) -> None:
        self.assertEqual(wrap_text("-\n*   \n1.", 20), "-\n*\n1.")

    def test_marker_alone_with_text_on_next_line(self) -> None:
        self.assertEqual(wrap_text("-\n  aa", 20), "- aa")

    def test_marker_without_space_is_prose(self) -> None:
        self.assertEqual(wrap_text("-5 degrees\n*bold*", 30), "-5 degrees *bold*")


class TestStability(unittest.TestCase):
    def test_marker_like_word_never_starts_a_wrapped_line(self) -> None:
        self.assertEqual(wrap_text("aaaa bbbb - cccc", 9), "aaaa\nbbbb -\ncccc")
        self.assertEqual(wrap_text("- since 1999. ok", 8), "- since 1999.\n  ok")

    def test_wrapping_is_idempotent(self) -> None:
        text = (
            "Alpha beta - gamma 2. delta epsilon.\n\n"
            "  * one two + three four five\n"
            "    six seven\n"
            "\t10) eight nine ten\n"
        )
        for width in range(1, 30):
            with self.subTest(width=width):
                once = wrap_text(text, width)
                self.assertEqual(wrap_text(once, width), once)


class TestArguments(unittest.TestCase):
    def test_non_string_text_raises_type_error(self) -> None:
        for bad in (None, b"abc", 42):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                wrap_text(bad)  # type: ignore[arg-type]

    def test_non_integer_width_raises_type_error(self) -> None:
        for bad in (None, 10.0, "10", True):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                wrap_text("abc", bad)  # type: ignore[arg-type]

    def test_non_positive_width_raises_value_error(self) -> None:
        for bad in (0, -1):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                wrap_text("abc", bad)


if __name__ == "__main__":
    unittest.main()
