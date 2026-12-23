import unittest

from repo_ready.ansi_escape_stripper_a23p1_d23m2_143 import strip_ansi


class TestStripAnsiPlainText(unittest.TestCase):
    def test_empty_string_returns_empty(self) -> None:
        self.assertEqual(strip_ansi(""), "")

    def test_plain_text_unchanged(self) -> None:
        self.assertEqual(strip_ansi("hello world"), "hello world")

    def test_newlines_and_tabs_preserved(self) -> None:
        self.assertEqual(strip_ansi("a\tb\nc\r\nd"), "a\tb\nc\r\nd")

    def test_lone_escape_not_starting_sequence_preserved(self) -> None:
        self.assertEqual(strip_ansi("a\x1bb"), "a\x1bb")

    def test_bare_escape_at_end_preserved(self) -> None:
        self.assertEqual(strip_ansi("tail\x1b"), "tail\x1b")


class TestStripAnsiCsi(unittest.TestCase):
    def test_sgr_colour_wrapping_removed(self) -> None:
        self.assertEqual(strip_ansi("\x1b[31mred\x1b[0m"), "red")

    def test_multi_parameter_sgr_removed(self) -> None:
        self.assertEqual(strip_ansi("\x1b[1;32;40mX\x1b[m"), "X")

    def test_erase_and_cursor_up_removed_to_empty(self) -> None:
        self.assertEqual(strip_ansi("\x1b[2K\x1b[1A"), "")

    def test_private_mode_sequence_removed(self) -> None:
        self.assertEqual(strip_ansi("\x1b[?25lbusy\x1b[?25h"), "busy")

    def test_intermediate_byte_sequence_removed(self) -> None:
        # ESC [ SP q (DECSCUSR cursor style) has an intermediate space.
        self.assertEqual(strip_ansi("a\x1b[ qb"), "ab")

    def test_multiple_sequences_on_each_line(self) -> None:
        text = "\x1b[32mOK\x1b[0m test_a\n\x1b[31mFAIL\x1b[0m test_b\n"
        self.assertEqual(strip_ansi(text), "OK test_a\nFAIL test_b\n")

    def test_unterminated_csi_at_end_preserved(self) -> None:
        self.assertEqual(strip_ansi("abc\x1b[31"), "abc\x1b[31")


class TestStripAnsiOsc(unittest.TestCase):
    def test_osc_title_bel_terminated_removed(self) -> None:
        self.assertEqual(strip_ansi("\x1b]0;build title\x07body"), "body")

    def test_osc_hyperlink_st_terminated_removed(self) -> None:
        text = "\x1b]8;;https://example.com\x1b\\link\x1b]8;;\x1b\\"
        self.assertEqual(strip_ansi(text), "link")

    def test_unterminated_osc_preserved(self) -> None:
        self.assertEqual(strip_ansi("\x1b]0;title"), "\x1b]0;title")

    def test_osc_does_not_swallow_following_text_after_bel(self) -> None:
        self.assertEqual(strip_ansi("\x1b]0;t\x07one\x1b]0;u\x07two"), "onetwo")


class TestStripAnsiUnicode(unittest.TestCase):
    def test_unicode_text_preserved_around_sequences(self) -> None:
        text = "\x1b[32mhéllo ✓ 日本語 🚀\x1b[0m ok"
        self.assertEqual(strip_ansi(text), "héllo ✓ 日本語 🚀 ok")

    def test_unicode_inside_osc_title_removed(self) -> None:
        self.assertEqual(strip_ansi("\x1b]0;ünïcode\x07ß"), "ß")

    def test_idempotent_on_clean_output(self) -> None:
        once = strip_ansi("\x1b[1mbold ✓\x1b[0m")
        self.assertEqual(strip_ansi(once), once)


class TestStripAnsiErrors(unittest.TestCase):
    def test_bytes_rejected(self) -> None:
        with self.assertRaises(TypeError):
            strip_ansi(b"\x1b[31mred\x1b[0m")  # type: ignore[arg-type]

    def test_none_rejected(self) -> None:
        with self.assertRaises(TypeError):
            strip_ansi(None)  # type: ignore[arg-type]

    def test_int_rejected(self) -> None:
        with self.assertRaises(TypeError):
            strip_ansi(42)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
