import unittest

from repo_ready.ansi_escape_stripper_m23p1 import strip_ansi_escapes


class TestCsi(unittest.TestCase):
    def test_sgr_colors(self) -> None:
        self.assertEqual(strip_ansi_escapes("\x1b[1;31mFAIL\x1b[0m done"), "FAIL done")
        self.assertEqual(strip_ansi_escapes("\x1b[38;2;255;0;0mred\x1b[m"), "red")
        self.assertEqual(strip_ansi_escapes("\x1b[38:5:196mred\x1b[39m"), "red")

    def test_cursor_erase_and_private_modes(self) -> None:
        text = "\x1b[?25l\x1b[2K\x1b[1Gbuild\x1b[10;5H ok\x1b[?25h"
        self.assertEqual(strip_ansi_escapes(text), "build ok")

    def test_intermediate_and_non_letter_final_bytes(self) -> None:
        self.assertEqual(strip_ansi_escapes("a\x1b[1 qb\x1b[3~c\x1b[@d"), "abcd")

    def test_8_bit_introducer(self) -> None:
        self.assertEqual(strip_ansi_escapes("\x9b32mok\x9b0m"), "ok")

    def test_truncated_at_end(self) -> None:
        for tail in ("\x1b[", "\x1b[3", "\x1b[31;", "\x9b1"):
            with self.subTest(tail=tail):
                self.assertEqual(strip_ansi_escapes("log" + tail), "log")

    def test_truncated_keeps_following_text(self) -> None:
        self.assertEqual(strip_ansi_escapes("\x1b[31\nnext"), "\nnext")
        self.assertEqual(strip_ansi_escapes("\x1b[31étude"), "étude")
        self.assertEqual(strip_ansi_escapes("\x1b[31\x1b[0mx"), "x")


class TestOsc(unittest.TestCase):
    def test_every_terminator(self) -> None:
        for end in ("\x07", "\x1b\\", "\x9c"):
            for start in ("\x1b]", "\x9d"):
                with self.subTest(start=start, end=end):
                    text = f"a{start}0;window title{end}b"
                    self.assertEqual(strip_ansi_escapes(text), "ab")

    def test_utf8_payload(self) -> None:
        self.assertEqual(strip_ansi_escapes("\x1b]2;ビルド ✓\x07ok"), "ok")

    def test_hyperlink_keeps_visible_text(self) -> None:
        text = "see \x1b]8;;https://example.com/a\x1b\\the docs\x1b]8;;\x1b\\."
        self.assertEqual(strip_ansi_escapes(text), "see the docs.")

    def test_adjacent_sequences_do_not_merge(self) -> None:
        text = "\x1b]0;one\x07keep\x1b]0;two\x07"
        self.assertEqual(strip_ansi_escapes(text), "keep")

    def test_unterminated_loses_only_introducer(self) -> None:
        self.assertEqual(strip_ansi_escapes("\x1b]0;title"), "0;title")
        self.assertEqual(
            strip_ansi_escapes("\x1b]0;title\nerror\x07"), "0;title\nerror\x07"
        )
        self.assertEqual(strip_ansi_escapes("\x1b]0;t\x1b[31mred"), "0;tred")


class TestPreservation(unittest.TestCase):
    def test_plain_text_unchanged(self) -> None:
        text = "héllo 世界 🎉 e\u0301\t[31m ]0; ~\r\nline two\n"
        self.assertEqual(strip_ansi_escapes(text), text)

    def test_empty(self) -> None:
        self.assertEqual(strip_ansi_escapes(""), "")

    def test_other_controls_and_escapes_unchanged(self) -> None:
        text = "a\x00\x07\x08\r\x1b7\x1b(B\x1b"
        self.assertEqual(strip_ansi_escapes(text), text)

    def test_colored_utf8_log(self) -> None:
        raw = "\x1b[32m✔\x1b[0m tests/été.py \x1b[2m(3 ms)\x1b[22m\r\n"
        self.assertEqual(strip_ansi_escapes(raw), "✔ tests/été.py (3 ms)\r\n")

    def test_bytes_rejected(self) -> None:
        with self.assertRaises(TypeError):
            strip_ansi_escapes(b"\x1b[0m")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
