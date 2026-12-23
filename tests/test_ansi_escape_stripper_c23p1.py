import unittest

from repo_ready.ansi_escape_stripper_c23p1 import (
    AnsiStripError,
    has_ansi,
    strip_ansi,
    strip_ansi_bytes,
)


class TestStrip(unittest.TestCase):
    def test_plain_unchanged(self) -> None:
        s = "héllo 世界 😀\n\tok"
        self.assertEqual(strip_ansi(s), s)
        self.assertEqual(strip_ansi(""), "")

    def test_csi(self) -> None:
        self.assertEqual(strip_ansi("\x1b[31mred\x1b[0m"), "red")
        self.assertEqual(strip_ansi("\x1b[1;38;5;200mx\x1b[m"), "x")
        self.assertEqual(strip_ansi("a\x1b[2K\x1b[10;5Hb"), "ab")
        self.assertEqual(strip_ansi("\x1b[?25lhi\x1b[?25h"), "hi")
        self.assertEqual(strip_ansi("\x9b32mgreen\x9b0m"), "green")

    def test_osc(self) -> None:
        self.assertEqual(strip_ansi("\x1b]0;title\x07text"), "text")
        self.assertEqual(strip_ansi("\x1b]8;;http://x\x1b\\link\x1b]8;;\x1b\\"), "link")
        self.assertEqual(strip_ansi("\x9d0;t\x9cok"), "ok")

    def test_mixed_unicode(self) -> None:
        self.assertEqual(strip_ansi("\x1b[32m✓ 完了\x1b[0m"), "✓ 完了")

    def test_lone_esc_kept(self) -> None:
        self.assertEqual(strip_ansi("a\x1bb"), "a\x1bb")

    def test_incomplete_dropped(self) -> None:
        self.assertEqual(strip_ansi("ok\x1b]0;never ends"), "ok")
        self.assertEqual(strip_ansi("ok\x1b[31"), "ok")
        self.assertEqual(strip_ansi("ok\x1b["), "ok")

    def test_strict(self) -> None:
        with self.assertRaises(AnsiStripError):
            strip_ansi("ok\x1b]0;never", strict=True)
        with self.assertRaises(AnsiStripError):
            strip_ansi("\x1b[31", strict=True)
        self.assertEqual(strip_ansi("\x1b[1mx\x1b[0m", strict=True), "x")

    def test_idempotent_and_deterministic(self) -> None:
        s = "\x1b[1mA\x1b]0;t\x07B"
        once = strip_ansi(s)
        self.assertEqual(strip_ansi(once), once)
        self.assertEqual(strip_ansi(s), strip_ansi(s))

    def test_has_ansi(self) -> None:
        self.assertTrue(has_ansi("\x1b[0m"))
        self.assertFalse(has_ansi("plain"))

    def test_type_errors(self) -> None:
        for bad in (None, 1, b"x", ["a"]):
            with self.assertRaises(TypeError):
                strip_ansi(bad)  # type: ignore[arg-type]
            with self.assertRaises(TypeError):
                has_ansi(bad)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            strip_ansi("x", strict=1)  # type: ignore[arg-type]

    def test_bytes(self) -> None:
        self.assertEqual(strip_ansi_bytes("\x1b[31mé\x1b[0m".encode()), "é")
        with self.assertRaises(ValueError):
            strip_ansi_bytes(b"\xff\xfe")
        with self.assertRaises(TypeError):
            strip_ansi_bytes("str")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
