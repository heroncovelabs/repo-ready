import unittest

from repo_ready.line_ending_normalizer_a23p1_d23m2_137 import (
    classify_line_endings,
    normalize_line_endings,
)


class TestClassify(unittest.TestCase):
    def test_kinds(self) -> None:
        self.assertEqual(classify_line_endings(""), "none")
        self.assertEqual(classify_line_endings("abc"), "none")
        self.assertEqual(classify_line_endings("a\nb\n"), "lf")
        self.assertEqual(classify_line_endings("a\r\nb"), "crlf")
        self.assertEqual(classify_line_endings("a\rb"), "cr")
        self.assertEqual(classify_line_endings("a\r\nb\n"), "mixed")
        self.assertEqual(classify_line_endings("a\rb\n"), "mixed")
        self.assertEqual(classify_line_endings("\n\r"), "mixed")

    def test_invalid(self) -> None:
        with self.assertRaises(TypeError):
            classify_line_endings(b"a")  # type: ignore[arg-type]


class TestNormalize(unittest.TestCase):
    def test_targets(self) -> None:
        s = "a\r\nb\rc\nd"
        self.assertEqual(normalize_line_endings(s), "a\nb\nc\nd")
        self.assertEqual(normalize_line_endings(s, "crlf"), "a\r\nb\r\nc\r\nd")
        self.assertEqual(normalize_line_endings(s, "cr"), "a\rb\rc\rd")

    def test_crlf_not_doubled_and_idempotent(self) -> None:
        out = normalize_line_endings("a\r\n\r\nb", "crlf")
        self.assertEqual(out, "a\r\n\r\nb")
        self.assertEqual(normalize_line_endings(out, "crlf"), out)

    def test_empty_and_none(self) -> None:
        self.assertEqual(normalize_line_endings("", "cr"), "")
        self.assertEqual(normalize_line_endings("abc", "crlf"), "abc")

    def test_invalid(self) -> None:
        with self.assertRaises(ValueError):
            normalize_line_endings("a", "LF")
        with self.assertRaises(ValueError):
            normalize_line_endings("a", None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            normalize_line_endings(None, "lf")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
