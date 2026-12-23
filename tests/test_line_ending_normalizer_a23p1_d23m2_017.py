import unittest

from repo_ready.line_ending_normalizer_a23p1_d23m2_017 import (
    LineEndingCounts,
    classify_line_endings,
    count_line_endings,
    normalize_line_endings,
)


class TestCountLineEndings(unittest.TestCase):
    def test_empty_text_has_no_endings(self) -> None:
        self.assertEqual(count_line_endings(""), LineEndingCounts(lf=0, crlf=0, cr=0))

    def test_text_without_endings(self) -> None:
        counts = count_line_endings("no newline here")
        self.assertEqual(counts.total, 0)

    def test_lf_only(self) -> None:
        self.assertEqual(count_line_endings("a\nb\nc\n"), LineEndingCounts(lf=3, crlf=0, cr=0))

    def test_crlf_only(self) -> None:
        self.assertEqual(count_line_endings("a\r\nb\r\n"), LineEndingCounts(lf=0, crlf=2, cr=0))

    def test_cr_only(self) -> None:
        self.assertEqual(count_line_endings("a\rb\r"), LineEndingCounts(lf=0, crlf=0, cr=2))

    def test_crlf_is_one_ending_not_cr_plus_lf(self) -> None:
        counts = count_line_endings("\r\n")
        self.assertEqual(counts, LineEndingCounts(lf=0, crlf=1, cr=0))
        self.assertEqual(counts.total, 1)

    def test_mixed_counts(self) -> None:
        counts = count_line_endings("a\nb\r\nc\rd\n")
        self.assertEqual(counts, LineEndingCounts(lf=2, crlf=1, cr=1))
        self.assertEqual(counts.total, 4)

    def test_consecutive_cr_then_lf_is_cr_then_lf(self) -> None:
        # "\r\r\n" is a bare CR followed by a CRLF pair.
        self.assertEqual(count_line_endings("\r\r\n"), LineEndingCounts(lf=0, crlf=1, cr=1))

    def test_trailing_cr_at_end_of_text(self) -> None:
        self.assertEqual(count_line_endings("x\r"), LineEndingCounts(lf=0, crlf=0, cr=1))

    def test_unicode_text_is_counted(self) -> None:
        self.assertEqual(count_line_endings("héllo ✓\n"), LineEndingCounts(lf=1, crlf=0, cr=0))

    def test_non_str_rejected(self) -> None:
        with self.assertRaises(TypeError):
            count_line_endings(b"a\n")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            count_line_endings(None)  # type: ignore[arg-type]


class TestClassifyLineEndings(unittest.TestCase):
    def test_none(self) -> None:
        self.assertEqual(classify_line_endings(""), "NONE")
        self.assertEqual(classify_line_endings("single line"), "NONE")

    def test_lf(self) -> None:
        self.assertEqual(classify_line_endings("a\nb\n"), "LF")

    def test_crlf(self) -> None:
        self.assertEqual(classify_line_endings("a\r\nb\r\n"), "CRLF")

    def test_cr(self) -> None:
        self.assertEqual(classify_line_endings("a\rb\r"), "CR")

    def test_mixed_lf_and_crlf(self) -> None:
        self.assertEqual(classify_line_endings("a\nb\r\n"), "MIXED")

    def test_mixed_crlf_and_cr(self) -> None:
        self.assertEqual(classify_line_endings("a\r\nb\rc"), "MIXED")

    def test_mixed_lf_and_cr(self) -> None:
        self.assertEqual(classify_line_endings("a\nb\r"), "MIXED")

    def test_all_three_is_mixed(self) -> None:
        self.assertEqual(classify_line_endings("a\nb\r\nc\r"), "MIXED")

    def test_non_str_rejected(self) -> None:
        with self.assertRaises(TypeError):
            classify_line_endings(["a\n"])  # type: ignore[arg-type]


class TestNormalizeLineEndings(unittest.TestCase):
    def test_to_lf_from_all_styles(self) -> None:
        self.assertEqual(normalize_line_endings("a\r\nb\rc\nd", "LF"), "a\nb\nc\nd")

    def test_to_crlf_from_all_styles(self) -> None:
        self.assertEqual(normalize_line_endings("a\r\nb\rc\nd", "CRLF"), "a\r\nb\r\nc\r\nd")

    def test_to_cr_from_all_styles(self) -> None:
        self.assertEqual(normalize_line_endings("a\r\nb\rc\nd", "CR"), "a\rb\rc\rd")

    def test_crlf_not_doubled_when_target_crlf(self) -> None:
        self.assertEqual(normalize_line_endings("a\r\n", "CRLF"), "a\r\n")

    def test_already_normalized_is_unchanged(self) -> None:
        self.assertEqual(normalize_line_endings("a\nb\n", "LF"), "a\nb\n")

    def test_text_without_endings_unchanged(self) -> None:
        self.assertEqual(normalize_line_endings("plain", "CRLF"), "plain")
        self.assertEqual(normalize_line_endings("", "CR"), "")

    def test_trailing_newline_preserved(self) -> None:
        self.assertEqual(normalize_line_endings("a\r\n", "LF"), "a\n")
        self.assertEqual(normalize_line_endings("a\n", "CRLF"), "a\r\n")

    def test_target_is_case_insensitive(self) -> None:
        self.assertEqual(normalize_line_endings("a\r\n", "lf"), "a\n")
        self.assertEqual(normalize_line_endings("a\n", "crlf"), "a\r\n")

    def test_is_deterministic(self) -> None:
        text = "x\r\ny\rz\n" * 10
        first = normalize_line_endings(text, "CRLF")
        second = normalize_line_endings(text, "CRLF")
        self.assertEqual(first, second)

    def test_result_classifies_as_target(self) -> None:
        text = "a\nb\r\nc\rd"
        for target in ("LF", "CRLF", "CR"):
            with self.subTest(target=target):
                out = normalize_line_endings(text, target)
                self.assertEqual(classify_line_endings(out), target)

    def test_normalization_is_idempotent(self) -> None:
        text = "a\r\nb\nc\r"
        once = normalize_line_endings(text, "LF")
        self.assertEqual(normalize_line_endings(once, "LF"), once)

    def test_unicode_content_preserved(self) -> None:
        self.assertEqual(normalize_line_endings("héllo\r\n✓\r", "LF"), "héllo\n✓\n")

    def test_unknown_target_rejected(self) -> None:
        with self.assertRaises(ValueError):
            normalize_line_endings("a\n", "MIXED")
        with self.assertRaises(ValueError):
            normalize_line_endings("a\n", "")
        with self.assertRaises(ValueError):
            normalize_line_endings("a\n", "\r\n")

    def test_non_str_text_rejected(self) -> None:
        with self.assertRaises(TypeError):
            normalize_line_endings(b"a\n", "LF")  # type: ignore[arg-type]

    def test_non_str_target_rejected(self) -> None:
        with self.assertRaises(TypeError):
            normalize_line_endings("a\n", None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            normalize_line_endings("a\n", 1)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
