import unittest

from repo_ready.line_ending_normalizer_c23p1 import (
    LineEndingCounts,
    classify_line_endings,
    count_line_endings,
    normalize_line_endings,
)


class TestCountLineEndings(unittest.TestCase):
    def test_empty_text_has_no_line_endings(self) -> None:
        self.assertEqual(count_line_endings(""), LineEndingCounts())
        self.assertEqual(count_line_endings("").total, 0)

    def test_counts_each_style(self) -> None:
        counts = count_line_endings("a\nb\r\nc\rd\n")
        self.assertEqual(counts, LineEndingCounts(lf=2, crlf=1, cr=1))
        self.assertEqual(counts.total, 4)

    def test_crlf_is_one_line_ending_not_cr_plus_lf(self) -> None:
        self.assertEqual(
            count_line_endings("a\r\nb\r\n"), LineEndingCounts(lf=0, crlf=2, cr=0)
        )

    def test_cr_before_crlf_is_a_lone_cr(self) -> None:
        self.assertEqual(
            count_line_endings("\r\r\n"), LineEndingCounts(lf=0, crlf=1, cr=1)
        )

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            count_line_endings(b"a\nb\n")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            count_line_endings(None)  # type: ignore[arg-type]


class TestClassifyLineEndings(unittest.TestCase):
    def test_text_without_newlines_is_none(self) -> None:
        self.assertEqual(classify_line_endings(""), "none")
        self.assertEqual(classify_line_endings("single line"), "none")

    def test_lf_only(self) -> None:
        self.assertEqual(classify_line_endings("one\ntwo\n"), "lf")

    def test_crlf_only(self) -> None:
        self.assertEqual(classify_line_endings("one\r\ntwo\r\n"), "crlf")

    def test_cr_only(self) -> None:
        self.assertEqual(classify_line_endings("one\rtwo\r"), "cr")

    def test_single_trailing_newline_of_each_style(self) -> None:
        self.assertEqual(classify_line_endings("x\n"), "lf")
        self.assertEqual(classify_line_endings("x\r\n"), "crlf")
        self.assertEqual(classify_line_endings("x\r"), "cr")

    def test_lf_and_crlf_is_mixed(self) -> None:
        self.assertEqual(classify_line_endings("a\nb\r\n"), "mixed")

    def test_crlf_and_cr_is_mixed(self) -> None:
        self.assertEqual(classify_line_endings("a\r\nb\r"), "mixed")

    def test_all_three_styles_is_mixed(self) -> None:
        self.assertEqual(classify_line_endings("a\nb\r\nc\r"), "mixed")

    def test_classification_is_deterministic(self) -> None:
        text = "a\r\nb\nc\r"
        self.assertEqual(
            {classify_line_endings(text) for _ in range(5)}, {"mixed"}
        )

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            classify_line_endings(bytearray(b"a\n"))  # type: ignore[arg-type]


class TestNormalizeLineEndings(unittest.TestCase):
    def test_normalizes_every_style_to_lf(self) -> None:
        self.assertEqual(normalize_line_endings("a\r\nb\rc\nd", "lf"), "a\nb\nc\nd")

    def test_normalizes_every_style_to_crlf(self) -> None:
        self.assertEqual(
            normalize_line_endings("a\r\nb\rc\nd", "crlf"), "a\r\nb\r\nc\r\nd"
        )

    def test_normalizes_every_style_to_cr(self) -> None:
        self.assertEqual(normalize_line_endings("a\r\nb\rc\nd", "cr"), "a\rb\rc\rd")

    def test_crlf_is_not_doubled_when_targeting_lf(self) -> None:
        self.assertEqual(normalize_line_endings("a\r\n", "lf"), "a\n")

    def test_cr_before_crlf_becomes_two_line_breaks_in_lf(self) -> None:
        self.assertEqual(normalize_line_endings("\r\r\n", "lf"), "\n\n")

    def test_cr_before_crlf_is_kept_as_cr_in_crlf_target(self) -> None:
        self.assertEqual(normalize_line_endings("\r\r\n", "crlf"), "\r\n\r\n")

    def test_text_without_line_endings_is_unchanged(self) -> None:
        for target in ("lf", "crlf", "cr"):
            self.assertEqual(normalize_line_endings("no breaks", target), "no breaks")
            self.assertEqual(normalize_line_endings("", target), "")

    def test_preserves_non_newline_content(self) -> None:
        text = "tab\there\r\n  indent 你好 ✓\r\n"
        self.assertEqual(
            normalize_line_endings(text, "lf"), "tab\there\n  indent 你好 ✓\n"
        )

    def test_trailing_newline_presence_is_preserved(self) -> None:
        self.assertEqual(normalize_line_endings("a\r\nb", "lf"), "a\nb")
        self.assertEqual(normalize_line_endings("a\r\nb\r\n", "lf"), "a\nb\n")

    def test_is_idempotent(self) -> None:
        text = "a\r\nb\nc\rd"
        for target in ("lf", "crlf", "cr"):
            once = normalize_line_endings(text, target)
            self.assertEqual(normalize_line_endings(once, target), once)

    def test_normalized_output_classifies_as_target(self) -> None:
        text = "a\r\nb\nc\rd\n"
        expected = {"lf": "lf", "crlf": "crlf", "cr": "cr"}
        for target, classification in expected.items():
            normalized = normalize_line_endings(text, target)
            self.assertEqual(classify_line_endings(normalized), classification)

    def test_output_is_deterministic(self) -> None:
        text = "x\r\ny\rz\n"
        results = {normalize_line_endings(text, "crlf") for _ in range(5)}
        self.assertEqual(results, {"x\r\ny\r\nz\r\n"})

    def test_rejects_unsupported_target(self) -> None:
        for target in ("mixed", "none", "LF", "", "\n", "lf\n"):
            with self.subTest(target=target):
                with self.assertRaises(ValueError):
                    normalize_line_endings("a\nb\n", target)

    def test_rejects_non_string_target(self) -> None:
        with self.assertRaises(TypeError):
            normalize_line_endings("a\n", None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            normalize_line_endings("a\n", b"lf")  # type: ignore[arg-type]

    def test_rejects_non_string_text(self) -> None:
        with self.assertRaises(TypeError):
            normalize_line_endings(b"a\n", "lf")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
