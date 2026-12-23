import unittest

from repo_ready.line_ending_normalizer_m23p1 import (
    CR,
    CRLF,
    LF,
    LINE_ENDING_STYLES,
    MIXED,
    NONE,
    LineEndingCounts,
    classify_line_endings,
    count_line_endings,
    normalize_line_endings,
)


class TestCountLineEndings(unittest.TestCase):
    def test_empty_text_has_no_breaks(self) -> None:
        self.assertEqual(count_line_endings(""), LineEndingCounts(0, 0, 0))

    def test_counts_each_style(self) -> None:
        self.assertEqual(
            count_line_endings("a\nb\r\nc\rd\n"),
            LineEndingCounts(lf=2, crlf=1, cr=1),
        )

    def test_crlf_is_one_break_not_cr_plus_lf(self) -> None:
        counts = count_line_endings("a\r\nb\r\n")
        self.assertEqual(counts, LineEndingCounts(lf=0, crlf=2, cr=0))
        self.assertEqual(counts.total, 2)

    def test_cr_before_crlf_is_a_lone_cr(self) -> None:
        self.assertEqual(
            count_line_endings("a\r\r\nb"),
            LineEndingCounts(lf=0, crlf=1, cr=1),
        )

    def test_total_sums_all_styles(self) -> None:
        self.assertEqual(count_line_endings("\n\r\n\r").total, 3)

    def test_non_string_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            count_line_endings(b"\n")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            count_line_endings(None)  # type: ignore[arg-type]


class TestClassifyLineEndings(unittest.TestCase):
    def test_no_line_breaks_is_none(self) -> None:
        report = classify_line_endings("single line without break")
        self.assertEqual(report.style, NONE)
        self.assertEqual(report.counts.total, 0)

    def test_empty_text_is_none(self) -> None:
        self.assertEqual(classify_line_endings("").style, NONE)

    def test_pure_lf(self) -> None:
        self.assertEqual(classify_line_endings("a\nb\nc").style, LF)

    def test_pure_crlf(self) -> None:
        self.assertEqual(classify_line_endings("a\r\nb\r\n").style, CRLF)

    def test_pure_cr(self) -> None:
        self.assertEqual(classify_line_endings("a\rb\r").style, CR)

    def test_lf_and_crlf_is_mixed(self) -> None:
        report = classify_line_endings("a\nb\r\n")
        self.assertEqual(report.style, MIXED)
        self.assertEqual(report.counts, LineEndingCounts(lf=1, crlf=1, cr=0))

    def test_cr_and_lf_is_mixed(self) -> None:
        self.assertEqual(classify_line_endings("a\rb\nc").style, MIXED)

    def test_all_three_styles_is_mixed(self) -> None:
        self.assertEqual(classify_line_endings("a\nb\r\nc\r").style, MIXED)

    def test_single_break_is_its_style(self) -> None:
        self.assertEqual(classify_line_endings("\n").style, LF)
        self.assertEqual(classify_line_endings("\r\n").style, CRLF)
        self.assertEqual(classify_line_endings("\r").style, CR)

    def test_non_string_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            classify_line_endings(["\n"])  # type: ignore[arg-type]


class TestNormalizeLineEndings(unittest.TestCase):
    def test_normalize_mixed_to_lf(self) -> None:
        self.assertEqual(normalize_line_endings("a\r\nb\rc\n", LF), "a\nb\nc\n")

    def test_normalize_mixed_to_crlf(self) -> None:
        self.assertEqual(normalize_line_endings("a\r\nb\rc\n", CRLF), "a\r\nb\r\nc\r\n")

    def test_normalize_mixed_to_cr(self) -> None:
        self.assertEqual(normalize_line_endings("a\r\nb\rc\n", CR), "a\rb\rc\r")

    def test_crlf_is_not_doubled_when_target_is_crlf(self) -> None:
        self.assertEqual(normalize_line_endings("a\r\nb", CRLF), "a\r\nb")

    def test_cr_before_crlf_becomes_two_breaks(self) -> None:
        self.assertEqual(normalize_line_endings("a\r\r\nb", LF), "a\n\nb")

    def test_text_without_breaks_is_unchanged(self) -> None:
        for target in LINE_ENDING_STYLES:
            self.assertEqual(normalize_line_endings("no breaks", target), "no breaks")

    def test_empty_text_is_unchanged(self) -> None:
        for target in LINE_ENDING_STYLES:
            self.assertEqual(normalize_line_endings("", target), "")

    def test_non_break_content_is_preserved(self) -> None:
        text = "tab\there\r\n  indented \r last\n\n"
        self.assertEqual(normalize_line_endings(text, LF), "tab\there\n  indented \n last\n\n")

    def test_normalization_is_idempotent(self) -> None:
        once = normalize_line_endings("a\r\nb\rc\n", CRLF)
        self.assertEqual(normalize_line_endings(once, CRLF), once)

    def test_normalized_output_classifies_as_target(self) -> None:
        for target in LINE_ENDING_STYLES:
            out = normalize_line_endings("x\ny\r\nz\r", target)
            self.assertEqual(classify_line_endings(out).style, target)

    def test_normalization_is_deterministic(self) -> None:
        text = "a\r\nb\nc\r"
        self.assertEqual(
            normalize_line_endings(text, LF),
            normalize_line_endings(text, LF),
        )

    def test_unknown_target_raises_value_error(self) -> None:
        for bad in ("lf", "crlf", "MIXED", "NONE", "", "\n"):
            with self.subTest(target=bad):
                with self.assertRaises(ValueError):
                    normalize_line_endings("a\n", bad)

    def test_non_string_target_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            normalize_line_endings("a\n", None)  # type: ignore[arg-type]

    def test_non_string_text_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            normalize_line_endings(None, LF)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            normalize_line_endings(b"a\n", LF)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
