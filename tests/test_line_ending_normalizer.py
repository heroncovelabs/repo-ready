import unittest

from repo_ready.line_ending_normalizer import (
    CR,
    CRLF,
    LF,
    MIXED,
    NONE,
    TARGET_STYLES,
    classify_line_endings,
    count_line_endings,
    normalize_line_endings,
)


class TestCountLineEndings(unittest.TestCase):
    def test_counts_each_style(self) -> None:
        self.assertEqual(count_line_endings("a\nb\r\nc\rd\n"), {CR: 1, CRLF: 1, LF: 2})

    def test_empty_text_has_no_endings(self) -> None:
        self.assertEqual(count_line_endings(""), {CR: 0, CRLF: 0, LF: 0})

    def test_crlf_pair_is_not_double_counted(self) -> None:
        self.assertEqual(count_line_endings("\r\n\r\n"), {CR: 0, CRLF: 2, LF: 0})

    def test_lf_cr_is_two_separate_endings(self) -> None:
        self.assertEqual(count_line_endings("a\n\rb"), {CR: 1, CRLF: 0, LF: 1})

    def test_cr_cr_lf_is_one_cr_and_one_crlf(self) -> None:
        self.assertEqual(count_line_endings("a\r\r\nb"), {CR: 1, CRLF: 1, LF: 0})

    def test_bytes_input(self) -> None:
        self.assertEqual(count_line_endings(b"a\r\nb\rc\n"), {CR: 1, CRLF: 1, LF: 1})

    def test_rejects_non_text(self) -> None:
        for bad in (None, 1, ["a\n"], bytearray(b"a\n")):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                count_line_endings(bad)  # type: ignore[arg-type]


class TestClassifyLineEndings(unittest.TestCase):
    def test_single_styles(self) -> None:
        cases = {
            "a\nb\n": LF,
            "a\r\nb\r\n": CRLF,
            "a\rb\r": CR,
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(classify_line_endings(text), expected)

    def test_mixed_styles(self) -> None:
        for text in ("a\nb\r\n", "a\rb\n", "a\r\nb\r", "a\nb\r\nc\r"):
            with self.subTest(text=text):
                self.assertEqual(classify_line_endings(text), MIXED)

    def test_no_line_endings(self) -> None:
        self.assertEqual(classify_line_endings(""), NONE)
        self.assertEqual(classify_line_endings("single line"), NONE)
        self.assertEqual(classify_line_endings(b""), NONE)

    def test_without_trailing_newline(self) -> None:
        self.assertEqual(classify_line_endings("a\r\nb"), CRLF)

    def test_bytes_input(self) -> None:
        self.assertEqual(classify_line_endings(b"a\r\nb\r\n"), CRLF)
        self.assertEqual(classify_line_endings(b"a\nb\r"), MIXED)

    def test_unicode_line_separators_are_not_endings(self) -> None:
        self.assertEqual(classify_line_endings("a b\x85c\x0bd"), NONE)

    def test_rejects_non_text(self) -> None:
        with self.assertRaises(TypeError):
            classify_line_endings(42)  # type: ignore[arg-type]


class TestNormalizeLineEndings(unittest.TestCase):
    MIXED_TEXT = "one\ntwo\r\nthree\rfour"

    def test_to_lf(self) -> None:
        self.assertEqual(normalize_line_endings(self.MIXED_TEXT, LF), "one\ntwo\nthree\nfour")

    def test_to_crlf(self) -> None:
        self.assertEqual(
            normalize_line_endings(self.MIXED_TEXT, CRLF), "one\r\ntwo\r\nthree\r\nfour"
        )

    def test_to_cr(self) -> None:
        self.assertEqual(normalize_line_endings(self.MIXED_TEXT, CR), "one\rtwo\rthree\rfour")

    def test_result_classifies_as_target(self) -> None:
        for target in TARGET_STYLES:
            with self.subTest(target=target):
                result = normalize_line_endings(self.MIXED_TEXT, target)
                self.assertEqual(classify_line_endings(result), target)

    def test_idempotent(self) -> None:
        for target in TARGET_STYLES:
            with self.subTest(target=target):
                once = normalize_line_endings(self.MIXED_TEXT, target)
                self.assertEqual(normalize_line_endings(once, target), once)

    def test_deterministic(self) -> None:
        results = {normalize_line_endings(self.MIXED_TEXT, CRLF) for _ in range(5)}
        self.assertEqual(len(results), 1)

    def test_preserves_line_count(self) -> None:
        text = "a\r\n\r\nb\n\rc\r"
        for target in TARGET_STYLES:
            with self.subTest(target=target):
                result = normalize_line_endings(text, target)
                self.assertEqual(sum(count_line_endings(result).values()), 5)

    def test_blank_lines_and_tricky_sequences(self) -> None:
        self.assertEqual(normalize_line_endings("\r\r\n\n\r", LF), "\n\n\n\n")
        self.assertEqual(normalize_line_endings("\n\r", CRLF), "\r\n\r\n")

    def test_empty_and_no_endings_unchanged(self) -> None:
        for target in TARGET_STYLES:
            with self.subTest(target=target):
                self.assertEqual(normalize_line_endings("", target), "")
                self.assertEqual(normalize_line_endings("plain", target), "plain")

    def test_other_characters_untouched(self) -> None:
        text = "café\t x\r\n"
        self.assertEqual(normalize_line_endings(text, LF), "café\t x\n")

    def test_bytes_in_bytes_out(self) -> None:
        result = normalize_line_endings(b"a\r\nb\rc\n", CRLF)
        self.assertIsInstance(result, bytes)
        self.assertEqual(result, b"a\r\nb\r\nc\r\n")

    def test_str_in_str_out(self) -> None:
        self.assertIsInstance(normalize_line_endings("a\r\n", LF), str)

    def test_unknown_target_raises_value_error(self) -> None:
        for bad in ("LF", "", "unix", "\n", "mixed", "none"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                normalize_line_endings("a\n", bad)

    def test_non_string_target_raises_type_error(self) -> None:
        for bad in (None, 1, b"lf"):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                normalize_line_endings("a\n", bad)  # type: ignore[arg-type]

    def test_non_text_input_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            normalize_line_endings(None, LF)  # type: ignore[arg-type]

    def test_error_message_lists_allowed_targets(self) -> None:
        with self.assertRaisesRegex(ValueError, "lf, crlf, cr"):
            normalize_line_endings("a", "dos")


if __name__ == "__main__":
    unittest.main()
