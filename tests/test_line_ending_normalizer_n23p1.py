import unittest

from repo_ready.line_ending_normalizer_n23p1 import (
    TARGET_STYLES,
    classify_line_endings,
    count_line_endings,
    normalize_line_endings,
)


class TestCountLineEndings(unittest.TestCase):
    def test_counts_each_kind_once(self) -> None:
        result = count_line_endings("a\nb\r\nc\rd")
        self.assertEqual(result, {"lf": 1, "crlf": 1, "cr": 1})
        self.assertEqual(list(result), ["lf", "crlf", "cr"])

    def test_empty_text(self) -> None:
        self.assertEqual(count_line_endings(""), {"lf": 0, "crlf": 0, "cr": 0})

    def test_adjacent_terminators(self) -> None:
        # "\n\r" is LF then CR; "\r\r\n" is CR then CRLF.
        self.assertEqual(count_line_endings("\n\r"), {"lf": 1, "crlf": 0, "cr": 1})
        self.assertEqual(count_line_endings("\r\r\n"), {"lf": 0, "crlf": 1, "cr": 1})


class TestClassifyLineEndings(unittest.TestCase):
    def test_single_styles(self) -> None:
        self.assertEqual(classify_line_endings("a\nb\n"), "lf")
        self.assertEqual(classify_line_endings("a\r\nb\r\n"), "crlf")
        self.assertEqual(classify_line_endings("a\rb\r"), "cr")

    def test_mixed(self) -> None:
        for text in ("a\nb\r\n", "a\nb\r", "a\r\nb\r", "\n\r\n\r", "\n\r"):
            with self.subTest(text=text):
                self.assertEqual(classify_line_endings(text), "mixed")

    def test_none(self) -> None:
        for text in ("", "abc", "a\x0cb\u2028c\x0bd\x85e"):
            with self.subTest(text=text):
                self.assertEqual(classify_line_endings(text), "none")


class TestNormalizeLineEndings(unittest.TestCase):
    MIXED = "a\nb\r\nc\rd"

    def test_each_target(self) -> None:
        self.assertEqual(normalize_line_endings(self.MIXED, "lf"), "a\nb\nc\nd")
        self.assertEqual(
            normalize_line_endings(self.MIXED, "crlf"), "a\r\nb\r\nc\r\nd"
        )
        self.assertEqual(normalize_line_endings(self.MIXED, "cr"), "a\rb\rc\rd")

    def test_result_classifies_as_target_and_is_idempotent(self) -> None:
        for target in TARGET_STYLES:
            with self.subTest(target=target):
                once = normalize_line_endings(self.MIXED, target)
                self.assertEqual(classify_line_endings(once), target)
                self.assertEqual(normalize_line_endings(once, target), once)

    def test_consecutive_terminators_preserved(self) -> None:
        self.assertEqual(normalize_line_endings("\r\r\n\n\r", "lf"), "\n\n\n\n")
        self.assertEqual(normalize_line_endings("\n\r", "crlf"), "\r\n\r\n")

    def test_empty_and_unterminated_text_unchanged(self) -> None:
        for target in TARGET_STYLES:
            with self.subTest(target=target):
                self.assertEqual(normalize_line_endings("", target), "")
                self.assertEqual(normalize_line_endings("abc", target), "abc")

    def test_other_break_characters_untouched(self) -> None:
        text = "\ufeffa\x0cb\u2028c\x0bd\x85e"
        self.assertEqual(normalize_line_endings(text, "crlf"), text)


class TestInvalidInput(unittest.TestCase):
    def test_non_str_text(self) -> None:
        for value in (b"a\n", None, 1, ["a\n"]):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    count_line_endings(value)  # type: ignore[arg-type]
                with self.assertRaises(TypeError):
                    classify_line_endings(value)  # type: ignore[arg-type]
                with self.assertRaises(TypeError):
                    normalize_line_endings(value, "lf")  # type: ignore[arg-type]

    def test_non_str_target(self) -> None:
        for value in (None, b"lf", ["lf"]):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    normalize_line_endings("a\n", value)  # type: ignore[arg-type]

    def test_unknown_target(self) -> None:
        for value in ("", "LF", "mixed", "none", "\n"):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "unknown target style"):
                    normalize_line_endings("a\n", value)


if __name__ == "__main__":
    unittest.main()
