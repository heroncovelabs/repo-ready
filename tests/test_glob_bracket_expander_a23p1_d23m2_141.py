import unittest

from repo_ready.glob_bracket_expander_a23p1_d23m2_141 import (
    DEFAULT_MAX_RESULTS,
    BraceExpansionLimitError,
    expand_braces,
)


class TestHappyPaths(unittest.TestCase):
    def test_comma_list_keeps_written_order(self) -> None:
        self.assertEqual(expand_braces("{c,a,b}"), ["c", "a", "b"])

    def test_literal_prefix_and_suffix(self) -> None:
        self.assertEqual(expand_braces("src/{a,b}.py"), ["src/a.py", "src/b.py"])

    def test_ascending_range(self) -> None:
        self.assertEqual(expand_braces("{1..5}"), ["1", "2", "3", "4", "5"])

    def test_descending_and_negative_ranges(self) -> None:
        self.assertEqual(expand_braces("{3..1}"), ["3", "2", "1"])
        self.assertEqual(expand_braces("{-2..1}"), ["-2", "-1", "0", "1"])

    def test_leftmost_group_varies_slowest(self) -> None:
        self.assertEqual(
            expand_braces("{a,b}-{1..2}"), ["a-1", "a-2", "b-1", "b-2"]
        )

    def test_adjacent_groups(self) -> None:
        self.assertEqual(expand_braces("{a,b}{c,d}"), ["ac", "ad", "bc", "bd"])


class TestEdgeCases(unittest.TestCase):
    def test_text_without_braces_is_unchanged(self) -> None:
        for text in ("", "plain.txt", "a,b", "1..3", "*.py"):
            with self.subTest(text=text):
                self.assertEqual(expand_braces(text), [text])

    def test_empty_and_repeated_alternatives_are_kept(self) -> None:
        self.assertEqual(expand_braces("x{,y,y}"), ["x", "xy", "xy"])

    def test_single_value_range(self) -> None:
        self.assertEqual(expand_braces("{4..4}"), ["4"])

    def test_zero_padding(self) -> None:
        self.assertEqual(expand_braces("{08..10}"), ["08", "09", "10"])
        self.assertEqual(expand_braces("{1..003}"), ["001", "002", "003"])
        self.assertEqual(expand_braces("{-01..1}"), ["-01", "000", "001"])

    def test_zero_alone_does_not_pad(self) -> None:
        self.assertEqual(expand_braces("{0..10}")[:2], ["0", "1"])


class TestLimits(unittest.TestCase):
    def test_exact_limit_is_allowed(self) -> None:
        self.assertEqual(len(expand_braces("{a,b}{1..3}", max_results=6)), 6)

    def test_product_over_limit(self) -> None:
        with self.assertRaises(BraceExpansionLimitError):
            expand_braces("{a,b}{1..3}", max_results=5)

    def test_default_limit(self) -> None:
        self.assertEqual(DEFAULT_MAX_RESULTS, 1000)
        self.assertEqual(len(expand_braces("{1..1000}")), 1000)
        with self.assertRaises(BraceExpansionLimitError):
            expand_braces("{1..1001}")

    def test_huge_range_is_refused_without_expanding(self) -> None:
        with self.assertRaises(BraceExpansionLimitError):
            expand_braces("{1..999999999999999999999999}")

    def test_limit_error_is_a_value_error(self) -> None:
        self.assertTrue(issubclass(BraceExpansionLimitError, ValueError))


class TestErrorPaths(unittest.TestCase):
    def test_unbalanced_or_nested_braces(self) -> None:
        for text in ("{", "}", "{a,b", "a,b}", "{a,{b,c}}", "{{a,b}}", "}{"):
            with self.subTest(text=text):
                with self.assertRaisesRegex(ValueError, "unbalanced or nested"):
                    expand_braces(text)

    def test_unsupported_groups(self) -> None:
        for text in ("{}", "{a}", "{a..c}", "{1..}", "{1..5..2}", "{ 1..2}"):
            with self.subTest(text=text):
                with self.assertRaisesRegex(ValueError, "unsupported brace group"):
                    expand_braces(text)

    def test_non_string_pattern(self) -> None:
        for value in (None, 1, b"{a,b}"):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    expand_braces(value)  # type: ignore[arg-type]

    def test_non_integer_limit(self) -> None:
        for value in (None, 1.5, "3", True):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    expand_braces("a", max_results=value)  # type: ignore[arg-type]

    def test_limit_below_one(self) -> None:
        for value in (0, -1):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    expand_braces("a", max_results=value)


if __name__ == "__main__":
    unittest.main()
