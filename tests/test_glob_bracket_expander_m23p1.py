import unittest

from repo_ready.glob_bracket_expander_m23p1 import (
    DEFAULT_MAX_EXPANSIONS,
    BraceExpansionError,
    ExpansionLimitError,
    count_expansions,
    expand_braces,
)


class TestAlternatives(unittest.TestCase):
    def test_simple_list_keeps_written_order(self) -> None:
        self.assertEqual(expand_braces("{c,a,b}"), ["c", "a", "b"])

    def test_prefix_and_suffix(self) -> None:
        self.assertEqual(
            expand_braces("src/{app,lib}/*.py"), ["src/app/*.py", "src/lib/*.py"]
        )

    def test_empty_alternatives(self) -> None:
        self.assertEqual(expand_braces("x{,y}"), ["x", "xy"])
        self.assertEqual(expand_braces("{,}"), ["", ""])

    def test_duplicates_are_preserved(self) -> None:
        self.assertEqual(expand_braces("{a,a}"), ["a", "a"])

    def test_multiple_groups_form_ordered_product(self) -> None:
        self.assertEqual(
            expand_braces("{a,b}-{1,2}"), ["a-1", "a-2", "b-1", "b-2"]
        )

    def test_adjacent_groups(self) -> None:
        self.assertEqual(expand_braces("{a,b}{c,d}"), ["ac", "ad", "bc", "bd"])

    def test_glob_characters_pass_through(self) -> None:
        self.assertEqual(expand_braces("*.{[ch],py?}"), ["*.[ch]", "*.py?"])


class TestLiterals(unittest.TestCase):
    def test_pattern_without_braces(self) -> None:
        self.assertEqual(expand_braces("plain/*.txt"), ["plain/*.txt"])

    def test_empty_pattern(self) -> None:
        self.assertEqual(expand_braces(""), [""])

    def test_escaped_braces_and_commas_are_literal(self) -> None:
        self.assertEqual(expand_braces(r"\{a,b\}"), ["{a,b}"])
        self.assertEqual(expand_braces(r"{a\,b,c}"), ["a,b", "c"])
        self.assertEqual(expand_braces(r"{\{,\}}"), ["{", "}"])

    def test_escaped_backslash(self) -> None:
        self.assertEqual(expand_braces(r"a\\{b,c}"), ["a\\b", "a\\c"])

    def test_escaped_range_is_not_a_range(self) -> None:
        with self.assertRaises(BraceExpansionError):
            expand_braces(r"{1\..3}")


class TestIntegerRanges(unittest.TestCase):
    def test_ascending(self) -> None:
        self.assertEqual(expand_braces("{1..5}"), ["1", "2", "3", "4", "5"])

    def test_descending(self) -> None:
        self.assertEqual(expand_braces("{3..1}"), ["3", "2", "1"])

    def test_single_value(self) -> None:
        self.assertEqual(expand_braces("f{7..7}"), ["f7"])

    def test_negative_bounds(self) -> None:
        self.assertEqual(expand_braces("{-2..1}"), ["-2", "-1", "0", "1"])

    def test_step(self) -> None:
        self.assertEqual(expand_braces("{1..10..3}"), ["1", "4", "7", "10"])
        self.assertEqual(expand_braces("{1..6..2}"), ["1", "3", "5"])

    def test_step_sign_is_ignored(self) -> None:
        self.assertEqual(expand_braces("{10..1..-4}"), ["10", "6", "2"])
        self.assertEqual(expand_braces("{1..10..-4}"), ["1", "5", "9"])

    def test_zero_padding(self) -> None:
        self.assertEqual(
            expand_braces("log{08..11}"), ["log08", "log09", "log10", "log11"]
        )
        self.assertEqual(expand_braces("{1..003}"), ["001", "002", "003"])
        self.assertEqual(expand_braces("{-02..1}"), ["-02", "-01", "000", "001"])

    def test_range_combined_with_list(self) -> None:
        self.assertEqual(
            expand_braces("{a,b}{1..2}.txt"), ["a1.txt", "a2.txt", "b1.txt", "b2.txt"]
        )

    def test_zero_step_rejected(self) -> None:
        with self.assertRaisesRegex(BraceExpansionError, "must not be 0"):
            expand_braces("{1..5..0}")


class TestCharacterRanges(unittest.TestCase):
    def test_lowercase(self) -> None:
        self.assertEqual(expand_braces("{a..e}"), ["a", "b", "c", "d", "e"])

    def test_uppercase_descending_with_step(self) -> None:
        self.assertEqual(expand_braces("{Z..V..2}"), ["Z", "X", "V"])

    def test_mixed_case_rejected(self) -> None:
        with self.assertRaisesRegex(BraceExpansionError, "mixes letter case"):
            expand_braces("{a..Z}")

    def test_multi_character_bounds_rejected(self) -> None:
        with self.assertRaises(BraceExpansionError):
            expand_braces("{aa..b}")

    def test_mixed_letter_and_digit_rejected(self) -> None:
        with self.assertRaises(BraceExpansionError):
            expand_braces("{a..5}")


class TestMalformedPatterns(unittest.TestCase):
    def test_unclosed_brace(self) -> None:
        with self.assertRaisesRegex(BraceExpansionError, "unclosed '\\{' at position 2"):
            expand_braces("ab{c,d")

    def test_unmatched_closing_brace(self) -> None:
        with self.assertRaisesRegex(BraceExpansionError, "unmatched '\\}' at position 1"):
            expand_braces("a}b")

    def test_nested_groups_rejected(self) -> None:
        with self.assertRaisesRegex(BraceExpansionError, "nested"):
            expand_braces("{a,{b,c}}")

    def test_empty_group_rejected(self) -> None:
        with self.assertRaisesRegex(BraceExpansionError, "must contain"):
            expand_braces("x{}")

    def test_single_item_group_rejected(self) -> None:
        with self.assertRaisesRegex(BraceExpansionError, "must contain"):
            expand_braces("{abc}")

    def test_incomplete_range_rejected(self) -> None:
        for pattern in ("{1..}", "{..3}", "{1...3}", "{1..2..}", "{1..2..x}"):
            with self.subTest(pattern=pattern):
                with self.assertRaises(BraceExpansionError):
                    expand_braces(pattern)

    def test_trailing_backslash_rejected(self) -> None:
        with self.assertRaisesRegex(BraceExpansionError, "trailing backslash"):
            expand_braces("abc\\")
        with self.assertRaisesRegex(BraceExpansionError, "trailing backslash"):
            expand_braces("{a,\\")

    def test_errors_are_value_errors(self) -> None:
        self.assertTrue(issubclass(BraceExpansionError, ValueError))
        self.assertTrue(issubclass(ExpansionLimitError, BraceExpansionError))

    def test_non_string_pattern_rejected(self) -> None:
        for bad in (None, 5, b"{a,b}", ["{a,b}"]):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    expand_braces(bad)  # type: ignore[arg-type]
                with self.assertRaises(TypeError):
                    count_expansions(bad)  # type: ignore[arg-type]


class TestExpansionLimits(unittest.TestCase):
    def test_default_limit_value(self) -> None:
        self.assertEqual(DEFAULT_MAX_EXPANSIONS, 1024)
        self.assertEqual(len(expand_braces("{1..1024}")), 1024)
        with self.assertRaises(ExpansionLimitError):
            expand_braces("{1..1025}")

    def test_limit_is_inclusive(self) -> None:
        self.assertEqual(
            expand_braces("{a,b}{1..3}", max_expansions=6),
            ["a1", "a2", "a3", "b1", "b2", "b3"],
        )

    def test_limit_exceeded_by_product(self) -> None:
        with self.assertRaisesRegex(ExpansionLimitError, "more than 5 results"):
            expand_braces("{a,b}{1..3}", max_expansions=5)

    def test_huge_range_rejected_without_materialising(self) -> None:
        with self.assertRaises(ExpansionLimitError):
            expand_braces("{1..1000000000000}{1..1000000000000}")

    def test_limit_of_one_allows_literals(self) -> None:
        self.assertEqual(expand_braces("abc", max_expansions=1), ["abc"])
        with self.assertRaises(ExpansionLimitError):
            expand_braces("{a,b}", max_expansions=1)

    def test_non_positive_limit_rejected(self) -> None:
        for bad in (0, -1):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(BraceExpansionError, "at least 1"):
                    expand_braces("a", max_expansions=bad)

    def test_non_integer_limit_rejected(self) -> None:
        for bad in (True, 2.0, "10", None):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    expand_braces("a", max_expansions=bad)  # type: ignore[arg-type]


class TestCountExpansions(unittest.TestCase):
    def test_counts_match_expansion(self) -> None:
        for pattern in ("", "abc", "{a,b}", "{a,b}{1..3}", "{1..10..3}", "{z..a}"):
            with self.subTest(pattern=pattern):
                self.assertEqual(count_expansions(pattern), len(expand_braces(pattern)))

    def test_counts_huge_patterns_without_limit(self) -> None:
        self.assertEqual(count_expansions("{1..1000000}{a,b}"), 2_000_000)

    def test_count_rejects_malformed_pattern(self) -> None:
        with self.assertRaises(BraceExpansionError):
            count_expansions("{a,b")


class TestDeterminism(unittest.TestCase):
    def test_repeated_calls_are_identical(self) -> None:
        pattern = "{x,y,z}/{03..1}/{a..c}"
        first = expand_braces(pattern)
        self.assertEqual(len(first), 27)
        self.assertEqual(first[:3], ["x/03/a", "x/03/b", "x/03/c"])
        for _ in range(3):
            self.assertEqual(expand_braces(pattern), first)


if __name__ == "__main__":
    unittest.main()
