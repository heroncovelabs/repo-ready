import unittest

from repo_ready.glob_bracket_expander import (
    BraceExpansionError,
    count_expansions,
    expand_braces,
)


class TestExpand(unittest.TestCase):
    def test_no_braces(self) -> None:
        self.assertEqual(expand_braces("src/a.py"), ["src/a.py"])
        self.assertEqual(expand_braces(""), [""])

    def test_list(self) -> None:
        self.assertEqual(expand_braces("f.{a,b,c}"), ["f.a", "f.b", "f.c"])

    def test_list_keeps_duplicates_and_spaces(self) -> None:
        self.assertEqual(expand_braces("{a,a, b}"), ["a", "a", " b"])

    def test_int_range(self) -> None:
        self.assertEqual(expand_braces("{1..5}"), ["1", "2", "3", "4", "5"])

    def test_descending_and_negative(self) -> None:
        self.assertEqual(expand_braces("{3..1}"), ["3", "2", "1"])
        self.assertEqual(expand_braces("{-1..1}"), ["-1", "0", "1"])
        self.assertEqual(expand_braces("{2..2}"), ["2"])

    def test_zero_padded(self) -> None:
        self.assertEqual(expand_braces("{08..11}"), ["08", "09", "10", "11"])

    def test_char_range(self) -> None:
        self.assertEqual(expand_braces("{a..d}"), ["a", "b", "c", "d"])
        self.assertEqual(expand_braces("{c..a}"), ["c", "b", "a"])

    def test_cartesian_order(self) -> None:
        self.assertEqual(
            expand_braces("{a,b}-{1..2}"), ["a-1", "a-2", "b-1", "b-2"]
        )

    def test_deterministic(self) -> None:
        self.assertEqual(expand_braces("x{1..3}{a,b}"), expand_braces("x{1..3}{a,b}"))

    def test_count(self) -> None:
        self.assertEqual(count_expansions("{a,b}{1..3}"), 6)
        self.assertEqual(count_expansions("plain"), 1)


class TestLimits(unittest.TestCase):
    def test_at_limit_ok(self) -> None:
        self.assertEqual(len(expand_braces("{1..4}", max_expansions=4)), 4)

    def test_range_over_limit(self) -> None:
        with self.assertRaises(BraceExpansionError):
            expand_braces("{1..5}", max_expansions=4)

    def test_huge_range_rejected_fast(self) -> None:
        with self.assertRaises(BraceExpansionError):
            expand_braces("{1..999999999999}")

    def test_product_over_limit(self) -> None:
        with self.assertRaises(BraceExpansionError):
            expand_braces("{a,b,c}{1..3}", max_expansions=8)

    def test_invalid_limit(self) -> None:
        for bad in (0, -1, True, 1.5, "3"):
            with self.assertRaises(BraceExpansionError):
                expand_braces("a", max_expansions=bad)  # type: ignore[arg-type]


class TestErrors(unittest.TestCase):
    def test_malformed(self) -> None:
        for bad in (
            "{a,b",
            "a}",
            "{",
            "{}",
            "{a}",
            "{a,,b}",
            "{,a}",
            "{a,}",
            "{a,{b,c}}",
            "{{a,b}}",
            "{1..}",
            "{..3}",
            "{1..a}",
            "{a..E}",
            "{ab..cd}",
            "{1...3}",
        ):
            with self.subTest(pattern=bad):
                with self.assertRaises(BraceExpansionError):
                    expand_braces(bad)

    def test_non_string(self) -> None:
        with self.assertRaises(BraceExpansionError):
            expand_braces(None)  # type: ignore[arg-type]

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(BraceExpansionError, ValueError))


if __name__ == "__main__":
    unittest.main()
