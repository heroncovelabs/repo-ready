import unittest

from repo_ready.glob_bracket_expander_a23p1_d23m2_021 import (
    BraceExpansionError,
    count_expansions,
    expand_braces,
)


class ExpandTests(unittest.TestCase):
    def test_plain(self):
        self.assertEqual(expand_braces("abc"), ["abc"])
        self.assertEqual(expand_braces(""), [""])

    def test_list(self):
        self.assertEqual(expand_braces("{a,b,c}"), ["a", "b", "c"])
        self.assertEqual(expand_braces("x{a,b}y"), ["xay", "xby"])

    def test_empty_option(self):
        self.assertEqual(expand_braces("f{,.bak}"), ["f", "f.bak"])

    def test_range(self):
        self.assertEqual(expand_braces("{1..5}"), ["1", "2", "3", "4", "5"])
        self.assertEqual(expand_braces("{3..1}"), ["3", "2", "1"])
        self.assertEqual(expand_braces("{-1..1}"), ["-1", "0", "1"])
        self.assertEqual(expand_braces("{2..2}"), ["2"])

    def test_padded_range(self):
        self.assertEqual(expand_braces("{01..03}"), ["01", "02", "03"])
        self.assertEqual(expand_braces("{8..010}")[-1], "010")

    def test_product_order(self):
        self.assertEqual(expand_braces("{a,b}{1..2}"), ["a1", "a2", "b1", "b2"])

    def test_literal_non_groups(self):
        self.assertEqual(expand_braces("{}"), ["{}"])
        self.assertEqual(expand_braces("{abc}"), ["{abc}"])
        self.assertEqual(expand_braces("{a..z}"), ["{a..z}"])

    def test_escapes(self):
        self.assertEqual(expand_braces(r"\{a,b\}"), ["{a,b}"])
        self.assertEqual(expand_braces(r"{a\,b,c}"), ["a,b", "c"])

    def test_deterministic(self):
        self.assertEqual(expand_braces("{b,a}"), expand_braces("{b,a}"))
        self.assertEqual(expand_braces("{b,a}"), ["b", "a"])

    def test_count(self):
        self.assertEqual(count_expansions("{a,b}{1..3}"), 6)
        self.assertEqual(count_expansions("plain"), 1)


class ErrorTests(unittest.TestCase):
    def test_unbalanced(self):
        for p in ("{a,b", "a}", "{a,b}}", "{"):
            with self.assertRaises(BraceExpansionError):
                expand_braces(p)

    def test_nested(self):
        with self.assertRaises(BraceExpansionError):
            expand_braces("{a,{b,c}}")

    def test_limit(self):
        with self.assertRaises(BraceExpansionError):
            expand_braces("{1..10}", max_results=9)
        self.assertEqual(len(expand_braces("{1..10}", max_results=10)), 10)
        with self.assertRaises(BraceExpansionError):
            expand_braces("{a,b}{c,d}{e,f}", max_results=7)

    def test_huge_range_not_built(self):
        with self.assertRaises(BraceExpansionError):
            expand_braces("{1..999999999999}")

    def test_bad_arguments(self):
        with self.assertRaises(TypeError):
            expand_braces(None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            expand_braces("a", max_results="1")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            expand_braces("a", max_results=0)
        with self.assertRaises(TypeError):
            count_expansions(1)  # type: ignore[arg-type]

    def test_error_is_value_error(self):
        self.assertTrue(issubclass(BraceExpansionError, ValueError))


if __name__ == "__main__":
    unittest.main()
