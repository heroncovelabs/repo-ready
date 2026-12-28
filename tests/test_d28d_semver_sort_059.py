import itertools
import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28d_semver_sort_059 import (
    SemVer,
    SemVerError,
    compare_semver,
    parse_semver,
    sort_semver,
)

# The precedence example from section 11 of the SemVer 2.0.0 specification.
SPEC_ORDER = [
    "1.0.0-alpha",
    "1.0.0-alpha.1",
    "1.0.0-alpha.beta",
    "1.0.0-beta",
    "1.0.0-beta.2",
    "1.0.0-beta.11",
    "1.0.0-rc.1",
    "1.0.0",
]


class TestParse(unittest.TestCase):
    def test_full_version(self) -> None:
        self.assertEqual(
            parse_semver("1.2.3-rc.1+build.007"),
            SemVer(1, 2, 3, ("rc", "1"), ("build", "007")),
        )

    def test_boundary_values_round_trip(self) -> None:
        for text in ("0.0.0", "1.0.0-0", "1.0.0-0a", "1.0.0--", "1.0.0-x-y.-",
                     "1.0.0+00", "99999999999999999999.0.0"):
            with self.subTest(text=text):
                self.assertEqual(str(parse_semver(text)), text)

    def test_malformed_strings_raise(self) -> None:
        for text in ("", " ", "1", "1.2", "1.2.3.4", "v1.2.3", " 1.2.3", "1.2.3 ",
                     "1.2.3\n", "01.2.3", "1.02.3", "1.2.03", "-1.2.3", "1.2.3-",
                     "1.2.3+", "1.2.3-01", "1.2.3-a..b", "1.2.3-a.", "1.2.3+a..b",
                     "1.2.3+a+b", "1.2.3-a_b", "\u0661.2.3", "1.2.3-\u00e9",
                     "9" * 5000 + ".0.0"):
            with self.subTest(text=text[:20]), self.assertRaises(SemVerError):
                parse_semver(text)

    def test_non_strings_raise(self) -> None:
        for value in (None, 1, b"1.2.3", ["1.2.3"]):
            with self.subTest(value=value), self.assertRaises(SemVerError):
                parse_semver(value)  # type: ignore[arg-type]

    def test_direct_construction_is_validated(self) -> None:
        for args in ((-1, 0, 0), (True, 0, 0), ("1", 0, 0), (10**5000, 0, 0),
                     (1, 0, 0, ["a"]), (1, 0, 0, ("01",)), (1, 0, 0, ("",)),
                     (1, 0, 0, (), ("a.b",)), (1, 0, 0, (), (1,))):
            with self.subTest(args=args[1:]), self.assertRaises(SemVerError):
                SemVer(*args)  # type: ignore[arg-type]

    def test_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            parse_semver("1.0.0").major = 2  # type: ignore[misc]


class TestCompare(unittest.TestCase):
    def test_spec_precedence(self) -> None:
        for low, high in itertools.combinations(SPEC_ORDER, 2):
            with self.subTest(low=low, high=high):
                self.assertEqual(compare_semver(low, high), -1)
                self.assertEqual(compare_semver(high, low), 1)

    def test_core_is_numeric(self) -> None:
        self.assertEqual(compare_semver("1.9.0", "1.10.0"), -1)
        self.assertEqual(compare_semver("2.0.0", "10.0.0"), -1)

    def test_huge_numeric_prerelease(self) -> None:
        self.assertEqual(compare_semver("1.0.0-9", "1.0.0-1" + "0" * 5000), -1)

    def test_build_is_ignored(self) -> None:
        self.assertEqual(compare_semver("1.0.0+a", SemVer(1, 0, 0)), 0)

    def test_invalid_operand_raises(self) -> None:
        with self.assertRaises(SemVerError):
            compare_semver("1.0.0", "1.0")


class TestSort(unittest.TestCase):
    def test_sorts_both_directions(self) -> None:
        shuffled = SPEC_ORDER[1::2] + SPEC_ORDER[::2]
        self.assertEqual([str(v) for v in sort_semver(shuffled)], SPEC_ORDER)
        self.assertEqual(
            [str(v) for v in sort_semver(shuffled, reverse=True)], SPEC_ORDER[::-1]
        )

    def test_build_ties_are_independent_of_input_order(self) -> None:
        expected = ["1.0.0", "1.0.0+a", "1.0.0+a.1", "1.0.0+b"]
        for order in itertools.permutations(expected):
            self.assertEqual([str(v) for v in sort_semver(order)], expected)

    def test_empty_generator_and_duplicates(self) -> None:
        self.assertEqual(sort_semver([]), [])
        result = sort_semver(v for v in ("2.0.0", SemVer(1, 0, 0), "2.0.0"))
        self.assertEqual([str(v) for v in result], ["1.0.0", "2.0.0", "2.0.0"])

    def test_invalid_input_raises(self) -> None:
        for value in ("1.0.0", "", b"", None, 5, ["1.0.0", ""], [None]):
            with self.subTest(value=value), self.assertRaises(SemVerError):
                sort_semver(value)  # type: ignore[arg-type]
        with self.assertRaises(SemVerError):
            sort_semver([], reverse="no")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
