import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28b_semver_range_011 import (
    Comparator,
    Version,
    VersionRange,
    matching_versions,
    max_satisfying,
    parse_range,
    parse_version,
)

RELEASES = ["0.0.1", "0.0.2", "0.1.0", "0.1.5", "0.2.0", "1.0.0", "1.2.3", "1.2.9", "1.3.0", "1.9.9", "2.0.0", "2.1.0"]


def names(versions: list[Version]) -> list[str]:
    return [str(v) for v in versions]


class TestParseVersion(unittest.TestCase):
    def test_parses_components(self) -> None:
        self.assertEqual(parse_version("1.22.333"), Version(1, 22, 333))
        self.assertEqual(parse_version("0.0.0"), Version(0, 0, 0))
        self.assertEqual(str(parse_version("10.0.7")), "10.0.7")

    def test_ordering_is_numeric(self) -> None:
        self.assertLess(parse_version("1.9.0"), parse_version("1.10.0"))
        self.assertLess(parse_version("0.9.9"), parse_version("1.0.0"))

    def test_malformed_raises_value_error(self) -> None:
        for bad in ("", " ", "1", "1.2", "1.2.3.4", "v1.2.3", "01.2.3", "1.02.3", "1.2.03",
                    " 1.2.3", "1.2.3 ", "1.2.3\n", "1.2.3-beta", "1.2.3+build", "a.b.c", "-1.2.3", "1..3"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_version(bad)

    def test_non_string_raises_type_error(self) -> None:
        for bad in (None, 123, 1.2, (1, 2, 3)):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                parse_version(bad)  # type: ignore[arg-type]

    def test_version_is_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            parse_version("1.0.0").major = 2  # type: ignore[misc]


class TestParseRange(unittest.TestCase):
    def test_caret_major(self) -> None:
        self.assertEqual(str(parse_range("^1.2.3")), ">=1.2.3 <2.0.0")

    def test_caret_zero_major(self) -> None:
        self.assertEqual(str(parse_range("^0.2.3")), ">=0.2.3 <0.3.0")
        self.assertEqual(str(parse_range("^0.0.3")), ">=0.0.3 <0.0.4")
        self.assertEqual(str(parse_range("^0.0.0")), ">=0.0.0 <0.0.1")

    def test_tilde(self) -> None:
        self.assertEqual(str(parse_range("~1.2.3")), ">=1.2.3 <1.3.0")
        self.assertEqual(str(parse_range("~0.0.1")), ">=0.0.1 <0.1.0")

    def test_plain_bounds(self) -> None:
        self.assertEqual(
            parse_range(">=1.0.0 <2.0.0"),
            VersionRange((Comparator(">=", Version(1, 0, 0)), Comparator("<", Version(2, 0, 0)))),
        )

    def test_extra_whitespace_is_ignored(self) -> None:
        self.assertEqual(parse_range("  >=1.0.0 \t <2.0.0\n"), parse_range(">=1.0.0 <2.0.0"))

    def test_empty_raises(self) -> None:
        for bad in ("", "   ", "\t\n"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_range(bad)

    def test_malformed_raises(self) -> None:
        for bad in ("1.2.3", ">1.2.3", "<=1.2.3", "=1.2.3", "^", "~", ">=", "^1.2", "~v1.2.3",
                    ">= 1.2.3", "^1.2.3 junk", "^^1.2.3", "*", "1.x", "^1.2.3||^2.0.0"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_range(bad)

    def test_non_string_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_range(None)  # type: ignore[arg-type]


class TestMatchingVersions(unittest.TestCase):
    def test_caret(self) -> None:
        self.assertEqual(names(matching_versions("^1.2.3", RELEASES)), ["1.2.3", "1.2.9", "1.3.0", "1.9.9"])
        self.assertEqual(names(matching_versions("^0.1.0", RELEASES)), ["0.1.0", "0.1.5"])
        self.assertEqual(names(matching_versions("^0.0.1", RELEASES)), ["0.0.1"])

    def test_tilde(self) -> None:
        self.assertEqual(names(matching_versions("~1.2.3", RELEASES)), ["1.2.3", "1.2.9"])

    def test_bounds_are_inclusive_lower_exclusive_upper(self) -> None:
        self.assertEqual(names(matching_versions(">=1.3.0 <2.0.0", RELEASES)), ["1.3.0", "1.9.9"])
        self.assertEqual(names(matching_versions("<0.1.0", RELEASES)), ["0.0.1", "0.0.2"])
        self.assertEqual(names(matching_versions(">=2.1.0", RELEASES)), ["2.1.0"])

    def test_combined_comparators_intersect(self) -> None:
        self.assertEqual(names(matching_versions("^1.0.0 <1.3.0", RELEASES)), ["1.0.0", "1.2.3", "1.2.9"])

    def test_contradictory_range_matches_nothing(self) -> None:
        self.assertEqual(matching_versions(">=2.0.0 <1.0.0", RELEASES), [])

    def test_empty_versions(self) -> None:
        self.assertEqual(matching_versions("^1.0.0", []), [])
        self.assertIsNone(max_satisfying("^1.0.0", []))

    def test_sorted_and_deduplicated_regardless_of_input_order(self) -> None:
        shuffled = ["1.9.9", "1.2.3", "1.10.0", "1.2.3", "1.3.0"]
        forward = matching_versions("^1.0.0", shuffled)
        backward = matching_versions("^1.0.0", reversed(shuffled))
        self.assertEqual(forward, backward)
        self.assertEqual(names(forward), ["1.2.3", "1.3.0", "1.9.9", "1.10.0"])

    def test_accepts_parsed_range_and_generator(self) -> None:
        version_range = parse_range("~0.1.0")
        self.assertEqual(names(matching_versions(version_range, (v for v in RELEASES))), ["0.1.0", "0.1.5"])

    def test_malformed_candidate_raises(self) -> None:
        with self.assertRaises(ValueError):
            matching_versions("^1.0.0", ["1.0.0", "v1.1.0"])
        with self.assertRaises(TypeError):
            matching_versions("^1.0.0", ["1.0.0", None])  # type: ignore[list-item]

    def test_bare_string_versions_raise(self) -> None:
        with self.assertRaises(TypeError):
            matching_versions("^1.0.0", "1.0.0")

    def test_malformed_range_raises(self) -> None:
        with self.assertRaises(ValueError):
            matching_versions("", RELEASES)


class TestMaxSatisfying(unittest.TestCase):
    def test_returns_highest_match(self) -> None:
        self.assertEqual(max_satisfying("^1.0.0", RELEASES), Version(1, 9, 9))
        self.assertEqual(max_satisfying("~1.2.0", RELEASES), Version(1, 2, 9))
        self.assertEqual(max_satisfying(">=0.0.0", RELEASES), Version(2, 1, 0))

    def test_no_match_returns_none(self) -> None:
        self.assertIsNone(max_satisfying("^3.0.0", RELEASES))
        self.assertIsNone(max_satisfying("<0.0.1", RELEASES))


if __name__ == "__main__":
    unittest.main()
