import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28b_semver_range_031 import (
    Comparator,
    Version,
    VersionRange,
    matching_versions,
    parse_range,
    parse_version,
    resolve_version,
)

RELEASES = ["0.0.3", "0.0.4", "0.2.3", "0.2.9", "0.3.0", "1.2.3", "1.2.9", "1.3.0", "1.10.0", "2.0.0"]


def as_strings(versions: list[Version]) -> list[str]:
    return [str(version) for version in versions]


class TestParseVersion(unittest.TestCase):
    def test_parses_components(self) -> None:
        self.assertEqual(parse_version("1.20.300"), Version(1, 20, 300))
        self.assertEqual(parse_version("0.0.0"), Version(0, 0, 0))

    def test_str_round_trips(self) -> None:
        self.assertEqual(str(parse_version("10.0.7")), "10.0.7")

    def test_ordering_is_numeric(self) -> None:
        self.assertLess(parse_version("1.9.0"), parse_version("1.10.0"))
        self.assertLess(parse_version("0.9.99"), parse_version("1.0.0"))

    def test_rejects_malformed(self) -> None:
        for text in ["", "1", "1.2", "1.2.3.4", "v1.2.3", "01.2.3", "1.02.3", "1.2.03",
                     " 1.2.3", "1.2.3 ", "1.2.3-beta", "1.2.3+build", "a.b.c", "1..3", "-1.2.3"]:
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_version(text)

    def test_rejects_non_string(self) -> None:
        for value in [None, 123, 1.2, (1, 2, 3)]:
            with self.subTest(value=value), self.assertRaises(TypeError):
                parse_version(value)  # type: ignore[arg-type]

    def test_version_validates_fields(self) -> None:
        with self.assertRaises(ValueError):
            Version(1, -1, 0)
        with self.assertRaises(TypeError):
            Version(1, "2", 0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            Version(True, 0, 0)

    def test_version_is_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            Version(1, 2, 3).major = 4  # type: ignore[misc]


class TestParseRange(unittest.TestCase):
    def test_caret_major(self) -> None:
        self.assertEqual(str(parse_range("^1.2.3")), ">=1.2.3 <2.0.0")

    def test_caret_zero_major(self) -> None:
        self.assertEqual(str(parse_range("^0.2.3")), ">=0.2.3 <0.3.0")

    def test_caret_zero_minor(self) -> None:
        self.assertEqual(str(parse_range("^0.0.3")), ">=0.0.3 <0.0.4")
        self.assertEqual(str(parse_range("^0.0.0")), ">=0.0.0 <0.0.1")

    def test_tilde(self) -> None:
        self.assertEqual(str(parse_range("~1.2.3")), ">=1.2.3 <1.3.0")
        self.assertEqual(str(parse_range("~0.0.1")), ">=0.0.1 <0.1.0")

    def test_bounds(self) -> None:
        self.assertEqual(
            parse_range(">=1.0.0 <2.0.0"),
            VersionRange((Comparator(">=", Version(1, 0, 0)), Comparator("<", Version(2, 0, 0)))),
        )

    def test_extra_whitespace_is_ignored(self) -> None:
        self.assertEqual(str(parse_range("  >=1.0.0\t <2.0.0 ")), ">=1.0.0 <2.0.0")

    def test_rejects_empty(self) -> None:
        for text in ["", "   ", "\t\n"]:
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_range(text)

    def test_rejects_malformed_terms(self) -> None:
        for text in ["1.2.3", ">1.2.3", "<=1.2.3", "=1.2.3", "^", "~", ">= 1.2.3",
                     "^1.2", "~v1.2.3", "^1.2.3 junk", "^^1.2.3", "*", "1.x"]:
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_range(text)

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            parse_range(None)  # type: ignore[arg-type]

    def test_empty_comparators_rejected(self) -> None:
        with self.assertRaises(ValueError):
            VersionRange(())

    def test_unknown_operator_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Comparator(">", Version(1, 0, 0))  # type: ignore[arg-type]


class TestContains(unittest.TestCase):
    def test_boundaries(self) -> None:
        version_range = parse_range("^1.2.3")
        self.assertFalse(version_range.contains(Version(1, 2, 2)))
        self.assertTrue(version_range.contains(Version(1, 2, 3)))
        self.assertTrue(version_range.contains(Version(1, 99, 99)))
        self.assertFalse(version_range.contains(Version(2, 0, 0)))

    def test_contradictory_range_matches_nothing(self) -> None:
        version_range = parse_range(">=2.0.0 <1.0.0")
        self.assertFalse(version_range.contains(Version(1, 5, 0)))
        self.assertEqual(matching_versions(version_range, RELEASES), [])


class TestMatchingVersions(unittest.TestCase):
    def test_caret(self) -> None:
        self.assertEqual(as_strings(matching_versions("^1.2.3", RELEASES)), ["1.2.3", "1.2.9", "1.3.0", "1.10.0"])
        self.assertEqual(as_strings(matching_versions("^0.2.3", RELEASES)), ["0.2.3", "0.2.9"])
        self.assertEqual(as_strings(matching_versions("^0.0.3", RELEASES)), ["0.0.3"])

    def test_tilde(self) -> None:
        self.assertEqual(as_strings(matching_versions("~1.2.3", RELEASES)), ["1.2.3", "1.2.9"])

    def test_lower_and_upper_bounds(self) -> None:
        self.assertEqual(as_strings(matching_versions(">=1.3.0", RELEASES)), ["1.3.0", "1.10.0", "2.0.0"])
        self.assertEqual(as_strings(matching_versions("<0.2.3", RELEASES)), ["0.0.3", "0.0.4"])
        self.assertEqual(as_strings(matching_versions(">=0.2.9 <1.2.9", RELEASES)), ["0.2.9", "0.3.0", "1.2.3"])

    def test_combined_terms_intersect(self) -> None:
        self.assertEqual(as_strings(matching_versions("^1.0.0 <1.3.0", RELEASES)), ["1.2.3", "1.2.9"])

    def test_order_independent_and_deduplicated(self) -> None:
        shuffled = ["1.10.0", "1.2.3", "1.3.0", "1.2.3", "1.2.9"]
        self.assertEqual(as_strings(matching_versions("^1.2.3", shuffled)), ["1.2.3", "1.2.9", "1.3.0", "1.10.0"])
        self.assertEqual(matching_versions("^1.2.3", reversed(shuffled)), matching_versions("^1.2.3", shuffled))

    def test_accepts_parsed_range(self) -> None:
        self.assertEqual(matching_versions(parse_range("~1.2.3"), RELEASES), matching_versions("~1.2.3", RELEASES))

    def test_empty_candidates(self) -> None:
        self.assertEqual(matching_versions("^1.0.0", []), [])

    def test_malformed_candidate_raises(self) -> None:
        with self.assertRaises(ValueError):
            matching_versions("^1.0.0", ["1.0.0", "1.0"])

    def test_single_string_candidates_rejected(self) -> None:
        with self.assertRaises(TypeError):
            matching_versions("^1.0.0", "1.0.0")

    def test_non_string_candidate_raises(self) -> None:
        with self.assertRaises(TypeError):
            matching_versions("^1.0.0", ["1.0.0", 2])  # type: ignore[list-item]

    def test_malformed_range_raises(self) -> None:
        with self.assertRaises(ValueError):
            matching_versions("^1.0", RELEASES)


class TestResolveVersion(unittest.TestCase):
    def test_returns_highest_match(self) -> None:
        self.assertEqual(resolve_version("^1.2.3", RELEASES), Version(1, 10, 0))
        self.assertEqual(resolve_version("~0.2.0", RELEASES), Version(0, 2, 9))
        self.assertEqual(resolve_version(">=0.0.0", RELEASES), Version(2, 0, 0))

    def test_no_match_returns_none(self) -> None:
        self.assertIsNone(resolve_version("^3.0.0", RELEASES))
        self.assertIsNone(resolve_version("<0.0.3", RELEASES))

    def test_empty_candidates_returns_none(self) -> None:
        self.assertIsNone(resolve_version("^1.0.0", []))


if __name__ == "__main__":
    unittest.main()
