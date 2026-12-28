import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28b_semver_range_051 import (
    OPERATORS,
    Comparator,
    SemverRange,
    Version,
    parse_range,
    parse_version,
    resolve_versions,
)

CANDIDATES = [
    "0.0.3",
    "0.0.4",
    "0.1.0",
    "0.1.9",
    "0.2.0",
    "1.0.0",
    "1.2.2",
    "1.2.3",
    "1.2.9",
    "1.3.0",
    "1.9.9",
    "2.0.0",
    "2.1.0",
]


def resolved(text: str, candidates: list[str] = CANDIDATES) -> list[str]:
    return [str(v) for v in resolve_versions(text, candidates)]


class TestParseVersion(unittest.TestCase):
    def test_parses_components(self) -> None:
        self.assertEqual(parse_version("1.22.333"), Version(1, 22, 333))

    def test_zero_is_valid(self) -> None:
        self.assertEqual(parse_version("0.0.0"), Version(0, 0, 0))

    def test_str_round_trip(self) -> None:
        self.assertEqual(str(parse_version("4.5.6")), "4.5.6")

    def test_ordering_is_semver_ordering(self) -> None:
        self.assertLess(parse_version("1.9.9"), parse_version("1.10.0"))
        self.assertLess(parse_version("1.2.9"), parse_version("1.3.0"))

    def test_rejects_malformed(self) -> None:
        for text in ["", "1", "1.2", "1.2.3.4", "v1.2.3", "1.2.3-rc.1", "1.2.3+build",
                     " 1.2.3", "1.2.3 ", "01.2.3", "1.02.3", "1.2.-3", "a.b.c", "1..3"]:
            with self.subTest(text=text):
                with self.assertRaises(ValueError):
                    parse_version(text)

    def test_rejects_non_string(self) -> None:
        for value in [None, 123, 1.2, ("1", "2", "3")]:
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    parse_version(value)  # type: ignore[arg-type]


class TestVersionValidation(unittest.TestCase):
    def test_negative_component_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Version(-1, 0, 0)
        with self.assertRaises(ValueError):
            Version(0, -1, 0)
        with self.assertRaises(ValueError):
            Version(0, 0, -1)

    def test_non_int_component_rejected(self) -> None:
        with self.assertRaises(TypeError):
            Version("1", 0, 0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            Version(True, 0, 0)  # bool is not a version number

    def test_is_frozen(self) -> None:
        version = Version(1, 0, 0)
        with self.assertRaises(FrozenInstanceError):
            version.major = 2  # type: ignore[misc]


class TestComparatorValidation(unittest.TestCase):
    def test_unknown_operator_rejected(self) -> None:
        for operator in ["=", "<=", ">", "==", "!", ""]:
            with self.subTest(operator=operator):
                with self.assertRaises(ValueError):
                    Comparator(operator, Version(1, 0, 0))

    def test_version_must_be_version(self) -> None:
        with self.assertRaises(TypeError):
            Comparator("^", "1.0.0")  # type: ignore[arg-type]

    def test_matches_rejects_non_version(self) -> None:
        with self.assertRaises(TypeError):
            Comparator("^", Version(1, 0, 0)).matches("1.0.0")  # type: ignore[arg-type]

    def test_operators_constant(self) -> None:
        self.assertEqual(OPERATORS, ("^", "~", ">=", "<"))


class TestParseRange(unittest.TestCase):
    def test_caret(self) -> None:
        rng = parse_range("^1.2.3")
        self.assertEqual(rng.comparators, (Comparator("^", Version(1, 2, 3)),))

    def test_tilde_and_others(self) -> None:
        rng = parse_range("~1.2.3 >=1.0.0 <2.0.0")
        self.assertEqual(
            [c.operator for c in rng.comparators], ["~", ">=", "<"]
        )

    def test_comma_and_whitespace_separators(self) -> None:
        self.assertEqual(parse_range(">=1.0.0,<2.0.0"), parse_range(">=1.0.0 <2.0.0"))
        self.assertEqual(parse_range(" >=1.0.0 ,  <2.0.0 "), parse_range(">=1.0.0 <2.0.0"))

    def test_rejects_empty(self) -> None:
        for text in ["", "   ", "\t\n"]:
            with self.subTest(text=text):
                with self.assertRaises(ValueError):
                    parse_range(text)

    def test_rejects_only_separators(self) -> None:
        with self.assertRaises(ValueError):
            parse_range(" , ")

    def test_rejects_bare_version_without_operator(self) -> None:
        with self.assertRaises(ValueError):
            parse_range("1.2.3")

    def test_rejects_unsupported_operators(self) -> None:
        for text in ["=1.2.3", "<=1.2.3", ">1.2.3", "==1.2.3", "*", "x"]:
            with self.subTest(text=text):
                with self.assertRaises(ValueError):
                    parse_range(text)

    def test_rejects_operator_without_version(self) -> None:
        for text in ["^", ">=", "^ 1.2.3", "~,"]:
            with self.subTest(text=text):
                with self.assertRaises(ValueError):
                    parse_range(text)

    def test_rejects_malformed_version_in_range(self) -> None:
        for text in ["^1.2", "~v1.2.3", ">=1.2.3-beta", "<01.0.0"]:
            with self.subTest(text=text):
                with self.assertRaises(ValueError):
                    parse_range(text)

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            parse_range(None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            parse_range(1)  # type: ignore[arg-type]

    def test_semver_range_requires_comparators(self) -> None:
        with self.assertRaises(ValueError):
            SemverRange(())


class TestCaretMatching(unittest.TestCase):
    def test_major_nonzero(self) -> None:
        self.assertEqual(
            resolved("^1.2.3"),
            ["1.2.3", "1.2.9", "1.3.0", "1.9.9"],
        )

    def test_major_zero_minor_nonzero(self) -> None:
        self.assertEqual(resolved("^0.1.0"), ["0.1.0", "0.1.9"])

    def test_zero_zero_patch(self) -> None:
        self.assertEqual(resolved("^0.0.3"), ["0.0.3"])

    def test_lower_bound_inclusive_upper_exclusive(self) -> None:
        rng = parse_range("^1.2.3")
        self.assertTrue(rng.matches(Version(1, 2, 3)))
        self.assertFalse(rng.matches(Version(1, 2, 2)))
        self.assertTrue(rng.matches(Version(1, 9, 9)))
        self.assertFalse(rng.matches(Version(2, 0, 0)))

    def test_zero_minor_boundary(self) -> None:
        rng = parse_range("^0.2.0")
        self.assertTrue(rng.matches(Version(0, 2, 99)))
        self.assertFalse(rng.matches(Version(0, 3, 0)))


class TestTildeMatching(unittest.TestCase):
    def test_patch_level_only(self) -> None:
        self.assertEqual(resolved("~1.2.3"), ["1.2.3", "1.2.9"])

    def test_zero_major(self) -> None:
        self.assertEqual(resolved("~0.1.0"), ["0.1.0", "0.1.9"])

    def test_upper_bound_exclusive(self) -> None:
        rng = parse_range("~1.2.3")
        self.assertFalse(rng.matches(Version(1, 3, 0)))
        self.assertFalse(rng.matches(Version(1, 2, 2)))


class TestComparisonOperators(unittest.TestCase):
    def test_greater_equal(self) -> None:
        self.assertEqual(resolved(">=1.3.0"), ["1.3.0", "1.9.9", "2.0.0", "2.1.0"])

    def test_less_than(self) -> None:
        self.assertEqual(
            resolved("<0.1.0"),
            ["0.0.3", "0.0.4"],
        )

    def test_conjunction(self) -> None:
        self.assertEqual(resolved(">=1.0.0 <2.0.0"), ["1.0.0", "1.2.2", "1.2.3", "1.2.9", "1.3.0", "1.9.9"])

    def test_conjunction_can_be_empty(self) -> None:
        self.assertEqual(resolved(">=2.1.0 <2.1.0"), [])

    def test_range_on_version_zero(self) -> None:
        self.assertEqual(resolved(">=0.0.0"), [str(v) for v in sorted(parse_version(c) for c in CANDIDATES)])


class TestResolveVersions(unittest.TestCase):
    def test_output_is_sorted_ascending(self) -> None:
        shuffled = ["1.2.9", "0.1.0", "1.2.3", "0.1.9"]
        self.assertEqual(resolved("^0.1.0", shuffled), ["0.1.0", "0.1.9"])
        self.assertEqual(resolved(">=0.0.0", shuffled), ["0.1.0", "0.1.9", "1.2.3", "1.2.9"])

    def test_duplicates_are_removed(self) -> None:
        self.assertEqual(resolved("^1.0.0", ["1.0.0", "1.0.0", "1.1.0", "1.0.0"]), ["1.0.0", "1.1.0"])

    def test_accepts_version_objects_and_strings_mixed(self) -> None:
        result = resolve_versions("^1.0.0", [Version(1, 5, 0), "1.1.0"])
        self.assertEqual(result, (Version(1, 1, 0), Version(1, 5, 0)))

    def test_accepts_semver_range_object(self) -> None:
        rng = parse_range("~1.2.3")
        self.assertEqual(resolve_versions(rng, ["1.2.3", "1.3.0"]), (Version(1, 2, 3),))

    def test_empty_candidates(self) -> None:
        self.assertEqual(resolve_versions("^1.0.0", []), ())

    def test_accepts_generator(self) -> None:
        self.assertEqual(resolve_versions("<1.0.0", (v for v in ["0.5.0", "1.0.0"])), (Version(0, 5, 0),))

    def test_no_match_returns_empty_tuple(self) -> None:
        self.assertEqual(resolve_versions("^3.0.0", ["1.0.0", "2.0.0"]), ())

    def test_returns_tuple(self) -> None:
        self.assertIsInstance(resolve_versions("^1.0.0", ["1.0.0"]), tuple)

    def test_malformed_candidate_rejected(self) -> None:
        with self.assertRaises(ValueError):
            resolve_versions("^1.0.0", ["1.0.0", "1.0"])
        with self.assertRaises(ValueError):
            resolve_versions("^1.0.0", ["1.0.0-rc.1"])

    def test_non_string_candidate_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_versions("^1.0.0", [1, 2])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            resolve_versions("^1.0.0", [None])  # type: ignore[list-item]

    def test_bare_string_candidates_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_versions("^1.0.0", "1.0.0")  # type: ignore[arg-type]

    def test_malformed_range_rejected(self) -> None:
        with self.assertRaises(ValueError):
            resolve_versions("", ["1.0.0"])
        with self.assertRaises(ValueError):
            resolve_versions("1.0.0", ["1.0.0"])

    def test_invalid_range_type_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_versions(None, ["1.0.0"])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            resolve_versions(["^1.0.0"], ["1.0.0"])  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
