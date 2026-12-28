import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28b_semver_range_171 import (
    Comparator,
    SemVer,
    SemverRange,
    SemverRangeError,
    max_satisfying,
    parse_range,
    parse_version,
    resolve_range,
    satisfies,
)

RELEASES = [
    "0.0.3", "0.0.4", "0.1.0", "0.2.3", "0.2.9", "0.3.0",
    "1.0.0", "1.2.2", "1.2.3", "1.2.9", "1.3.0", "1.9.9",
    "2.0.0", "2.1.0",
]


def versions(items: tuple[SemVer, ...]) -> list[str]:
    return [str(v) for v in items]


class TestParseVersion(unittest.TestCase):
    def test_parses_core_prerelease_and_build(self) -> None:
        v = parse_version("1.2.3-rc.1+build.5")
        self.assertEqual((v.major, v.minor, v.patch), (1, 2, 3))
        self.assertEqual(v.prerelease, ("rc", "1"))
        self.assertEqual(v.build, ("build", "5"))
        self.assertTrue(v.is_prerelease)
        self.assertEqual(str(v), "1.2.3-rc.1+build.5")

    def test_zero_version(self) -> None:
        v = parse_version("0.0.0")
        self.assertEqual(v.core(), (0, 0, 0))
        self.assertFalse(v.is_prerelease)

    def test_large_components_are_exact(self) -> None:
        big = str(10**30)
        self.assertEqual(parse_version(f"{big}.0.0").major, 10**30)

    def test_rejects_malformed_strings(self) -> None:
        bad = [
            "", "1", "1.2", "1.2.3.4", "v1.2.3", " 1.2.3", "1.2.3 ",
            "01.2.3", "1.02.3", "1.2.03", "1.2.3-", "1.2.3+", "1.2.3-01",
            "1.2.3-a..b", "1.2.3+a..b", "1.2.3-a_b", "1.-2.3", "a.b.c",
            "1.2.3\n", "\u0661.2.3", "1.2.3-\u00e9",
        ]
        for text in bad:
            with self.subTest(text=text):
                with self.assertRaises(SemverRangeError):
                    parse_version(text)

    def test_rejects_wrong_type(self) -> None:
        for value in (None, 1, 1.0, b"1.2.3", ["1.2.3"], ("1", "2", "3")):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    parse_version(value)  # type: ignore[arg-type]

    def test_overlong_numeric_component_is_a_range_error(self) -> None:
        with self.assertRaises(SemverRangeError):
            parse_version("1." + "9" * 6000 + ".0")

    def test_semver_is_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            parse_version("1.2.3").major = 4  # type: ignore[misc]


class TestSemVerValidation(unittest.TestCase):
    def test_direct_construction_validates_types(self) -> None:
        with self.assertRaises(TypeError):
            SemVer("1", 2, 3)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            SemVer(True, 2, 3)  # bool is not an int here
        with self.assertRaises(TypeError):
            SemVer(1, 2, 3, prerelease=["rc"])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            SemVer(1, 2, 3, prerelease=(1,))  # type: ignore[arg-type]

    def test_direct_construction_rejects_negative_and_bad_identifiers(self) -> None:
        with self.assertRaises(SemverRangeError):
            SemVer(-1, 0, 0)
        with self.assertRaises(SemverRangeError):
            SemVer(1, 0, 0, prerelease=("01",))
        with self.assertRaises(SemverRangeError):
            SemVer(1, 0, 0, build=("",))

    def test_build_metadata_may_have_leading_zeros(self) -> None:
        self.assertEqual(parse_version("1.0.0+001").build, ("001",))


class TestPrecedenceAndOrdering(unittest.TestCase):
    def ordered(self, *items: str) -> list[str]:
        return [str(v) for v in sorted((parse_version(i) for i in items), key=SemVer.sort_key)]

    def test_prerelease_sorts_before_release(self) -> None:
        self.assertEqual(
            self.ordered("1.0.0", "1.0.0-rc.1"),
            ["1.0.0-rc.1", "1.0.0"],
        )

    def test_spec_example_precedence_chain(self) -> None:
        chain = [
            "1.0.0-alpha", "1.0.0-alpha.1", "1.0.0-alpha.beta", "1.0.0-beta",
            "1.0.0-beta.2", "1.0.0-beta.11", "1.0.0-rc.1", "1.0.0",
        ]
        self.assertEqual(self.ordered(*reversed(chain)), chain)

    def test_numeric_identifiers_compare_numerically(self) -> None:
        self.assertEqual(
            self.ordered("1.0.0-2", "1.0.0-10", "1.0.0-1"),
            ["1.0.0-1", "1.0.0-2", "1.0.0-10"],
        )

    def test_numeric_identifier_before_alphanumeric(self) -> None:
        self.assertEqual(self.ordered("1.0.0-a", "1.0.0-9"), ["1.0.0-9", "1.0.0-a"])

    def test_build_metadata_ignored_for_precedence_but_breaks_ties(self) -> None:
        a = parse_version("1.0.0+b")
        b = parse_version("1.0.0+a")
        self.assertEqual(a.precedence_key(), b.precedence_key())
        self.assertEqual(self.ordered("1.0.0+b", "1.0.0+a"), ["1.0.0+a", "1.0.0+b"])

    def test_sort_key_is_total_for_distinct_versions(self) -> None:
        self.assertLess(parse_version("1.9.9").sort_key(), parse_version("2.0.0").sort_key())


class TestParseRange(unittest.TestCase):
    def test_caret_full_version_upper_bounds(self) -> None:
        cases = {
            "^1.2.3": ("1.2.3", "2.0.0"),
            "^0.2.3": ("0.2.3", "0.3.0"),
            "^0.0.3": ("0.0.3", "0.0.4"),
        }
        for text, (lower, upper) in cases.items():
            with self.subTest(text=text):
                r = parse_range(text)
                self.assertEqual(str(r.comparators[0].version), lower)
                self.assertEqual(r.comparators[0].operator, ">=")
                self.assertEqual(str(r.comparators[1].version), upper)
                self.assertEqual(r.comparators[1].operator, "<")

    def test_caret_partial_versions(self) -> None:
        self.assertEqual(
            [str(c.version) for c in parse_range("^1.2").comparators], ["1.2.0", "2.0.0"]
        )
        self.assertEqual(
            [str(c.version) for c in parse_range("^1").comparators], ["1.0.0", "2.0.0"]
        )
        self.assertEqual(
            [str(c.version) for c in parse_range("^0.0").comparators], ["0.0.0", "0.1.0"]
        )
        self.assertEqual(
            [str(c.version) for c in parse_range("^0").comparators], ["0.0.0", "1.0.0"]
        )

    def test_tilde_upper_bounds(self) -> None:
        self.assertEqual(
            [str(c.version) for c in parse_range("~1.2.3").comparators], ["1.2.3", "1.3.0"]
        )
        self.assertEqual(
            [str(c.version) for c in parse_range("~1.2").comparators], ["1.2.0", "1.3.0"]
        )
        self.assertEqual(
            [str(c.version) for c in parse_range("~1").comparators], ["1.0.0", "2.0.0"]
        )

    def test_bare_comparators(self) -> None:
        for text, op in [(">=1.0.0", ">="), (">1.0.0", ">"), ("<=1.0.0", "<="),
                         ("<1.0.0", "<"), ("=1.0.0", "="), ("1.0.0", "=")]:
            with self.subTest(text=text):
                r = parse_range(text)
                self.assertEqual(len(r.comparators), 1)
                self.assertEqual(r.comparators[0].operator, op)
                self.assertEqual(str(r.comparators[0].version), "1.0.0")

    def test_conjunction_with_spaces_and_commas(self) -> None:
        r = parse_range(">= 1.0.0 , < 2.0.0")
        self.assertEqual([c.operator for c in r.comparators], [">=", "<"])
        self.assertEqual(r.text, ">= 1.0.0 , < 2.0.0")

    def test_surrounding_whitespace_is_ignored(self) -> None:
        self.assertEqual(parse_range("  ^1.2.3  ").text, "^1.2.3")

    def test_range_is_frozen_and_typed(self) -> None:
        r = parse_range("^1.0.0")
        self.assertIsInstance(r, SemverRange)
        self.assertIsInstance(r.comparators[0], Comparator)
        with self.assertRaises(FrozenInstanceError):
            r.text = "x"  # type: ignore[misc]

    def test_rejects_empty_and_blank(self) -> None:
        for text in ["", "   ", "\t\n"]:
            with self.subTest(text=repr(text)):
                with self.assertRaises(SemverRangeError):
                    parse_range(text)

    def test_rejects_operator_without_version(self) -> None:
        for text in [">=", "^", "~", ">= ", "^ ", ">=1.0.0 <"]:
            with self.subTest(text=text):
                with self.assertRaises(SemverRangeError):
                    parse_range(text)

    def test_rejects_stacked_operators(self) -> None:
        for text in ["^^1.0.0", "> =1.0.0", ">= >=1.0.0", "~^1.0.0", "> = 1.0.0"]:
            with self.subTest(text=text):
                with self.assertRaises(SemverRangeError):
                    parse_range(text)

    def test_rejects_empty_comparator_from_stray_separators(self) -> None:
        for text in [",1.0.0", "1.0.0,,2.0.0", ",", "1.0.0,"]:
            with self.subTest(text=text):
                with self.assertRaises(SemverRangeError):
                    parse_range(text)

    def test_rejects_partials_for_bare_and_comparison_operators(self) -> None:
        for text in ["1.2", ">=1.2", "<2", "=1", ">1.2", "<=1.2"]:
            with self.subTest(text=text):
                with self.assertRaises(SemverRangeError):
                    parse_range(text)

    def test_rejects_malformed_versions_in_range(self) -> None:
        for text in ["^1.2.3.4", "~v1.2.3", ">=01.0.0", "^1.2.3-", "x", "*", "^1.2-beta"]:
            with self.subTest(text=text):
                with self.assertRaises(SemverRangeError):
                    parse_range(text)

    def test_rejects_wrong_type(self) -> None:
        for value in (None, 1, ["^1.0.0"], b"^1.0.0"):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    parse_range(value)  # type: ignore[arg-type]


class TestComparatorAndRangeValidation(unittest.TestCase):
    def test_comparator_rejects_unknown_operator(self) -> None:
        with self.assertRaises(SemverRangeError):
            Comparator("^", parse_version("1.0.0"))
        with self.assertRaises(TypeError):
            Comparator(None, parse_version("1.0.0"))  # type: ignore[arg-type]

    def test_comparator_rejects_non_semver(self) -> None:
        with self.assertRaises(TypeError):
            Comparator(">=", "1.0.0")  # type: ignore[arg-type]

    def test_range_rejects_empty_or_foreign_comparators(self) -> None:
        with self.assertRaises(SemverRangeError):
            SemverRange(text="x", comparators=())
        with self.assertRaises(TypeError):
            SemverRange(text="x", comparators=[])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            SemverRange(text="x", comparators=("nope",))  # type: ignore[arg-type]

    def test_range_matches_rejects_non_semver(self) -> None:
        with self.assertRaises(TypeError):
            parse_range("^1.0.0").matches("1.0.0")  # type: ignore[arg-type]


class TestSatisfies(unittest.TestCase):
    def test_caret_boundaries(self) -> None:
        self.assertTrue(satisfies("1.2.3", "^1.2.3"))
        self.assertTrue(satisfies("1.9.9", "^1.2.3"))
        self.assertFalse(satisfies("2.0.0", "^1.2.3"))
        self.assertFalse(satisfies("1.2.2", "^1.2.3"))
        self.assertTrue(satisfies("0.2.9", "^0.2.3"))
        self.assertFalse(satisfies("0.3.0", "^0.2.3"))
        self.assertTrue(satisfies("0.0.3", "^0.0.3"))
        self.assertFalse(satisfies("0.0.4", "^0.0.3"))

    def test_tilde_boundaries(self) -> None:
        self.assertTrue(satisfies("1.2.9", "~1.2.3"))
        self.assertFalse(satisfies("1.3.0", "~1.2.3"))
        self.assertFalse(satisfies("1.2.2", "~1.2.3"))
        self.assertTrue(satisfies("1.9.0", "~1"))

    def test_exact_and_comparison(self) -> None:
        self.assertTrue(satisfies("1.0.0", "1.0.0"))
        self.assertTrue(satisfies("1.0.0", "=1.0.0"))
        self.assertFalse(satisfies("1.0.1", "1.0.0"))
        self.assertTrue(satisfies("1.0.0", ">=1.0.0"))
        self.assertFalse(satisfies("1.0.0", ">1.0.0"))
        self.assertTrue(satisfies("1.0.0", "<=1.0.0"))
        self.assertFalse(satisfies("1.0.0", "<1.0.0"))

    def test_build_metadata_does_not_affect_matching(self) -> None:
        self.assertTrue(satisfies("1.0.0+meta", "1.0.0"))
        self.assertTrue(satisfies("1.2.3+x", "^1.2.3"))

    def test_prerelease_excluded_by_default(self) -> None:
        self.assertFalse(satisfies("1.3.0-beta.1", ">=1.0.0"))
        self.assertFalse(satisfies("1.3.0-beta.1", ">=1.0.0", include_prereleases=True))
        self.assertTrue(satisfies("1.3.0-beta.1", ">=1.3.0-alpha", include_prereleases=True))

    def test_prerelease_matches_only_with_same_core_prerelease_comparator(self) -> None:
        self.assertTrue(satisfies("1.2.3-beta", "^1.2.3-alpha", include_prereleases=True))
        self.assertFalse(satisfies("1.2.4-beta", "^1.2.3", include_prereleases=True))
        self.assertFalse(satisfies("1.2.3-beta", "^1.2.4-alpha", include_prereleases=True))
        self.assertFalse(satisfies("2.0.0-rc.1", ">=1.0.0 <3.0.0", include_prereleases=True))

    def test_accepts_semver_objects(self) -> None:
        self.assertTrue(satisfies(parse_version("1.5.0"), parse_range("^1.0.0")))
        self.assertTrue(satisfies(parse_version("1.5.0"), "^1.0.0"))

    def test_invalid_arguments(self) -> None:
        with self.assertRaises(SemverRangeError):
            satisfies("1.x", "^1.0.0")
        with self.assertRaises(SemverRangeError):
            satisfies("1.0.0", "^")
        with self.assertRaises(TypeError):
            satisfies(None, "^1.0.0")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            satisfies("1.0.0", None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            satisfies("1.0.0", "^1.0.0", include_prereleases=1)  # type: ignore[arg-type]


class TestResolveRange(unittest.TestCase):
    def test_resolves_caret_sorted_ascending(self) -> None:
        got = resolve_range("^1.2.3", RELEASES)
        self.assertEqual(versions(got), ["1.2.3", "1.2.9", "1.3.0", "1.9.9"])

    def test_resolves_tilde(self) -> None:
        self.assertEqual(versions(resolve_range("~1.2.2", RELEASES)), ["1.2.2", "1.2.3", "1.2.9"])

    def test_conjunction(self) -> None:
        got = resolve_range(">=1.2.0 <1.9.0", RELEASES)
        self.assertEqual(versions(got), ["1.2.2", "1.2.3", "1.2.9", "1.3.0"])

    def test_empty_candidates_gives_empty_tuple(self) -> None:
        self.assertEqual(resolve_range("^1.0.0", []), ())
        self.assertEqual(resolve_range("^1.0.0", iter(())), ())

    def test_no_match_gives_empty_tuple(self) -> None:
        self.assertEqual(resolve_range("^9.0.0", RELEASES), ())

    def test_deduplicates_and_is_deterministic(self) -> None:
        shuffled = ["1.2.3", "1.0.0", "1.2.3", "1.2.3+b", "1.0.0", "1.1.0"]
        first = resolve_range("^1.0.0", shuffled)
        second = resolve_range("^1.0.0", list(reversed(shuffled)))
        self.assertEqual(first, second)
        self.assertEqual(versions(first), ["1.0.0", "1.1.0", "1.2.3", "1.2.3+b"])

    def test_accepts_semver_candidates_mixed_with_strings(self) -> None:
        got = resolve_range("^1.0.0", [parse_version("1.4.0"), "1.1.0"])
        self.assertEqual(versions(got), ["1.1.0", "1.4.0"])

    def test_prereleases_filtered_unless_requested(self) -> None:
        candidates = ["1.0.0", "1.1.0-beta", "1.1.0"]
        self.assertEqual(versions(resolve_range("^1.0.0", candidates)), ["1.0.0", "1.1.0"])
        self.assertEqual(
            versions(resolve_range("^1.0.0", candidates, include_prereleases=True)),
            ["1.0.0", "1.1.0"],
        )
        self.assertEqual(
            versions(resolve_range("^1.1.0-alpha", candidates, include_prereleases=True)),
            ["1.1.0-beta", "1.1.0"],
        )

    def test_malformed_candidate_raises_even_if_it_would_not_match(self) -> None:
        with self.assertRaises(SemverRangeError):
            resolve_range("^9.0.0", ["1.0.0", "bogus"])

    def test_invalid_candidate_types_raise(self) -> None:
        with self.assertRaises(TypeError):
            resolve_range("^1.0.0", [None])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            resolve_range("^1.0.0", [["1.0.0"]])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            resolve_range("^1.0.0", "1.0.0")  # a bare string is not a list of versions
        with self.assertRaises(TypeError):
            resolve_range("^1.0.0", None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            resolve_range("^1.0.0", 5)  # type: ignore[arg-type]

    def test_invalid_range_and_flag_types(self) -> None:
        with self.assertRaises(TypeError):
            resolve_range(None, RELEASES)  # type: ignore[arg-type]
        with self.assertRaises(SemverRangeError):
            resolve_range("", RELEASES)
        with self.assertRaises(TypeError):
            resolve_range("^1.0.0", RELEASES, include_prereleases="yes")  # type: ignore[arg-type]

    def test_returns_tuple_of_semver(self) -> None:
        got = resolve_range("^1.0.0", ["1.0.0"])
        self.assertIsInstance(got, tuple)
        self.assertIsInstance(got[0], SemVer)


class TestMaxSatisfying(unittest.TestCase):
    def test_highest_match(self) -> None:
        self.assertEqual(str(max_satisfying("^1.2.3", RELEASES)), "1.9.9")

    def test_none_when_no_match(self) -> None:
        self.assertIsNone(max_satisfying("^3.0.0", RELEASES))

    def test_none_for_empty_candidates(self) -> None:
        self.assertIsNone(max_satisfying("^1.0.0", []))

    def test_propagates_validation_errors(self) -> None:
        with self.assertRaises(SemverRangeError):
            max_satisfying("^1.0.0", ["nope"])
        with self.assertRaises(TypeError):
            max_satisfying(None, RELEASES)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
