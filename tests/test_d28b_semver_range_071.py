import unittest

from repo_ready.d28b_semver_range_071 import (
    Comparator,
    SemVer,
    SemverRange,
    SemverRangeError,
    matching_versions,
    parse_range,
    parse_version,
    resolve_range,
)

CANDIDATES = [
    "0.1.0", "0.2.0", "0.2.9", "0.3.0", "0.0.3", "0.0.4",
    "1.0.0", "1.2.2", "1.2.3", "1.2.10", "1.3.0", "1.9.9", "2.0.0", "2.0.0-rc.1",
]


def strs(versions) -> list[str]:
    return [str(v) for v in versions]


class TestParseVersion(unittest.TestCase):
    def test_core_fields(self) -> None:
        v = parse_version("1.2.3")
        self.assertEqual((v.major, v.minor, v.patch), (1, 2, 3))
        self.assertEqual(v.prerelease, ())
        self.assertFalse(v.is_prerelease)

    def test_prerelease_and_build(self) -> None:
        v = parse_version("1.0.0-alpha.1+exp.sha.5114f85")
        self.assertEqual(v.prerelease, ("alpha", "1"))
        self.assertEqual(v.build, ("exp", "sha", "5114f85"))
        self.assertTrue(v.is_prerelease)
        self.assertEqual(str(v), "1.0.0-alpha.1+exp.sha.5114f85")

    def test_zero_components_are_valid(self) -> None:
        self.assertEqual(parse_version("0.0.0"), SemVer(0, 0, 0))

    def test_large_numbers(self) -> None:
        self.assertEqual(parse_version("10.20.30").minor, 20)

    def test_build_metadata_ignored_for_equality(self) -> None:
        self.assertEqual(parse_version("1.0.0+a"), parse_version("1.0.0+b"))
        self.assertEqual(hash(parse_version("1.0.0+a")), hash(parse_version("1.0.0+b")))

    def test_rejects_empty(self) -> None:
        with self.assertRaises(SemverRangeError):
            parse_version("")

    def test_rejects_wrong_type(self) -> None:
        with self.assertRaises(TypeError):
            parse_version(None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            parse_version(b"1.0.0")  # type: ignore[arg-type]

    def test_rejects_leading_zero(self) -> None:
        with self.assertRaises(SemverRangeError):
            parse_version("01.2.3")

    def test_rejects_partial_version(self) -> None:
        with self.assertRaises(SemverRangeError):
            parse_version("1.2")

    def test_rejects_v_prefix_and_whitespace(self) -> None:
        for bad in ("v1.2.3", " 1.2.3", "1.2.3 ", "1.2.3\n"):
            with self.subTest(bad=bad), self.assertRaises(SemverRangeError):
                parse_version(bad)

    def test_rejects_empty_prerelease_identifier(self) -> None:
        with self.assertRaises(SemverRangeError):
            parse_version("1.0.0-alpha..1")

    def test_rejects_leading_zero_numeric_prerelease(self) -> None:
        with self.assertRaises(SemverRangeError):
            parse_version("1.0.0-01")

    def test_rejects_non_ascii_digits(self) -> None:
        with self.assertRaises(SemverRangeError):
            parse_version("１.2.3")

    def test_rejects_negative_or_bool_components_on_direct_construction(self) -> None:
        with self.assertRaises(SemverRangeError):
            SemVer(-1, 0, 0)
        with self.assertRaises(SemverRangeError):
            SemVer(True, 0, 0)  # type: ignore[arg-type]


class TestVersionOrdering(unittest.TestCase):
    def test_numeric_not_lexical(self) -> None:
        self.assertLess(parse_version("1.2.9"), parse_version("1.2.10"))

    def test_prerelease_below_release(self) -> None:
        self.assertLess(parse_version("2.0.0-rc.1"), parse_version("2.0.0"))

    def test_prerelease_precedence_spec_example(self) -> None:
        ordered = [
            "1.0.0-alpha", "1.0.0-alpha.1", "1.0.0-alpha.beta", "1.0.0-beta",
            "1.0.0-beta.2", "1.0.0-beta.11", "1.0.0-rc.1", "1.0.0",
        ]
        versions = [parse_version(s) for s in ordered]
        self.assertEqual(sorted(reversed(versions)), versions)

    def test_numeric_identifiers_below_alphanumeric(self) -> None:
        self.assertLess(parse_version("1.0.0-1"), parse_version("1.0.0-alpha"))

    def test_comparison_operators_with_non_version(self) -> None:
        with self.assertRaises(TypeError):
            parse_version("1.0.0") < "1.0.1"  # type: ignore[operator]

    def test_equal_versions_are_equal(self) -> None:
        self.assertEqual(parse_version("1.0.0"), parse_version("1.0.0"))
        self.assertNotEqual(parse_version("1.0.0"), parse_version("1.0.0-rc.1"))


class TestParseRange(unittest.TestCase):
    def test_caret_major(self) -> None:
        r = parse_range("^1.2.3")
        self.assertEqual(strs(c.version for c in r.comparators), ["1.2.3", "2.0.0"])

    def test_caret_zero_minor(self) -> None:
        r = parse_range("^0.2.3")
        self.assertEqual(strs(c.version for c in r.comparators), ["0.2.3", "0.3.0"])

    def test_caret_zero_zero_patch(self) -> None:
        r = parse_range("^0.0.3")
        self.assertEqual(strs(c.version for c in r.comparators), ["0.0.3", "0.0.4"])

    def test_caret_partial_major(self) -> None:
        r = parse_range("^1")
        self.assertEqual(strs(c.version for c in r.comparators), ["1.0.0", "2.0.0"])

    def test_caret_partial_minor(self) -> None:
        r = parse_range("^1.2")
        self.assertEqual(strs(c.version for c in r.comparators), ["1.2.0", "2.0.0"])

    def test_caret_zero_partial_minor(self) -> None:
        r = parse_range("^0.0")
        self.assertEqual(strs(c.version for c in r.comparators), ["0.0.0", "0.1.0"])

    def test_caret_zero_partial_major(self) -> None:
        r = parse_range("^0")
        self.assertEqual(strs(c.version for c in r.comparators), ["0.0.0", "1.0.0"])

    def test_tilde_full(self) -> None:
        r = parse_range("~1.2.3")
        self.assertEqual(strs(c.version for c in r.comparators), ["1.2.3", "1.3.0"])

    def test_tilde_partial_minor(self) -> None:
        r = parse_range("~1.2")
        self.assertEqual(strs(c.version for c in r.comparators), ["1.2.0", "1.3.0"])

    def test_tilde_partial_major(self) -> None:
        r = parse_range("~1")
        self.assertEqual(strs(c.version for c in r.comparators), ["1.0.0", "2.0.0"])

    def test_bounds(self) -> None:
        r = parse_range(">=1.0.0 <2.0.0")
        self.assertEqual([c.op for c in r.comparators], [">=", "<"])

    def test_comma_separated_and_whitespace_tolerant(self) -> None:
        self.assertEqual(parse_range(">=1.0.0,<2.0.0"), parse_range(">=1.0.0 <2.0.0"))
        self.assertEqual(parse_range("  >=1.0.0   <2.0.0  "), parse_range(">=1.0.0 <2.0.0"))

    def test_combined_comparators_expand_in_order(self) -> None:
        r = parse_range("^1.0.0 ~1.2.0")
        self.assertEqual(len(r.comparators), 4)

    def test_empty_rejected(self) -> None:
        for bad in ("", "   "):
            with self.subTest(bad=bad), self.assertRaises(SemverRangeError):
                parse_range(bad)

    def test_wrong_type_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_range(None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            parse_range(["^1.0.0"])  # type: ignore[arg-type]

    def test_unknown_operator_rejected(self) -> None:
        for bad in ("=1.0.0", ">1.0.0", "<=1.0.0", "1.0.0", "*"):
            with self.subTest(bad=bad), self.assertRaises(SemverRangeError):
                parse_range(bad)

    def test_operator_without_version_rejected(self) -> None:
        for bad in ("^", ">=", "~ 1.0.0", ">= 1.0.0"):
            with self.subTest(bad=bad), self.assertRaises(SemverRangeError):
                parse_range(bad)

    def test_bounds_require_full_version(self) -> None:
        for bad in (">=1", "<2.0", ">=1.0.0-"):
            with self.subTest(bad=bad), self.assertRaises(SemverRangeError):
                parse_range(bad)

    def test_malformed_operand_rejected(self) -> None:
        for bad in ("^a.b.c", "^1.2.3.4", "~v1.2.3", "^01.2.3", "~1.2-rc", "~1.2+build", "^1.2+b"):
            with self.subTest(bad=bad), self.assertRaises(SemverRangeError):
                parse_range(bad)

    def test_empty_comparator_between_commas_rejected(self) -> None:
        with self.assertRaises(SemverRangeError):
            parse_range(">=1.0.0,,<2.0.0")

    def test_direct_construction_validation(self) -> None:
        with self.assertRaises(SemverRangeError):
            SemverRange(())
        with self.assertRaises(SemverRangeError):
            Comparator("=", SemVer(1, 0, 0))  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            Comparator(">=", "1.0.0")  # type: ignore[arg-type]


class TestContains(unittest.TestCase):
    def test_caret_boundaries(self) -> None:
        r = parse_range("^1.2.3")
        self.assertFalse(r.contains(parse_version("1.2.2")))
        self.assertTrue(r.contains(parse_version("1.2.3")))
        self.assertTrue(r.contains(parse_version("1.9.9")))
        self.assertFalse(r.contains(parse_version("2.0.0")))

    def test_caret_zero_is_minor_locked(self) -> None:
        r = parse_range("^0.2.3")
        self.assertTrue(r.contains(parse_version("0.2.9")))
        self.assertFalse(r.contains(parse_version("0.3.0")))

    def test_tilde_boundaries(self) -> None:
        r = parse_range("~1.2.3")
        self.assertTrue(r.contains(parse_version("1.2.99")))
        self.assertFalse(r.contains(parse_version("1.3.0")))

    def test_prerelease_below_upper_bound_is_contained(self) -> None:
        # 2.0.0-rc.1 < 2.0.0, so it satisfies <2.0.0; resolve_range drops it as a prerelease.
        self.assertTrue(parse_range("^1.2.3").contains(parse_version("2.0.0-rc.1")))
        self.assertFalse(parse_range("^1.2.3").contains(parse_version("2.0.0")))

    def test_prerelease_operand_accepted_in_caret(self) -> None:
        r = parse_range("^1.2.3-rc.1")
        self.assertEqual(strs(c.version for c in r.comparators), ["1.2.3-rc.1", "2.0.0"])

    def test_prerelease_of_lower_bound_included(self) -> None:
        self.assertTrue(parse_range("^1.2.3-rc.1").contains(parse_version("1.2.3-rc.2")))
        self.assertFalse(parse_range("^1.2.3-rc.1").contains(parse_version("1.2.3-rc.0")))

    def test_contains_rejects_non_semver(self) -> None:
        with self.assertRaises(TypeError):
            parse_range("^1.0.0").contains("1.0.0")  # type: ignore[arg-type]


class TestResolve(unittest.TestCase):
    def test_caret_resolves_highest_release(self) -> None:
        self.assertEqual(str(resolve_range("^1.2.3", CANDIDATES)), "1.9.9")

    def test_caret_zero_resolves_within_minor(self) -> None:
        self.assertEqual(str(resolve_range("^0.2.3", CANDIDATES)), "0.2.9")

    def test_tilde_resolves_within_minor(self) -> None:
        self.assertEqual(str(resolve_range("~1.2.2", CANDIDATES)), "1.2.10")

    def test_bounds_range(self) -> None:
        self.assertEqual(str(resolve_range(">=1.0.0 <1.3.0", CANDIDATES)), "1.2.10")

    def test_prerelease_candidates_ignored(self) -> None:
        self.assertEqual(str(resolve_range(">=2.0.0-rc.0", CANDIDATES)), "2.0.0")
        self.assertIsNone(resolve_range(">=2.0.0-rc.0 <2.0.0", ["2.0.0-rc.1"]))

    def test_no_match_returns_none(self) -> None:
        self.assertIsNone(resolve_range("^3.0.0", CANDIDATES))

    def test_empty_candidates_returns_none(self) -> None:
        self.assertIsNone(resolve_range("^1.0.0", []))

    def test_order_independent(self) -> None:
        forward = matching_versions("^1.0.0", CANDIDATES)
        backward = matching_versions("^1.0.0", list(reversed(CANDIDATES)))
        self.assertEqual(forward, backward)

    def test_matching_versions_sorted_and_distinct(self) -> None:
        got = strs(matching_versions("^1.0.0", ["1.2.0", "1.0.0", "1.2.0", "1.0.0+build", "1.10.0"]))
        self.assertEqual(got, ["1.0.0", "1.2.0", "1.10.0"])

    def test_numeric_not_lexical_resolution(self) -> None:
        self.assertEqual(str(resolve_range("~1.2.0", ["1.2.9", "1.2.10"])), "1.2.10")

    def test_accepts_semver_objects(self) -> None:
        self.assertEqual(str(resolve_range("^1.0.0", [SemVer(1, 4, 0)])), "1.4.0")

    def test_accepts_prebuilt_range(self) -> None:
        r = parse_range("^1.0.0")
        self.assertEqual(str(resolve_range(r, CANDIDATES)), "1.9.9")

    def test_invalid_candidate_rejected(self) -> None:
        with self.assertRaises(SemverRangeError):
            resolve_range("^1.0.0", ["1.0"])
        with self.assertRaises(TypeError):
            resolve_range("^1.0.0", [1, 2])  # type: ignore[list-item]

    def test_single_string_candidates_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_range("^1.0.0", "1.0.0")  # type: ignore[arg-type]

    def test_invalid_range_type_rejected(self) -> None:
        with self.assertRaises(TypeError):
            matching_versions(None, CANDIDATES)  # type: ignore[arg-type]

    def test_empty_range_rejected_by_resolve(self) -> None:
        with self.assertRaises(SemverRangeError):
            resolve_range("", CANDIDATES)


if __name__ == "__main__":
    unittest.main()
