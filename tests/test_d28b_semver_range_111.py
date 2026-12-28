import unittest

from repo_ready.d28b_semver_range_111 import (
    Comparator,
    SemVer,
    VersionRange,
    max_satisfying,
    parse_range,
    parse_version,
    resolve_versions,
)


class TestParseVersion(unittest.TestCase):
    def test_parses_plain_version(self) -> None:
        self.assertEqual(parse_version("1.2.3"), SemVer(1, 2, 3))

    def test_zero_components_are_allowed(self) -> None:
        self.assertEqual(parse_version("0.0.0"), SemVer(0, 0, 0))

    def test_large_components(self) -> None:
        self.assertEqual(parse_version("10.200.3000"), SemVer(10, 200, 3000))

    def test_str_round_trip(self) -> None:
        self.assertEqual(str(parse_version("4.5.6")), "4.5.6")

    def test_rejects_leading_zero(self) -> None:
        for text in ("01.0.0", "1.02.0", "1.0.03"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_version(text)

    def test_rejects_wrong_component_count(self) -> None:
        for text in ("1", "1.2", "1.2.3.4", ""):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_version(text)

    def test_rejects_prerelease_and_build_suffixes(self) -> None:
        for text in ("1.2.3-beta", "1.2.3+build", "v1.2.3"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_version(text)

    def test_rejects_signs_and_whitespace(self) -> None:
        for text in ("-1.0.0", "+1.0.0", " 1.0.0", "1.0.0\n", "1.0.0 "):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_version(text)

    def test_rejects_non_string_types(self) -> None:
        for value in (None, 1, 1.0, b"1.0.0", ["1", "0", "0"], (1, 0, 0)):
            with self.subTest(value=value), self.assertRaises(TypeError):
                parse_version(value)  # type: ignore[arg-type]


class TestSemVerDataclass(unittest.TestCase):
    def test_rejects_bool_components(self) -> None:
        with self.assertRaises(TypeError):
            SemVer(True, 0, 0)  # type: ignore[arg-type]

    def test_rejects_float_components(self) -> None:
        with self.assertRaises(TypeError):
            SemVer(1.0, 0, 0)  # type: ignore[arg-type]

    def test_rejects_negative_components(self) -> None:
        with self.assertRaises(ValueError):
            SemVer(0, -1, 0)

    def test_ordering_is_numeric_not_lexical(self) -> None:
        self.assertLess(SemVer(1, 9, 0), SemVer(1, 10, 0))
        self.assertLess(SemVer(1, 0, 9), SemVer(1, 0, 10))


class TestParseRange(unittest.TestCase):
    def test_caret(self) -> None:
        self.assertEqual(parse_range("^1.2.3"), VersionRange((Comparator("^", SemVer(1, 2, 3)),)))

    def test_tilde(self) -> None:
        self.assertEqual(parse_range("~1.2.3").comparators[0].operator, "~")

    def test_gte_and_lt(self) -> None:
        r = parse_range(">=1.0.0")
        self.assertEqual(r.comparators[0].operator, ">=")
        r = parse_range("<2.0.0")
        self.assertEqual(r.comparators[0].operator, "<")

    def test_conjunction_of_comparators(self) -> None:
        r = parse_range(">=1.0.0 <2.0.0")
        self.assertEqual(len(r.comparators), 2)

    def test_whitespace_between_operator_and_version(self) -> None:
        self.assertEqual(parse_range(">= 1.0.0"), parse_range(">=1.0.0"))

    def test_surrounding_whitespace_is_ignored(self) -> None:
        self.assertEqual(parse_range("  ^1.0.0  "), parse_range("^1.0.0"))

    def test_empty_and_blank_ranges_rejected(self) -> None:
        for text in ("", "   ", "\t"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_range(text)

    def test_unsupported_operators_rejected(self) -> None:
        for text in ("1.2.3", "=1.2.3", ">1.2.3", "<=1.2.3", "*", "^1.2"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_range(text)

    def test_garbage_between_comparators_rejected(self) -> None:
        for text in (">=1.0.0 foo", ">=1.0.0 || <2.0.0", "^1.0.0,<2.0.0", "^^1.0.0"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_range(text)

    def test_bad_bound_version_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_range("^01.0.0")

    def test_non_string_range_rejected(self) -> None:
        for value in (None, 1, ["^1.0.0"]):
            with self.subTest(value=value), self.assertRaises(TypeError):
                parse_range(value)  # type: ignore[arg-type]


class TestVersionRangeDataclass(unittest.TestCase):
    def test_empty_comparators_rejected(self) -> None:
        with self.assertRaises(ValueError):
            VersionRange(())

    def test_list_comparators_rejected(self) -> None:
        with self.assertRaises(TypeError):
            VersionRange([Comparator(">=", SemVer(1, 0, 0))])  # type: ignore[arg-type]

    def test_non_comparator_items_rejected(self) -> None:
        with self.assertRaises(TypeError):
            VersionRange(("^1.0.0",))  # type: ignore[arg-type]

    def test_comparator_validates_operator(self) -> None:
        with self.assertRaises(ValueError):
            Comparator("==", SemVer(1, 0, 0))
        with self.assertRaises(TypeError):
            Comparator(None, SemVer(1, 0, 0))  # type: ignore[arg-type]

    def test_comparator_validates_version(self) -> None:
        with self.assertRaises(TypeError):
            Comparator("^", "1.0.0")  # type: ignore[arg-type]

    def test_contains_rejects_non_semver(self) -> None:
        with self.assertRaises(TypeError):
            parse_range("^1.0.0").contains("1.0.0")  # type: ignore[arg-type]


class TestCaretMatching(unittest.TestCase):
    def test_major_nonzero(self) -> None:
        r = parse_range("^1.2.3")
        self.assertTrue(r.contains(SemVer(1, 2, 3)))
        self.assertTrue(r.contains(SemVer(1, 9, 9)))
        self.assertFalse(r.contains(SemVer(1, 2, 2)))
        self.assertFalse(r.contains(SemVer(2, 0, 0)))

    def test_minor_when_major_zero(self) -> None:
        r = parse_range("^0.2.3")
        self.assertTrue(r.contains(SemVer(0, 2, 9)))
        self.assertFalse(r.contains(SemVer(0, 3, 0)))
        self.assertFalse(r.contains(SemVer(0, 2, 2)))

    def test_patch_when_major_and_minor_zero(self) -> None:
        r = parse_range("^0.0.3")
        self.assertTrue(r.contains(SemVer(0, 0, 3)))
        self.assertFalse(r.contains(SemVer(0, 0, 4)))
        self.assertFalse(r.contains(SemVer(0, 1, 0)))

    def test_zero_zero_zero(self) -> None:
        r = parse_range("^0.0.0")
        self.assertTrue(r.contains(SemVer(0, 0, 0)))
        self.assertFalse(r.contains(SemVer(0, 0, 1)))

    def test_boundary_at_next_major(self) -> None:
        r = parse_range("^1.0.0")
        self.assertTrue(r.contains(SemVer(1, 999, 999)))
        self.assertFalse(r.contains(SemVer(2, 0, 0)))


class TestTildeMatching(unittest.TestCase):
    def test_patch_range(self) -> None:
        r = parse_range("~1.2.3")
        self.assertTrue(r.contains(SemVer(1, 2, 3)))
        self.assertTrue(r.contains(SemVer(1, 2, 99)))
        self.assertFalse(r.contains(SemVer(1, 2, 2)))
        self.assertFalse(r.contains(SemVer(1, 3, 0)))

    def test_zero_major(self) -> None:
        r = parse_range("~0.0.0")
        self.assertTrue(r.contains(SemVer(0, 0, 5)))
        self.assertFalse(r.contains(SemVer(0, 1, 0)))


class TestComparisonMatching(unittest.TestCase):
    def test_gte_is_inclusive(self) -> None:
        r = parse_range(">=1.2.3")
        self.assertTrue(r.contains(SemVer(1, 2, 3)))
        self.assertTrue(r.contains(SemVer(9, 0, 0)))
        self.assertFalse(r.contains(SemVer(1, 2, 2)))

    def test_lt_is_exclusive(self) -> None:
        r = parse_range("<1.2.3")
        self.assertFalse(r.contains(SemVer(1, 2, 3)))
        self.assertTrue(r.contains(SemVer(1, 2, 2)))
        self.assertTrue(r.contains(SemVer(0, 99, 99)))

    def test_conjunction_window(self) -> None:
        r = parse_range(">=1.0.0 <2.0.0")
        self.assertFalse(r.contains(SemVer(0, 9, 9)))
        self.assertTrue(r.contains(SemVer(1, 0, 0)))
        self.assertTrue(r.contains(SemVer(1, 5, 0)))
        self.assertFalse(r.contains(SemVer(2, 0, 0)))

    def test_zero_lower_bound(self) -> None:
        self.assertTrue(parse_range(">=0.0.0").contains(SemVer(0, 0, 0)))


class TestResolveVersions(unittest.TestCase):
    CANDIDATES = ["1.0.0", "1.2.0", "1.2.3", "1.9.9", "2.0.0", "0.9.0", "1.10.0"]

    def test_returns_matches_sorted_ascending(self) -> None:
        self.assertEqual(
            [str(v) for v in resolve_versions("^1.0.0", self.CANDIDATES)],
            ["1.0.0", "1.2.0", "1.2.3", "1.9.9", "1.10.0"],
        )

    def test_order_independent(self) -> None:
        forward = resolve_versions("^1.0.0", self.CANDIDATES)
        backward = resolve_versions("^1.0.0", list(reversed(self.CANDIDATES)))
        self.assertEqual(forward, backward)

    def test_duplicates_removed(self) -> None:
        result = resolve_versions(">=1.0.0", ["1.0.0", "1.0.0", "2.0.0", "2.0.0"])
        self.assertEqual(result, [SemVer(1, 0, 0), SemVer(2, 0, 0)])

    def test_accepts_semver_objects(self) -> None:
        result = resolve_versions("~1.2.0", [SemVer(1, 2, 5), "1.3.0"])
        self.assertEqual(result, [SemVer(1, 2, 5)])

    def test_accepts_prebuilt_range(self) -> None:
        r = parse_range("<1.0.0")
        self.assertEqual(resolve_versions(r, ["0.1.0", "1.0.0"]), [SemVer(0, 1, 0)])

    def test_empty_candidates_yield_empty_list(self) -> None:
        self.assertEqual(resolve_versions("^1.0.0", []), [])

    def test_no_match_yields_empty_list(self) -> None:
        self.assertEqual(resolve_versions("^3.0.0", self.CANDIDATES), [])

    def test_accepts_generator(self) -> None:
        result = resolve_versions("^1.0.0", (c for c in ["1.1.0"]))
        self.assertEqual(result, [SemVer(1, 1, 0)])

    def test_malformed_candidate_rejected_even_if_unmatched(self) -> None:
        with self.assertRaises(ValueError):
            resolve_versions("^1.0.0", ["1.0.0", "bogus"])

    def test_non_string_candidate_rejected(self) -> None:
        for bad in (None, 1, ["1", "0", "0"], (1, 0, 0), 1.0):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                resolve_versions("^1.0.0", [bad])  # type: ignore[list-item]

    def test_candidates_must_be_iterable_not_text(self) -> None:
        with self.assertRaises(TypeError):
            resolve_versions("^1.0.0", "1.0.0")
        with self.assertRaises(TypeError):
            resolve_versions("^1.0.0", None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            resolve_versions("^1.0.0", 5)  # type: ignore[arg-type]

    def test_invalid_spec_rejected(self) -> None:
        with self.assertRaises(ValueError):
            resolve_versions("", ["1.0.0"])
        with self.assertRaises(TypeError):
            resolve_versions(None, ["1.0.0"])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            resolve_versions(["^1.0.0"], ["1.0.0"])  # type: ignore[arg-type]


class TestMaxSatisfying(unittest.TestCase):
    def test_returns_highest_match(self) -> None:
        self.assertEqual(max_satisfying("^1.0.0", ["1.0.0", "1.10.0", "1.9.0"]), SemVer(1, 10, 0))

    def test_none_when_no_match(self) -> None:
        self.assertIsNone(max_satisfying("^2.0.0", ["1.0.0"]))

    def test_none_for_empty_candidates(self) -> None:
        self.assertIsNone(max_satisfying(">=0.0.0", []))

    def test_validates_inputs(self) -> None:
        with self.assertRaises(ValueError):
            max_satisfying("^1.0.0", ["nope"])
        with self.assertRaises(TypeError):
            max_satisfying("^1.0.0", None)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
