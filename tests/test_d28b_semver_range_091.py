import dataclasses
import unittest

from repo_ready.d28b_semver_range_091 import (
    Comparator,
    Version,
    VersionRange,
    max_satisfying,
    parse_range,
    parse_version,
    resolve,
    satisfies,
)


class TestParseVersion(unittest.TestCase):
    def test_plain_version(self) -> None:
        self.assertEqual(parse_version("1.2.3"), Version(1, 2, 3))

    def test_prerelease_and_build(self) -> None:
        parsed = parse_version("1.2.3-rc.1+build.5")
        self.assertEqual(parsed.prerelease, ("rc", "1"))
        self.assertEqual(parsed.build, ("build", "5"))

    def test_zero_components_are_allowed(self) -> None:
        self.assertEqual(parse_version("0.0.0").core, (0, 0, 0))

    def test_round_trips_through_str(self) -> None:
        text = "10.0.1-alpha.2+sha.9"
        self.assertEqual(str(parse_version(text)), text)

    def test_large_components_are_exact(self) -> None:
        big = str(10**30)
        self.assertEqual(parse_version(f"{big}.0.0").major, 10**30)

    def test_rejects_leading_zero(self) -> None:
        with self.assertRaises(ValueError):
            parse_version("01.2.3")

    def test_rejects_leading_zero_numeric_prerelease(self) -> None:
        with self.assertRaises(ValueError):
            parse_version("1.2.3-01")

    def test_rejects_missing_component(self) -> None:
        with self.assertRaises(ValueError):
            parse_version("1.2")

    def test_rejects_v_prefix(self) -> None:
        with self.assertRaises(ValueError):
            parse_version("v1.2.3")

    def test_rejects_surrounding_whitespace(self) -> None:
        with self.assertRaises(ValueError):
            parse_version(" 1.2.3")
        with self.assertRaises(ValueError):
            parse_version("1.2.3\n")

    def test_rejects_empty_identifier(self) -> None:
        with self.assertRaises(ValueError):
            parse_version("1.2.3-rc..1")

    def test_rejects_empty_string(self) -> None:
        with self.assertRaises(ValueError):
            parse_version("")

    def test_rejects_overlong_text(self) -> None:
        with self.assertRaises(ValueError):
            parse_version("1.2.3-" + "a" * 300)

    def test_rejects_non_str(self) -> None:
        for bad in (None, 123, b"1.2.3", ["1.2.3"], ("1", "2", "3")):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                parse_version(bad)  # type: ignore[arg-type]


class TestVersionValidation(unittest.TestCase):
    def test_rejects_bool_component(self) -> None:
        with self.assertRaises(TypeError):
            Version(True, 0, 0)  # type: ignore[arg-type]

    def test_rejects_float_component(self) -> None:
        with self.assertRaises(TypeError):
            Version(1.0, 0, 0)  # type: ignore[arg-type]

    def test_rejects_negative_component(self) -> None:
        with self.assertRaises(ValueError):
            Version(-1, 0, 0)

    def test_rejects_list_identifiers(self) -> None:
        with self.assertRaises(TypeError):
            Version(1, 0, 0, prerelease=["rc"])  # type: ignore[arg-type]

    def test_rejects_nested_identifier(self) -> None:
        with self.assertRaises(TypeError):
            Version(1, 0, 0, build=(["x"],))  # type: ignore[arg-type]

    def test_rejects_bad_identifier_characters(self) -> None:
        with self.assertRaises(ValueError):
            Version(1, 0, 0, prerelease=("a b",))

    def test_is_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            Version(1, 0, 0).major = 2  # type: ignore[misc]


class TestComparatorAndRangeValidation(unittest.TestCase):
    def test_comparator_rejects_unknown_operator(self) -> None:
        with self.assertRaises(ValueError):
            Comparator("==", Version(1, 0, 0))

    def test_comparator_rejects_non_version(self) -> None:
        with self.assertRaises(TypeError):
            Comparator(">=", "1.0.0")  # type: ignore[arg-type]

    def test_range_rejects_empty_comparators(self) -> None:
        with self.assertRaises(ValueError):
            VersionRange(text="x", comparators=())

    def test_range_rejects_non_tuple_comparators(self) -> None:
        with self.assertRaises(TypeError):
            VersionRange(text="x", comparators=[Comparator(">=", Version(1, 0, 0))])  # type: ignore[arg-type]

    def test_range_rejects_non_str_text(self) -> None:
        with self.assertRaises(TypeError):
            VersionRange(text=None, comparators=(Comparator(">=", Version(1, 0, 0)),))  # type: ignore[arg-type]


class TestParseRange(unittest.TestCase):
    def test_caret_major(self) -> None:
        r = parse_range("^1.2.3")
        self.assertEqual(
            r.comparators,
            (Comparator(">=", Version(1, 2, 3)), Comparator("<", Version(2, 0, 0))),
        )

    def test_caret_zero_minor(self) -> None:
        r = parse_range("^0.2.3")
        self.assertEqual(r.comparators[1], Comparator("<", Version(0, 3, 0)))

    def test_caret_zero_zero(self) -> None:
        r = parse_range("^0.0.3")
        self.assertEqual(r.comparators[1], Comparator("<", Version(0, 0, 4)))

    def test_tilde(self) -> None:
        r = parse_range("~1.2.3")
        self.assertEqual(
            r.comparators,
            (Comparator(">=", Version(1, 2, 3)), Comparator("<", Version(1, 3, 0))),
        )

    def test_plain_bounds(self) -> None:
        r = parse_range(">=1.0.0")
        self.assertEqual(r.comparators, (Comparator(">=", Version(1, 0, 0)),))
        r = parse_range("<2.0.0")
        self.assertEqual(r.comparators, (Comparator("<", Version(2, 0, 0)),))

    def test_compound_space_and_comma_separated(self) -> None:
        spaced = parse_range("^1.2.3 <1.9.0")
        comma = parse_range(">=1.2.3, <2.0.0, <1.9.0")
        self.assertEqual(spaced.comparators, comma.comparators)
        self.assertEqual(len(spaced.comparators), 3)

    def test_keeps_original_text(self) -> None:
        self.assertEqual(parse_range("  ^1.0.0 ").text, "  ^1.0.0 ")

    def test_rejects_empty_text(self) -> None:
        with self.assertRaises(ValueError):
            parse_range("")

    def test_rejects_whitespace_only(self) -> None:
        with self.assertRaises(ValueError):
            parse_range("   ")

    def test_rejects_only_separators(self) -> None:
        with self.assertRaises(ValueError):
            parse_range(",,")

    def test_rejects_bare_version_without_operator(self) -> None:
        with self.assertRaises(ValueError):
            parse_range("1.2.3")

    def test_rejects_unsupported_operator(self) -> None:
        for bad in ("=1.2.3", ">1.2.3", "<=1.2.3", "!=1.2.3", "*"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_range(bad)

    def test_rejects_operator_with_space_before_version(self) -> None:
        with self.assertRaises(ValueError):
            parse_range(">= 1.0.0")

    def test_rejects_partial_version_in_range(self) -> None:
        with self.assertRaises(ValueError):
            parse_range("^1.2")

    def test_rejects_non_str(self) -> None:
        for bad in (None, 1, ["^1.0.0"], b"^1.0.0"):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                parse_range(bad)  # type: ignore[arg-type]

    def test_rejects_overlong_range(self) -> None:
        with self.assertRaises(ValueError):
            parse_range(">=1.0.0-" + "a" * 300)


class TestSatisfies(unittest.TestCase):
    def test_caret_includes_lower_bound_and_minor_upgrades(self) -> None:
        self.assertTrue(satisfies("1.2.3", "^1.2.3"))
        self.assertTrue(satisfies("1.9.0", "^1.2.3"))

    def test_caret_excludes_next_major(self) -> None:
        self.assertFalse(satisfies("2.0.0", "^1.2.3"))

    def test_caret_excludes_below_lower_bound(self) -> None:
        self.assertFalse(satisfies("1.2.2", "^1.2.3"))

    def test_caret_zero_major_pins_minor(self) -> None:
        self.assertTrue(satisfies("0.2.9", "^0.2.3"))
        self.assertFalse(satisfies("0.3.0", "^0.2.3"))

    def test_caret_zero_zero_pins_patch(self) -> None:
        self.assertTrue(satisfies("0.0.3", "^0.0.3"))
        self.assertFalse(satisfies("0.0.4", "^0.0.3"))

    def test_tilde_allows_patch_only(self) -> None:
        self.assertTrue(satisfies("1.2.9", "~1.2.3"))
        self.assertFalse(satisfies("1.3.0", "~1.2.3"))
        self.assertFalse(satisfies("1.2.2", "~1.2.3"))

    def test_lower_bound_is_inclusive(self) -> None:
        self.assertTrue(satisfies("1.0.0", ">=1.0.0"))
        self.assertFalse(satisfies("0.9.9", ">=1.0.0"))

    def test_upper_bound_is_exclusive(self) -> None:
        self.assertFalse(satisfies("2.0.0", "<2.0.0"))
        self.assertTrue(satisfies("1.99.99", "<2.0.0"))

    def test_compound_range_is_conjunction(self) -> None:
        self.assertTrue(satisfies("1.5.0", "^1.2.3 <1.9.0"))
        self.assertFalse(satisfies("1.9.0", "^1.2.3 <1.9.0"))

    def test_numeric_not_lexical_comparison(self) -> None:
        self.assertTrue(satisfies("1.10.0", ">=1.9.0"))
        self.assertFalse(satisfies("1.10.0", "<1.9.0"))

    def test_build_metadata_ignored_for_precedence(self) -> None:
        self.assertTrue(satisfies("1.2.3+anything", "^1.2.3"))
        self.assertTrue(satisfies("1.2.3+b", ">=1.2.3+a <1.3.0"))

    def test_prerelease_ordering(self) -> None:
        self.assertTrue(satisfies("1.0.0", ">=1.0.0-rc.1"))
        self.assertFalse(satisfies("1.0.0-rc.1", ">=1.0.0"))

    def test_prerelease_identifier_precedence(self) -> None:
        ordered = ["1.0.0-alpha", "1.0.0-alpha.1", "1.0.0-alpha.beta", "1.0.0-beta", "1.0.0-beta.2", "1.0.0-beta.11", "1.0.0-rc.1", "1.0.0"]
        for lower, higher in zip(ordered, ordered[1:]):
            with self.subTest(lower=lower, higher=higher):
                self.assertTrue(satisfies(higher, f">={lower}"))
                self.assertFalse(satisfies(lower, f">={higher}"))

    def test_numeric_prerelease_below_alphanumeric(self) -> None:
        self.assertTrue(satisfies("1.0.0-alpha", ">=1.0.0-2"))

    def test_prerelease_excluded_without_prerelease_comparator(self) -> None:
        self.assertFalse(satisfies("1.3.0-beta.1", "^1.2.3"))
        self.assertFalse(satisfies("1.2.4-rc.1", ">=1.2.3 <2.0.0"))

    def test_prerelease_allowed_when_comparator_on_same_core(self) -> None:
        self.assertTrue(satisfies("1.2.3-rc.2", "^1.2.3-rc.1"))
        self.assertFalse(satisfies("1.3.0-rc.1", "^1.2.3-rc.1"))

    def test_accepts_version_objects(self) -> None:
        self.assertTrue(satisfies(Version(1, 2, 3), "^1.0.0"))

    def test_accepts_parsed_range(self) -> None:
        self.assertTrue(satisfies("1.2.3", parse_range("^1.0.0")))

    def test_rejects_bad_version_argument(self) -> None:
        with self.assertRaises(TypeError):
            satisfies(None, "^1.0.0")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            satisfies(["1.0.0"], "^1.0.0")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            satisfies("1.0", "^1.0.0")

    def test_rejects_bad_range_argument(self) -> None:
        with self.assertRaises(TypeError):
            satisfies("1.0.0", None)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            satisfies("1.0.0", "")


class TestResolve(unittest.TestCase):
    CANDIDATES = ["1.0.0", "1.2.0", "1.10.0", "1.2.3", "2.0.0", "0.9.0", "1.2.3-rc.1"]

    def test_filters_and_sorts_ascending(self) -> None:
        result = resolve("^1.2.3", self.CANDIDATES)
        self.assertEqual([str(x) for x in result], ["1.2.3", "1.10.0"])

    def test_output_is_independent_of_input_order(self) -> None:
        forward = resolve(">=0.0.0", self.CANDIDATES)
        backward = resolve(">=0.0.0", list(reversed(self.CANDIDATES)))
        self.assertEqual(forward, backward)
        self.assertEqual(str(forward[0]), "0.9.0")
        self.assertEqual(str(forward[-1]), "2.0.0")

    def test_duplicates_removed(self) -> None:
        result = resolve("^1.0.0", ["1.0.0", "1.0.0", "1.0.0"])
        self.assertEqual(len(result), 1)

    def test_build_variants_kept_and_ordered_by_build(self) -> None:
        result = resolve("^1.0.0", ["1.0.0+b", "1.0.0+a", "1.0.0"])
        self.assertEqual([str(x) for x in result], ["1.0.0", "1.0.0+a", "1.0.0+b"])

    def test_empty_candidates_give_empty_tuple(self) -> None:
        self.assertEqual(resolve("^1.0.0", []), ())

    def test_no_match_gives_empty_tuple(self) -> None:
        self.assertEqual(resolve("^3.0.0", self.CANDIDATES), ())

    def test_accepts_generator_and_version_objects(self) -> None:
        result = resolve("^1.0.0", (Version(1, 5, 0) for _ in range(1)))
        self.assertEqual(str(result[0]), "1.5.0")

    def test_rejects_invalid_candidate_string(self) -> None:
        with self.assertRaises(ValueError):
            resolve("^1.0.0", ["1.0.0", "bogus"])

    def test_rejects_invalid_candidate_type(self) -> None:
        with self.assertRaises(TypeError):
            resolve("^1.0.0", ["1.0.0", None])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            resolve("^1.0.0", ["1.0.0", ["1.0.0"]])  # type: ignore[list-item]

    def test_rejects_candidates_as_single_string(self) -> None:
        with self.assertRaises(TypeError):
            resolve("^1.0.0", "1.0.0")  # type: ignore[arg-type]

    def test_rejects_non_iterable_candidates(self) -> None:
        with self.assertRaises(TypeError):
            resolve("^1.0.0", 5)  # type: ignore[arg-type]

    def test_rejects_bad_range(self) -> None:
        with self.assertRaises(ValueError):
            resolve("", ["1.0.0"])
        with self.assertRaises(TypeError):
            resolve(None, ["1.0.0"])  # type: ignore[arg-type]


class TestMaxSatisfying(unittest.TestCase):
    def test_returns_highest_match(self) -> None:
        result = max_satisfying("^1.2.3", ["1.2.3", "1.9.1", "2.0.0"])
        self.assertEqual(result, Version(1, 9, 1))

    def test_returns_none_when_nothing_matches(self) -> None:
        self.assertIsNone(max_satisfying("^3.0.0", ["1.0.0"]))

    def test_returns_none_for_empty_candidates(self) -> None:
        self.assertIsNone(max_satisfying("^1.0.0", []))

    def test_prerelease_not_chosen_over_release(self) -> None:
        result = max_satisfying("^1.0.0", ["1.1.0-beta", "1.0.0"])
        self.assertEqual(str(result), "1.0.0")

    def test_rejects_bad_candidate(self) -> None:
        with self.assertRaises(ValueError):
            max_satisfying("^1.0.0", ["nope"])


if __name__ == "__main__":
    unittest.main()
