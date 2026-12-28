import dataclasses
import unittest

from repo_ready.d28b_semver_range_121 import (
    MAX_COMPONENT,
    MAX_SPEC_LENGTH,
    MAX_VERSION_LENGTH,
    Comparator,
    SemVer,
    SemverRangeError,
    VersionRange,
    max_satisfying,
    parse_range,
    parse_version,
    resolve_versions,
    satisfies,
)

RELEASES = [
    "0.0.1",
    "0.0.4",
    "0.1.0",
    "0.1.9",
    "0.2.0",
    "1.0.0",
    "1.2.0",
    "1.2.3",
    "1.9.9",
    "2.0.0",
    "2.1.0",
]


def texts(versions):
    return [str(v) for v in versions]


class TestParseVersion(unittest.TestCase):
    def test_core_version(self) -> None:
        v = parse_version("1.2.3")
        self.assertEqual((v.major, v.minor, v.patch), (1, 2, 3))
        self.assertEqual(v.prerelease, ())
        self.assertEqual(v.build, ())
        self.assertFalse(v.is_prerelease)

    def test_prerelease_and_build_parsed(self) -> None:
        v = parse_version("1.0.0-alpha.1+exp.sha.5114f85")
        self.assertEqual(v.prerelease, ("alpha", "1"))
        self.assertEqual(v.build, ("exp", "sha", "5114f85"))
        self.assertTrue(v.is_prerelease)
        self.assertEqual(str(v), "1.0.0-alpha.1+exp.sha.5114f85")

    def test_zero_components_allowed(self) -> None:
        self.assertEqual(parse_version("0.0.0").core(), (0, 0, 0))

    def test_max_component_boundary(self) -> None:
        text = f"{MAX_COMPONENT}.0.0"
        self.assertEqual(parse_version(text).major, MAX_COMPONENT)

    def test_component_above_max_rejected(self) -> None:
        with self.assertRaises(SemverRangeError):
            parse_version(f"{MAX_COMPONENT + 1}.0.0")

    def test_empty_string_rejected(self) -> None:
        with self.assertRaises(SemverRangeError):
            parse_version("")

    def test_overlong_string_rejected(self) -> None:
        with self.assertRaises(SemverRangeError):
            parse_version("1.0.0+" + "a" * MAX_VERSION_LENGTH)

    def test_leading_v_rejected(self) -> None:
        with self.assertRaises(SemverRangeError):
            parse_version("v1.2.3")

    def test_leading_zero_rejected(self) -> None:
        for text in ("01.2.3", "1.02.3", "1.2.03", "1.2.3-01"):
            with self.subTest(text=text):
                with self.assertRaises(SemverRangeError):
                    parse_version(text)

    def test_partial_version_rejected(self) -> None:
        for text in ("1", "1.2", "1.2.3.4"):
            with self.subTest(text=text):
                with self.assertRaises(SemverRangeError):
                    parse_version(text)

    def test_trailing_newline_rejected(self) -> None:
        with self.assertRaises(SemverRangeError):
            parse_version("1.2.3\n")

    def test_whitespace_rejected(self) -> None:
        with self.assertRaises(SemverRangeError):
            parse_version(" 1.2.3")

    def test_empty_prerelease_identifier_rejected(self) -> None:
        for text in ("1.2.3-", "1.2.3-alpha..1", "1.2.3-alpha."):
            with self.subTest(text=text):
                with self.assertRaises(SemverRangeError):
                    parse_version(text)

    def test_non_str_rejected_with_type_error(self) -> None:
        for value in (None, 123, 1.0, b"1.2.3", ["1.2.3"], True):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    parse_version(value)


class TestSemVerDataclass(unittest.TestCase):
    def test_is_frozen(self) -> None:
        v = SemVer(1, 2, 3)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            v.major = 2  # type: ignore[misc]

    def test_rejects_bool_component(self) -> None:
        with self.assertRaises(TypeError):
            SemVer(True, 0, 0)

    def test_rejects_float_component(self) -> None:
        with self.assertRaises(TypeError):
            SemVer(1.0, 0, 0)  # type: ignore[arg-type]

    def test_rejects_negative_component(self) -> None:
        with self.assertRaises(SemverRangeError):
            SemVer(-1, 0, 0)

    def test_rejects_oversized_component_without_overflow(self) -> None:
        with self.assertRaises(SemverRangeError):
            SemVer(10**400, 0, 0)

    def test_rejects_list_prerelease(self) -> None:
        with self.assertRaises(TypeError):
            SemVer(1, 0, 0, prerelease=["alpha"])  # type: ignore[arg-type]

    def test_rejects_non_str_identifier_without_hashing(self) -> None:
        with self.assertRaises(TypeError):
            SemVer(1, 0, 0, prerelease=(["alpha"],))  # type: ignore[arg-type]

    def test_rejects_invalid_identifier_characters(self) -> None:
        with self.assertRaises(SemverRangeError):
            SemVer(1, 0, 0, build=("bad+id",))

    def test_rejects_empty_identifier(self) -> None:
        with self.assertRaises(SemverRangeError):
            SemVer(1, 0, 0, prerelease=("",))


class TestPrecedence(unittest.TestCase):
    def ordered(self, *texts_: str) -> list[str]:
        versions = [parse_version(t) for t in texts_]
        return [str(v) for v in sorted(versions, key=lambda v: v.sort_key())]

    def test_semver_spec_example_order(self) -> None:
        order = [
            "1.0.0-alpha",
            "1.0.0-alpha.1",
            "1.0.0-alpha.beta",
            "1.0.0-beta",
            "1.0.0-beta.2",
            "1.0.0-beta.11",
            "1.0.0-rc.1",
            "1.0.0",
        ]
        self.assertEqual(self.ordered(*reversed(order)), order)

    def test_numeric_compared_numerically(self) -> None:
        self.assertEqual(
            self.ordered("1.10.0", "1.9.0", "1.2.0"), ["1.2.0", "1.9.0", "1.10.0"]
        )

    def test_numeric_identifier_below_alphanumeric(self) -> None:
        self.assertEqual(
            self.ordered("1.0.0-a", "1.0.0-1"), ["1.0.0-1", "1.0.0-a"]
        )

    def test_build_metadata_ignored_for_precedence(self) -> None:
        self.assertEqual(parse_version("1.0.0+a").sort_key()[0], parse_version("1.0.0+b").sort_key()[0])

    def test_build_metadata_breaks_ties_deterministically(self) -> None:
        self.assertEqual(
            self.ordered("1.0.0+b", "1.0.0+a", "1.0.0"), ["1.0.0", "1.0.0+a", "1.0.0+b"]
        )


class TestParseRange(unittest.TestCase):
    def test_caret_major(self) -> None:
        r = parse_range("^1.2.3")
        self.assertEqual(
            r.comparators,
            (Comparator(">=", SemVer(1, 2, 3)), Comparator("<", SemVer(2, 0, 0))),
        )

    def test_caret_zero_major_bounds_minor(self) -> None:
        r = parse_range("^0.2.3")
        self.assertEqual(r.comparators[1], Comparator("<", SemVer(0, 3, 0)))

    def test_caret_zero_zero_bounds_patch(self) -> None:
        r = parse_range("^0.0.3")
        self.assertEqual(r.comparators[1], Comparator("<", SemVer(0, 0, 4)))

    def test_tilde_bounds_minor(self) -> None:
        r = parse_range("~1.2.3")
        self.assertEqual(
            r.comparators,
            (Comparator(">=", SemVer(1, 2, 3)), Comparator("<", SemVer(1, 3, 0))),
        )

    def test_plain_bounds(self) -> None:
        self.assertEqual(parse_range(">=1.0.0").comparators, (Comparator(">=", SemVer(1, 0, 0)),))
        self.assertEqual(parse_range("<2.0.0").comparators, (Comparator("<", SemVer(2, 0, 0)),))

    def test_conjunction_with_whitespace_and_commas(self) -> None:
        r = parse_range(">=1.2.0, <2.0.0")
        self.assertEqual(len(r.comparators), 2)
        r2 = parse_range(">=1.2.0 <2.0.0")
        self.assertEqual(r.comparators, r2.comparators)

    def test_operator_separated_from_version_by_spaces(self) -> None:
        self.assertEqual(parse_range(">= 1.0.0").comparators, parse_range(">=1.0.0").comparators)
        self.assertEqual(parse_range("^ 1.0.0").comparators, parse_range("^1.0.0").comparators)

    def test_surrounding_whitespace_allowed(self) -> None:
        self.assertEqual(parse_range("  ^1.0.0  ").comparators, parse_range("^1.0.0").comparators)

    def test_source_preserved(self) -> None:
        self.assertEqual(parse_range(" ^1.0.0 ").source, " ^1.0.0 ")

    def test_empty_spec_rejected(self) -> None:
        for spec in ("", "   ", "\t\n"):
            with self.subTest(spec=spec):
                with self.assertRaises(SemverRangeError):
                    parse_range(spec)

    def test_bare_version_without_operator_rejected(self) -> None:
        with self.assertRaises(SemverRangeError):
            parse_range("1.2.3")

    def test_unknown_operator_rejected(self) -> None:
        for spec in ("<=1.0.0", ">1.0.0", "=1.0.0", "!=1.0.0", "*"):
            with self.subTest(spec=spec):
                with self.assertRaises(SemverRangeError):
                    parse_range(spec)

    def test_operator_without_version_rejected(self) -> None:
        for spec in ("^", ">=", "^1.0.0 ~", "^1.0.0,"):
            with self.subTest(spec=spec):
                with self.assertRaises(SemverRangeError):
                    parse_range(spec)

    def test_double_comma_rejected(self) -> None:
        with self.assertRaises(SemverRangeError):
            parse_range("^1.0.0,,^2.0.0")

    def test_trailing_garbage_rejected(self) -> None:
        with self.assertRaises(SemverRangeError):
            parse_range("^1.0.0x")

    def test_invalid_version_inside_range_rejected(self) -> None:
        with self.assertRaises(SemverRangeError):
            parse_range(">=v1.0.0")

    def test_spec_length_boundary(self) -> None:
        padding = " " * (MAX_SPEC_LENGTH - len("^1.0.0"))
        self.assertEqual(parse_range("^1.0.0" + padding).comparators, parse_range("^1.0.0").comparators)
        with self.assertRaises(SemverRangeError):
            parse_range("^1.0.0" + " " * (MAX_SPEC_LENGTH + 1))

    def test_non_str_spec_rejected(self) -> None:
        for value in (None, 1, ["^1.0.0"], b"^1.0.0"):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    parse_range(value)


class TestVersionRangeDataclass(unittest.TestCase):
    def test_requires_comparators(self) -> None:
        with self.assertRaises(SemverRangeError):
            VersionRange(source="", comparators=())

    def test_rejects_list_comparators(self) -> None:
        with self.assertRaises(TypeError):
            VersionRange(source="x", comparators=[Comparator(">=", SemVer(1, 0, 0))])  # type: ignore[arg-type]

    def test_rejects_non_comparator_item(self) -> None:
        with self.assertRaises(TypeError):
            VersionRange(source="x", comparators=("nope",))  # type: ignore[arg-type]

    def test_comparator_rejects_unknown_operator(self) -> None:
        with self.assertRaises(SemverRangeError):
            Comparator("^", SemVer(1, 0, 0))

    def test_comparator_rejects_non_semver_version(self) -> None:
        with self.assertRaises(TypeError):
            Comparator(">=", "1.0.0")  # type: ignore[arg-type]

    def test_comparator_rejects_non_str_operator(self) -> None:
        with self.assertRaises(TypeError):
            Comparator(None, SemVer(1, 0, 0))  # type: ignore[arg-type]


class TestSatisfies(unittest.TestCase):
    def check(self, spec: str, expected: list[str]) -> None:
        got = [v for v in RELEASES if satisfies(v, spec)]
        self.assertEqual(got, expected, spec)

    def test_caret_major(self) -> None:
        self.check("^1.2.0", ["1.2.0", "1.2.3", "1.9.9"])

    def test_caret_zero_minor(self) -> None:
        self.check("^0.1.0", ["0.1.0", "0.1.9"])

    def test_caret_zero_zero(self) -> None:
        self.check("^0.0.1", ["0.0.1"])
        self.check("^0.0.4", ["0.0.4"])

    def test_tilde(self) -> None:
        self.check("~1.2.0", ["1.2.0", "1.2.3"])
        self.check("~1.0.0", ["1.0.0"])

    def test_lower_bound_inclusive(self) -> None:
        self.assertTrue(satisfies("1.2.3", ">=1.2.3"))
        self.assertFalse(satisfies("1.2.2", ">=1.2.3"))

    def test_upper_bound_exclusive(self) -> None:
        self.assertFalse(satisfies("1.2.3", "<1.2.3"))
        self.assertTrue(satisfies("1.2.2", "<1.2.3"))

    def test_conjunction(self) -> None:
        self.check(">=1.0.0 <2.0.0", ["1.0.0", "1.2.0", "1.2.3", "1.9.9"])

    def test_empty_intersection_matches_nothing(self) -> None:
        self.check(">=2.0.0 <1.0.0", [])

    def test_build_metadata_ignored(self) -> None:
        self.assertTrue(satisfies("1.2.3+build.9", "^1.2.0"))
        self.assertTrue(satisfies("2.0.0+x", ">=2.0.0"))

    def test_prerelease_excluded_by_default(self) -> None:
        self.assertFalse(satisfies("1.2.4-beta", "^1.2.0"))

    def test_prerelease_allowed_when_comparator_has_same_core(self) -> None:
        self.assertTrue(satisfies("1.2.3-beta", ">=1.2.3-alpha <2.0.0"))
        self.assertTrue(satisfies("1.2.3-beta", "^1.2.3-alpha"))

    def test_prerelease_not_allowed_for_other_core(self) -> None:
        self.assertFalse(satisfies("1.2.4-beta", ">=1.2.3-alpha <2.0.0"))

    def test_prerelease_below_release_of_same_core(self) -> None:
        self.assertTrue(satisfies("1.2.3-rc.1", ">=1.2.3-rc.0 <1.2.3"))
        self.assertFalse(satisfies("1.2.3", ">=1.2.3-rc.0 <1.2.3"))

    def test_accepts_semver_objects_and_range_objects(self) -> None:
        self.assertTrue(satisfies(SemVer(1, 5, 0), parse_range("^1.0.0")))

    def test_invalid_version_argument_rejected(self) -> None:
        with self.assertRaises(SemverRangeError):
            satisfies("1.x", "^1.0.0")

    def test_invalid_spec_argument_rejected(self) -> None:
        with self.assertRaises(SemverRangeError):
            satisfies("1.0.0", "1.0.0")

    def test_wrong_types_rejected(self) -> None:
        with self.assertRaises(TypeError):
            satisfies(None, "^1.0.0")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            satisfies("1.0.0", None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            satisfies(1, "^1.0.0")  # type: ignore[arg-type]

    def test_range_matches_rejects_non_semver(self) -> None:
        with self.assertRaises(TypeError):
            parse_range("^1.0.0").matches("1.0.0")  # type: ignore[arg-type]


class TestResolveVersions(unittest.TestCase):
    def test_returns_sorted_matches(self) -> None:
        got = resolve_versions("^1.0.0", ["1.9.0", "1.0.0", "2.0.0", "1.2.0"])
        self.assertEqual(texts(got), ["1.0.0", "1.2.0", "1.9.0"])

    def test_output_is_tuple_of_semver(self) -> None:
        got = resolve_versions("^1.0.0", ["1.0.0"])
        self.assertIsInstance(got, tuple)
        self.assertIsInstance(got[0], SemVer)

    def test_order_independent_of_input_order(self) -> None:
        forward = resolve_versions("^1.0.0", RELEASES)
        backward = resolve_versions("^1.0.0", list(reversed(RELEASES)))
        self.assertEqual(forward, backward)

    def test_duplicates_removed(self) -> None:
        got = resolve_versions(">=1.0.0", ["1.0.0", "1.0.0", SemVer(1, 0, 0), "1.1.0"])
        self.assertEqual(texts(got), ["1.0.0", "1.1.0"])

    def test_build_variants_kept_and_ordered(self) -> None:
        got = resolve_versions(">=1.0.0", ["1.0.0+b", "1.0.0+a", "1.0.0"])
        self.assertEqual(texts(got), ["1.0.0", "1.0.0+a", "1.0.0+b"])

    def test_mixed_str_and_semver_candidates(self) -> None:
        got = resolve_versions("~1.2.0", [SemVer(1, 2, 5), "1.2.1"])
        self.assertEqual(texts(got), ["1.2.1", "1.2.5"])

    def test_empty_candidates_returns_empty_tuple(self) -> None:
        self.assertEqual(resolve_versions("^1.0.0", []), ())

    def test_no_matches_returns_empty_tuple(self) -> None:
        self.assertEqual(resolve_versions("^3.0.0", RELEASES), ())

    def test_generator_candidates_accepted(self) -> None:
        got = resolve_versions("^1.0.0", (v for v in RELEASES))
        self.assertEqual(texts(got)[0], "1.0.0")

    def test_prerelease_candidates_filtered_by_default(self) -> None:
        got = resolve_versions("^1.0.0", ["1.1.0-rc.1", "1.1.0"])
        self.assertEqual(texts(got), ["1.1.0"])

    def test_invalid_candidate_rejected_even_when_not_matching(self) -> None:
        with self.assertRaises(SemverRangeError):
            resolve_versions("^1.0.0", ["1.0.0", "not-a-version"])

    def test_invalid_candidate_type_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_versions("^1.0.0", ["1.0.0", None])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            resolve_versions("^1.0.0", [["1.0.0"]])  # type: ignore[list-item]

    def test_bare_string_candidates_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_versions("^1.0.0", "1.0.0")  # type: ignore[arg-type]

    def test_non_iterable_candidates_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_versions("^1.0.0", None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            resolve_versions("^1.0.0", 1)  # type: ignore[arg-type]

    def test_bytes_candidates_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_versions("^1.0.0", b"1.0.0")  # type: ignore[arg-type]

    def test_non_str_spec_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_versions(None, ["1.0.0"])  # type: ignore[arg-type]

    def test_bool_candidate_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_versions("^1.0.0", [True])  # type: ignore[list-item]

    def test_accepts_prebuilt_range(self) -> None:
        got = resolve_versions(parse_range("~1.2.0"), RELEASES)
        self.assertEqual(texts(got), ["1.2.0", "1.2.3"])


class TestMaxSatisfying(unittest.TestCase):
    def test_returns_highest_match(self) -> None:
        self.assertEqual(str(max_satisfying("^1.0.0", RELEASES)), "1.9.9")

    def test_returns_none_when_no_match(self) -> None:
        self.assertIsNone(max_satisfying("^9.0.0", RELEASES))

    def test_returns_none_for_empty_candidates(self) -> None:
        self.assertIsNone(max_satisfying(">=0.0.0", []))

    def test_returns_semver_instance(self) -> None:
        self.assertIsInstance(max_satisfying(">=0.0.0", ["0.0.1"]), SemVer)

    def test_invalid_spec_rejected(self) -> None:
        with self.assertRaises(SemverRangeError):
            max_satisfying("", RELEASES)

    def test_invalid_candidates_rejected(self) -> None:
        with self.assertRaises(TypeError):
            max_satisfying("^1.0.0", "1.0.0")  # type: ignore[arg-type]


class TestVersionRangeMatches(unittest.TestCase):
    def test_range_matches_method(self) -> None:
        r = parse_range("^1.0.0")
        self.assertTrue(r.matches(parse_version("1.4.0")))
        self.assertFalse(r.matches(parse_version("2.0.0")))

    def test_range_allows_prerelease_of_helper(self) -> None:
        r = parse_range(">=1.0.0-rc.1")
        self.assertTrue(r.allows_prerelease_of(parse_version("1.0.0-rc.2")))
        self.assertFalse(r.allows_prerelease_of(parse_version("1.0.1-rc.2")))


if __name__ == "__main__":
    unittest.main()
