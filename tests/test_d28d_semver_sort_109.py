import unittest

from repo_ready.d28d_semver_sort_109 import (
    SemVer,
    compare_semver,
    parse_semver,
    semver_sort,
)

# SemVer 2.0.0 section 11 precedence example, lowest to highest.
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


class TestParseSemver(unittest.TestCase):
    def test_core_only(self) -> None:
        v = parse_semver("1.2.3")
        self.assertEqual((v.major, v.minor, v.patch), (1, 2, 3))
        self.assertEqual(v.prerelease, ())
        self.assertEqual(v.build, ())

    def test_prerelease_and_build(self) -> None:
        v = parse_semver("1.0.0-alpha.1+exp.sha.5114f85")
        self.assertEqual(v.prerelease, ("alpha", "1"))
        self.assertEqual(v.build, ("exp", "sha", "5114f85"))

    def test_zero_version(self) -> None:
        v = parse_semver("0.0.0")
        self.assertEqual((v.major, v.minor, v.patch), (0, 0, 0))

    def test_build_may_have_leading_zeros(self) -> None:
        self.assertEqual(parse_semver("1.0.0+001").build, ("001",))

    def test_prerelease_with_hyphens(self) -> None:
        self.assertEqual(parse_semver("1.0.0-x-y-z.--").prerelease, ("x-y-z", "--"))

    def test_round_trip_str(self) -> None:
        for text in ("1.2.3", "1.2.3-rc.1", "1.2.3+build.9", "1.2.3-rc.1+b.2"):
            with self.subTest(text=text):
                self.assertEqual(str(parse_semver(text)), text)

    def test_large_component_is_exact(self) -> None:
        big = str(10**30)
        self.assertEqual(parse_semver(f"{big}.0.0").major, 10**30)

    def test_rejects_non_str_type(self) -> None:
        for value in (None, 1, b"1.0.0", ["1.0.0"], ("1", "0", "0")):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    parse_semver(value)  # type: ignore[arg-type]

    def test_rejects_leading_v(self) -> None:
        with self.assertRaises(ValueError):
            parse_semver("v1.0.0")

    def test_rejects_missing_component(self) -> None:
        with self.assertRaises(ValueError):
            parse_semver("1.0")

    def test_rejects_extra_component(self) -> None:
        with self.assertRaises(ValueError):
            parse_semver("1.0.0.0")

    def test_rejects_leading_zero_in_core(self) -> None:
        with self.assertRaises(ValueError):
            parse_semver("01.0.0")

    def test_rejects_leading_zero_in_numeric_prerelease(self) -> None:
        with self.assertRaises(ValueError):
            parse_semver("1.0.0-01")

    def test_rejects_empty_prerelease_identifier(self) -> None:
        with self.assertRaises(ValueError):
            parse_semver("1.0.0-alpha..1")

    def test_rejects_empty_build_identifier(self) -> None:
        with self.assertRaises(ValueError):
            parse_semver("1.0.0+build.")

    def test_rejects_empty_prerelease_marker(self) -> None:
        with self.assertRaises(ValueError):
            parse_semver("1.0.0-")

    def test_rejects_empty_build_marker(self) -> None:
        with self.assertRaises(ValueError):
            parse_semver("1.0.0+")

    def test_rejects_empty_string(self) -> None:
        with self.assertRaises(ValueError):
            parse_semver("")

    def test_rejects_surrounding_whitespace(self) -> None:
        with self.assertRaises(ValueError):
            parse_semver(" 1.0.0")

    def test_rejects_trailing_newline(self) -> None:
        with self.assertRaises(ValueError):
            parse_semver("1.0.0\n")

    def test_rejects_non_ascii_digits(self) -> None:
        with self.assertRaises(ValueError):
            parse_semver("\u0661.0.0")

    def test_rejects_invalid_character_in_prerelease(self) -> None:
        with self.assertRaises(ValueError):
            parse_semver("1.0.0-alpha_1")

    def test_rejects_plus_inside_build(self) -> None:
        with self.assertRaises(ValueError):
            parse_semver("1.0.0+a+b")

    def test_rejects_too_many_digits(self) -> None:
        with self.assertRaises(ValueError):
            parse_semver("9" * 5000 + ".0.0")


class TestSemVerDataclass(unittest.TestCase):
    def test_is_frozen(self) -> None:
        v = SemVer(1, 0, 0)
        with self.assertRaises(AttributeError):
            v.major = 2  # type: ignore[misc]

    def test_defaults_are_empty_tuples(self) -> None:
        v = SemVer(1, 2, 3)
        self.assertEqual(v.prerelease, ())
        self.assertEqual(v.build, ())

    def test_equal_records_are_equal(self) -> None:
        self.assertEqual(parse_semver("1.0.0-rc.1"), SemVer(1, 0, 0, ("rc", "1")))

    def test_rejects_bool_component(self) -> None:
        with self.assertRaises(TypeError):
            SemVer(True, 0, 0)  # type: ignore[arg-type]

    def test_rejects_float_component(self) -> None:
        with self.assertRaises(TypeError):
            SemVer(1.0, 0, 0)  # type: ignore[arg-type]

    def test_rejects_str_component(self) -> None:
        with self.assertRaises(TypeError):
            SemVer("1", 0, 0)  # type: ignore[arg-type]

    def test_rejects_oversized_component(self) -> None:
        with self.assertRaises(ValueError):
            SemVer(10**5000, 0, 0)

    def test_rejects_negative_component(self) -> None:
        with self.assertRaises(ValueError):
            SemVer(-1, 0, 0)

    def test_rejects_list_prerelease(self) -> None:
        with self.assertRaises(TypeError):
            SemVer(1, 0, 0, prerelease=["rc"])  # type: ignore[arg-type]

    def test_rejects_non_str_prerelease_identifier(self) -> None:
        with self.assertRaises(TypeError):
            SemVer(1, 0, 0, prerelease=(["rc"],))  # type: ignore[arg-type]

    def test_rejects_invalid_prerelease_identifier(self) -> None:
        with self.assertRaises(ValueError):
            SemVer(1, 0, 0, prerelease=("01",))

    def test_rejects_list_build(self) -> None:
        with self.assertRaises(TypeError):
            SemVer(1, 0, 0, build=["b"])  # type: ignore[arg-type]

    def test_rejects_invalid_build_identifier(self) -> None:
        with self.assertRaises(ValueError):
            SemVer(1, 0, 0, build=("",))

    def test_rejects_non_str_build_identifier(self) -> None:
        with self.assertRaises(TypeError):
            SemVer(1, 0, 0, build=(1,))  # type: ignore[arg-type]


class TestCompareSemver(unittest.TestCase):
    def test_core_numeric_not_lexical(self) -> None:
        self.assertEqual(compare_semver("1.10.0", "1.9.0"), 1)

    def test_major_dominates(self) -> None:
        self.assertEqual(compare_semver("2.0.0", "1.99.99"), 1)

    def test_minor_dominates_patch(self) -> None:
        self.assertEqual(compare_semver("1.2.0", "1.1.99"), 1)

    def test_patch_compared(self) -> None:
        self.assertEqual(compare_semver("1.0.1", "1.0.2"), -1)

    def test_equal(self) -> None:
        self.assertEqual(compare_semver("1.0.0", "1.0.0"), 0)

    def test_release_above_prerelease(self) -> None:
        self.assertEqual(compare_semver("1.0.0", "1.0.0-rc.1"), 1)

    def test_prerelease_below_release_symmetric(self) -> None:
        self.assertEqual(compare_semver("1.0.0-rc.1", "1.0.0"), -1)

    def test_numeric_prerelease_identifiers_compared_as_ints(self) -> None:
        self.assertEqual(compare_semver("1.0.0-beta.2", "1.0.0-beta.11"), -1)

    def test_numeric_below_alphanumeric(self) -> None:
        self.assertEqual(compare_semver("1.0.0-1", "1.0.0-alpha"), -1)

    def test_alphanumeric_ascii_order(self) -> None:
        self.assertEqual(compare_semver("1.0.0-alpha", "1.0.0-beta"), -1)

    def test_longer_prerelease_wins_on_shared_prefix(self) -> None:
        self.assertEqual(compare_semver("1.0.0-alpha.1", "1.0.0-alpha"), 1)

    def test_build_metadata_ignored(self) -> None:
        self.assertEqual(compare_semver("1.0.0+a", "1.0.0+b"), 0)

    def test_build_metadata_ignored_with_prerelease(self) -> None:
        self.assertEqual(compare_semver("1.0.0-rc.1+zzz", "1.0.0-rc.1+aaa"), 0)

    def test_accepts_semver_objects(self) -> None:
        self.assertEqual(compare_semver(SemVer(2, 0, 0), parse_semver("1.0.0")), 1)

    def test_accepts_mixed_objects_and_strings(self) -> None:
        self.assertEqual(compare_semver(SemVer(1, 0, 0), "1.0.0"), 0)

    def test_spec_precedence_chain(self) -> None:
        for lower, higher in zip(SPEC_ORDER, SPEC_ORDER[1:]):
            with self.subTest(lower=lower, higher=higher):
                self.assertEqual(compare_semver(lower, higher), -1)
                self.assertEqual(compare_semver(higher, lower), 1)

    def test_rejects_non_version_type(self) -> None:
        for bad in (None, 1, 1.0, ("1", "0", "0")):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    compare_semver(bad, "1.0.0")  # type: ignore[arg-type]
                with self.assertRaises(TypeError):
                    compare_semver("1.0.0", bad)  # type: ignore[arg-type]

    def test_rejects_malformed_string(self) -> None:
        with self.assertRaises(ValueError):
            compare_semver("1.0", "1.0.0")

    def test_rejects_malformed_right_string(self) -> None:
        with self.assertRaises(ValueError):
            compare_semver("1.0.0", "x")


class TestSemverSort(unittest.TestCase):
    def test_empty_input(self) -> None:
        self.assertEqual(semver_sort([]), [])

    def test_empty_generator(self) -> None:
        self.assertEqual(semver_sort(x for x in []), [])

    def test_single_item(self) -> None:
        self.assertEqual(semver_sort(["1.0.0"]), [parse_semver("1.0.0")])

    def test_spec_order_from_shuffled_input(self) -> None:
        shuffled = [SPEC_ORDER[i] for i in (5, 0, 7, 3, 1, 6, 2, 4)]
        result = [str(v) for v in semver_sort(shuffled)]
        self.assertEqual(result, SPEC_ORDER)

    def test_numeric_not_lexical(self) -> None:
        result = [str(v) for v in semver_sort(["1.10.0", "1.2.0", "1.9.0"])]
        self.assertEqual(result, ["1.2.0", "1.9.0", "1.10.0"])

    def test_reverse(self) -> None:
        result = [str(v) for v in semver_sort(SPEC_ORDER, reverse=True)]
        self.assertEqual(result, list(reversed(SPEC_ORDER)))

    def test_accepts_semver_objects(self) -> None:
        result = semver_sort([SemVer(2, 0, 0), "1.0.0"])
        self.assertEqual([str(v) for v in result], ["1.0.0", "2.0.0"])

    def test_build_tie_break_is_input_order_independent(self) -> None:
        a = semver_sort(["1.0.0+b", "1.0.0+a"])
        b = semver_sort(["1.0.0+a", "1.0.0+b"])
        self.assertEqual(a, b)
        self.assertEqual([str(v) for v in a], ["1.0.0+a", "1.0.0+b"])

    def test_returns_new_list(self) -> None:
        data = ["2.0.0", "1.0.0"]
        result = semver_sort(data)
        self.assertIsInstance(result, list)
        self.assertEqual(data, ["2.0.0", "1.0.0"])

    def test_rejects_single_string(self) -> None:
        with self.assertRaises(TypeError):
            semver_sort("1.0.0")  # type: ignore[arg-type]

    def test_rejects_bytes(self) -> None:
        with self.assertRaises(TypeError):
            semver_sort(b"1.0.0")  # type: ignore[arg-type]

    def test_rejects_non_iterable(self) -> None:
        with self.assertRaises(TypeError):
            semver_sort(1)  # type: ignore[arg-type]

    def test_rejects_none(self) -> None:
        with self.assertRaises(TypeError):
            semver_sort(None)  # type: ignore[arg-type]

    def test_rejects_non_version_element(self) -> None:
        for bad in (None, 1, ["1.0.0"], ("1", "0", "0")):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    semver_sort(["1.0.0", bad])  # type: ignore[list-item]

    def test_rejects_malformed_element(self) -> None:
        with self.assertRaises(ValueError):
            semver_sort(["1.0.0", "1.0"])

    def test_rejects_empty_string_element(self) -> None:
        with self.assertRaises(ValueError):
            semver_sort(["1.0.0", ""])

    def test_rejects_non_bool_reverse(self) -> None:
        for bad in (0, 1, None, "yes"):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    semver_sort(["1.0.0"], reverse=bad)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
