import unittest

from repo_ready.d28d_semver_sort_089 import (
    SemVer,
    SemVerError,
    compare_semver,
    parse_semver,
    sort_semver,
)


class TestParseSemver(unittest.TestCase):
    def test_core_only(self) -> None:
        self.assertEqual(parse_semver("1.2.3"), SemVer(1, 2, 3))

    def test_zero_version(self) -> None:
        self.assertEqual(parse_semver("0.0.0"), SemVer(0, 0, 0))

    def test_prerelease_identifiers(self) -> None:
        version = parse_semver("1.0.0-alpha.1.beta-2")
        self.assertEqual(version.prerelease, ("alpha", "1", "beta-2"))
        self.assertEqual(version.build, ())

    def test_build_metadata_keeps_leading_zeros(self) -> None:
        version = parse_semver("1.0.0+001.exp.sha.5114f85")
        self.assertEqual(version.build, ("001", "exp", "sha", "5114f85"))

    def test_prerelease_and_build(self) -> None:
        version = parse_semver("2.1.0-rc.1+build.5")
        self.assertEqual(version, SemVer(2, 1, 0, ("rc", "1"), ("build", "5")))

    def test_hyphen_only_identifier_is_valid(self) -> None:
        self.assertEqual(parse_semver("1.0.0--").prerelease, ("-",))

    def test_zero_numeric_prerelease_is_valid(self) -> None:
        self.assertEqual(parse_semver("1.0.0-0").prerelease, ("0",))

    def test_large_numbers_are_exact(self) -> None:
        big = 10**30
        self.assertEqual(parse_semver(f"{big}.0.0").major, big)

    def test_str_round_trip(self) -> None:
        for text in ("1.2.3", "1.0.0-alpha.1", "1.0.0+b.2", "1.0.0-rc.1+b"):
            with self.subTest(text=text):
                self.assertEqual(str(parse_semver(text)), text)

    def test_rejects_non_string_types(self) -> None:
        for value in (None, 123, b"1.0.0", ["1.0.0"], ("1", "0", "0"), SemVer(1, 0, 0)):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    parse_semver(value)

    def test_rejects_malformed_core(self) -> None:
        for text in ("", "1", "1.2", "1.2.3.4", "v1.2.3", "01.2.3", "1.02.3", "1.2.03",
                     "1.2.-3", "a.b.c", " 1.2.3", "1.2.3 ", "1.2.3\n", "1.2.3\n-rc"):
            with self.subTest(text=text):
                with self.assertRaises(SemVerError):
                    parse_semver(text)

    def test_rejects_non_ascii_digits(self) -> None:
        with self.assertRaises(SemVerError):
            parse_semver("\u0661.0.0")

    def test_rejects_empty_prerelease(self) -> None:
        for text in ("1.0.0-", "1.0.0-+build"):
            with self.subTest(text=text):
                with self.assertRaises(SemVerError):
                    parse_semver(text)

    def test_rejects_empty_build(self) -> None:
        for text in ("1.0.0+", "1.0.0-rc.1+"):
            with self.subTest(text=text):
                with self.assertRaises(SemVerError):
                    parse_semver(text)

    def test_rejects_empty_identifiers(self) -> None:
        for text in ("1.0.0-a..b", "1.0.0-.a", "1.0.0-a.", "1.0.0+a..b", "1.0.0+.a", "1.0.0+a."):
            with self.subTest(text=text):
                with self.assertRaises(SemVerError):
                    parse_semver(text)

    def test_rejects_leading_zero_numeric_prerelease(self) -> None:
        for text in ("1.0.0-01", "1.0.0-alpha.00", "1.0.0-0.01"):
            with self.subTest(text=text):
                with self.assertRaises(SemVerError):
                    parse_semver(text)

    def test_rejects_invalid_characters(self) -> None:
        for text in ("1.0.0-al_pha", "1.0.0+build/1", "1.0.0-a b", "1.0.0+a+b", "1.0.0-a+b+c"):
            with self.subTest(text=text):
                with self.assertRaises(SemVerError):
                    parse_semver(text)


class TestSemVerRecord(unittest.TestCase):
    def test_defaults_are_empty(self) -> None:
        version = SemVer(3, 4, 5)
        self.assertEqual(version.prerelease, ())
        self.assertEqual(version.build, ())

    def test_is_frozen(self) -> None:
        version = SemVer(1, 0, 0)
        with self.assertRaises(AttributeError):
            version.major = 2  # type: ignore[misc]

    def test_rejects_bool_and_non_int_fields(self) -> None:
        for value in (True, False, 1.0, "1", None):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    SemVer(value, 0, 0)  # type: ignore[arg-type]

    def test_rejects_negative_fields(self) -> None:
        with self.assertRaises(SemVerError):
            SemVer(0, -1, 0)

    def test_rejects_non_tuple_identifiers(self) -> None:
        with self.assertRaises(TypeError):
            SemVer(1, 0, 0, prerelease=["alpha"])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            SemVer(1, 0, 0, build="b")  # type: ignore[arg-type]

    def test_rejects_non_str_identifiers(self) -> None:
        with self.assertRaises(TypeError):
            SemVer(1, 0, 0, prerelease=(1,))  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            SemVer(1, 0, 0, build=(["x"],))  # type: ignore[arg-type]

    def test_rejects_invalid_identifier_text(self) -> None:
        with self.assertRaises(SemVerError):
            SemVer(1, 0, 0, prerelease=("01",))
        with self.assertRaises(SemVerError):
            SemVer(1, 0, 0, build=("",))
        with self.assertRaises(SemVerError):
            SemVer(1, 0, 0, build=("a+b",))


class TestCompareSemver(unittest.TestCase):
    def test_equal_versions(self) -> None:
        self.assertEqual(compare_semver("1.2.3", "1.2.3"), 0)

    def test_major_minor_patch_ordering(self) -> None:
        self.assertEqual(compare_semver("2.0.0", "1.9.9"), 1)
        self.assertEqual(compare_semver("1.10.0", "1.9.0"), 1)
        self.assertEqual(compare_semver("1.0.10", "1.0.9"), 1)
        self.assertEqual(compare_semver("1.0.0", "1.0.1"), -1)

    def test_numeric_comparison_is_not_lexical(self) -> None:
        self.assertEqual(compare_semver("1.0.9", "1.0.10"), -1)

    def test_large_core_numbers_compare_exactly(self) -> None:
        big = "9" * 4000
        self.assertEqual(compare_semver(f"{big}.0.0", "1.0.0"), 1)
        self.assertEqual(compare_semver(f"{big}.0.0", f"{big}.0.0"), 0)

    def test_core_number_beyond_interpreter_int_limit_is_rejected(self) -> None:
        with self.assertRaises(SemVerError):
            parse_semver("9" * 5000 + ".0.0")

    def test_prerelease_is_lower_than_release(self) -> None:
        self.assertEqual(compare_semver("1.0.0-alpha", "1.0.0"), -1)
        self.assertEqual(compare_semver("1.0.0", "1.0.0-rc.1"), 1)

    def test_prerelease_ordering_spec_example(self) -> None:
        ordered = ["1.0.0-alpha", "1.0.0-alpha.1", "1.0.0-alpha.beta",
                   "1.0.0-beta", "1.0.0-beta.2", "1.0.0-beta.11",
                   "1.0.0-rc.1", "1.0.0"]
        for lower, higher in zip(ordered, ordered[1:]):
            with self.subTest(lower=lower, higher=higher):
                self.assertEqual(compare_semver(lower, higher), -1)
                self.assertEqual(compare_semver(higher, lower), 1)

    def test_numeric_identifiers_are_below_alphanumeric(self) -> None:
        self.assertEqual(compare_semver("1.0.0-1", "1.0.0-a"), -1)

    def test_numeric_prerelease_identifiers_compare_by_value(self) -> None:
        self.assertEqual(compare_semver("1.0.0-2", "1.0.0-10"), -1)
        self.assertEqual(compare_semver("1.0.0-" + "9" * 5000, "1.0.0-" + "1" + "0" * 5000), -1)

    def test_alphanumeric_identifiers_compare_lexically(self) -> None:
        self.assertEqual(compare_semver("1.0.0-alpha", "1.0.0-beta"), -1)
        self.assertEqual(compare_semver("1.0.0-A", "1.0.0-a"), -1)

    def test_longer_prerelease_with_same_prefix_is_higher(self) -> None:
        self.assertEqual(compare_semver("1.0.0-alpha", "1.0.0-alpha.0"), -1)

    def test_build_metadata_is_ignored(self) -> None:
        self.assertEqual(compare_semver("1.0.0+a", "1.0.0+b"), 0)
        self.assertEqual(compare_semver("1.0.0-rc.1+a", "1.0.0-rc.1"), 0)

    def test_accepts_semver_objects_and_strings_mixed(self) -> None:
        self.assertEqual(compare_semver(SemVer(1, 0, 0), "1.0.0-rc.1"), 1)
        self.assertEqual(compare_semver("1.0.0", SemVer(1, 0, 1)), -1)

    def test_rejects_wrong_types(self) -> None:
        for value in (None, 1, b"1.0.0", ["1.0.0"]):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    compare_semver(value, "1.0.0")  # type: ignore[arg-type]
                with self.assertRaises(TypeError):
                    compare_semver("1.0.0", value)  # type: ignore[arg-type]

    def test_rejects_malformed_strings(self) -> None:
        with self.assertRaises(SemVerError):
            compare_semver("1.0", "1.0.0")
        with self.assertRaises(SemVerError):
            compare_semver("1.0.0", "v1.0.0")


class TestSortSemver(unittest.TestCase):
    def test_empty_input_gives_empty_list(self) -> None:
        self.assertEqual(sort_semver([]), [])
        self.assertEqual(sort_semver(()), [])
        self.assertEqual(sort_semver(iter([])), [])

    def test_single_item(self) -> None:
        self.assertEqual(sort_semver(["1.0.0"]), [SemVer(1, 0, 0)])

    def test_ascending_order(self) -> None:
        result = sort_semver(["1.10.0", "1.2.0", "1.0.0-rc.1", "1.0.0", "0.9.9"])
        self.assertEqual([str(v) for v in result],
                         ["0.9.9", "1.0.0-rc.1", "1.0.0", "1.2.0", "1.10.0"])

    def test_descending_order(self) -> None:
        result = sort_semver(["1.0.0", "2.0.0-beta", "2.0.0", "2.0.0-alpha", "1.5.0"], descending=True)
        self.assertEqual([str(v) for v in result],
                         ["2.0.0", "2.0.0-beta", "2.0.0-alpha", "1.5.0", "1.0.0"])

    def test_descending_flag_must_be_bool(self) -> None:
        for value in (1, 0, None, "yes"):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    sort_semver(["1.0.0"], descending=value)  # type: ignore[arg-type]

    def test_mixed_semver_and_strings(self) -> None:
        result = sort_semver([SemVer(2, 0, 0), "1.0.0", SemVer(1, 5, 0, ("rc", "1"))])
        self.assertEqual([str(v) for v in result], ["1.0.0", "1.5.0-rc.1", "2.0.0"])

    def test_build_metadata_tie_break_is_deterministic(self) -> None:
        forward = sort_semver(["1.0.0+b", "1.0.0+a", "1.0.0"])
        backward = sort_semver(["1.0.0", "1.0.0+a", "1.0.0+b"])
        self.assertEqual(forward, backward)
        self.assertEqual([str(v) for v in forward], ["1.0.0", "1.0.0+a", "1.0.0+b"])

    def test_does_not_mutate_input(self) -> None:
        items = ["2.0.0", "1.0.0"]
        sort_semver(items)
        self.assertEqual(items, ["2.0.0", "1.0.0"])

    def test_rejects_non_iterable_and_string_input(self) -> None:
        for value in (None, 1, "1.0.0", b"1.0.0", SemVer(1, 0, 0)):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    sort_semver(value)  # type: ignore[arg-type]

    def test_rejects_wrong_item_types(self) -> None:
        for bad in (None, 1, ["1.0.0"], ("1", 0, 0)):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    sort_semver(["1.0.0", bad])  # type: ignore[list-item]

    def test_rejects_malformed_items(self) -> None:
        with self.assertRaises(SemVerError):
            sort_semver(["1.0.0", "1.0"])
        with self.assertRaises(SemVerError):
            sort_semver(["1.0.0", ""])

    def test_descending_is_keyword_only(self) -> None:
        with self.assertRaises(TypeError):
            sort_semver(["1.0.0"], True)  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
