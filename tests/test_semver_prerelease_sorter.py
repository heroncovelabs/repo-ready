import itertools
import unittest

from repo_ready.semver_prerelease_sorter import (
    InvalidSemVerError,
    SemVer,
    compare_precedence,
    parse_semver,
    precedence_key,
    sort_semvers,
)

# The ordering example from rule 11 of the SemVer 2.0.0 specification.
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


class TestParse(unittest.TestCase):
    def test_all_components(self) -> None:
        self.assertEqual(
            parse_semver("1.2.3-rc.1+build.007"),
            SemVer(1, 2, 3, ("rc", "1"), ("build", "007")),
        )

    def test_release_without_suffixes(self) -> None:
        self.assertEqual(parse_semver("0.0.0"), SemVer(0, 0, 0))

    def test_hyphens_inside_identifiers(self) -> None:
        version = parse_semver("1.0.0-x-y.--+a-b.-")
        self.assertEqual(version.prerelease, ("x-y", "--"))
        self.assertEqual(version.build, ("a-b", "-"))

    def test_hyphen_in_build_is_not_a_prerelease(self) -> None:
        version = parse_semver("1.0.0+exp-sha")
        self.assertEqual(version.prerelease, ())
        self.assertEqual(version.build, ("exp-sha",))

    def test_leading_zeros_allowed_where_not_numeric(self) -> None:
        self.assertEqual(parse_semver("1.0.0-0a.0+00").prerelease, ("0a", "0"))

    def test_str_round_trips(self) -> None:
        for text in ["1.2.3", "1.2.3-a.1", "1.2.3+001", "1.2.3-a+b.c"]:
            with self.subTest(text=text):
                self.assertEqual(str(parse_semver(text)), text)

    def test_invalid_versions(self) -> None:
        invalid = [
            "",
            "1",
            "1.2",
            "1.2.3.4",
            "v1.2.3",
            "01.2.3",
            "1.02.3",
            "1.2.03",
            "-1.2.3",
            "1.2.x",
            " 1.2.3",
            "1.2.3 ",
            "1.2.3\n",
            "1.2.3-",
            "1.2.3+",
            "1.2.3-01",
            "1.2.3-a..b",
            "1.2.3-a.",
            "1.2.3+a..b",
            "1.2.3+a+b",
            "1.2.3-a_b",
            "1.2.3-é",
            "\u0661.2.3",
        ]
        for text in invalid:
            with self.subTest(text=text):
                with self.assertRaises(InvalidSemVerError):
                    parse_semver(text)

    def test_non_string_is_invalid(self) -> None:
        for value in [None, 1, b"1.2.3"]:
            with self.subTest(value=value):
                with self.assertRaises(InvalidSemVerError):
                    parse_semver(value)


class TestPrecedence(unittest.TestCase):
    def assert_ascending(self, versions: list[str]) -> None:
        for low, high in itertools.combinations(versions, 2):
            with self.subTest(low=low, high=high):
                self.assertEqual(compare_precedence(low, high), -1)
                self.assertEqual(compare_precedence(high, low), 1)

    def test_specification_example(self) -> None:
        self.assert_ascending(SPEC_ORDER)

    def test_core_is_numeric(self) -> None:
        self.assert_ascending(["1.9.0", "1.10.0", "1.11.0", "2.0.0", "10.0.0"])

    def test_core_outranks_prerelease_status(self) -> None:
        self.assert_ascending(["1.0.0", "1.0.1-alpha", "1.0.1"])

    def test_numeric_identifiers_below_alphanumeric(self) -> None:
        self.assert_ascending(["1.0.0-2", "1.0.0-10", "1.0.0--", "1.0.0-1a"])

    def test_alphanumeric_identifiers_use_ascii_order(self) -> None:
        self.assert_ascending(["1.0.0-RC", "1.0.0-alpha", "1.0.0-rc10", "1.0.0-rc2"])

    def test_large_numeric_identifiers(self) -> None:
        self.assert_ascending(
            ["1.0.0-99999999999999999999", "1.0.0-100000000000000000000"]
        )

    def test_build_metadata_is_ignored(self) -> None:
        self.assertEqual(compare_precedence("1.0.0+a", "1.0.0+b"), 0)
        self.assertEqual(compare_precedence("1.0.0-rc.1", "1.0.0-rc.1+9"), 0)
        self.assertEqual(
            precedence_key(parse_semver("1.0.0")),
            precedence_key(parse_semver("1.0.0+z")),
        )


class TestSort(unittest.TestCase):
    def test_every_permutation_sorts_the_same(self) -> None:
        expected = ["1.0.0-rc.1", "1.0.0", "1.0.0+a", "1.0.0+a.1", "1.0.0+b"]
        for permutation in itertools.permutations(expected):
            self.assertEqual(sort_semvers(permutation), expected)

    def test_specification_example_from_reversed_input(self) -> None:
        self.assertEqual(sort_semvers(reversed(SPEC_ORDER)), SPEC_ORDER)

    def test_reverse(self) -> None:
        self.assertEqual(
            sort_semvers(["1.0.0+a", "2.0.0", "1.0.0+b"], reverse=True),
            ["2.0.0", "1.0.0+b", "1.0.0+a"],
        )

    def test_duplicates_are_kept(self) -> None:
        self.assertEqual(
            sort_semvers(["2.0.0", "1.0.0", "2.0.0"]), ["1.0.0", "2.0.0", "2.0.0"]
        )

    def test_empty(self) -> None:
        self.assertEqual(sort_semvers([]), [])

    def test_input_is_not_modified(self) -> None:
        versions = ["2.0.0", "1.0.0"]
        sort_semvers(versions)
        self.assertEqual(versions, ["2.0.0", "1.0.0"])

    def test_invalid_entry_raises(self) -> None:
        with self.assertRaisesRegex(InvalidSemVerError, "'nope'"):
            sort_semvers(["1.0.0", "nope"])


if __name__ == "__main__":
    unittest.main()
