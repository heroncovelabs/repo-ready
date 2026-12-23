import itertools
import unittest

from repo_ready.semver_prerelease_sorter_n23p1 import (
    SemVer,
    compare_semver,
    parse_semver,
    precedence_key,
    sort_semvers,
)

# Canonical ascending example from the SemVer 2.0 specification, item 11.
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
    def test_plain_release(self) -> None:
        self.assertEqual(parse_semver("1.2.3"), SemVer(1, 2, 3))

    def test_prerelease_and_build(self) -> None:
        parsed = parse_semver("1.0.0-alpha.1+exp.sha.5114f85")
        self.assertEqual(parsed.prerelease, ("alpha", "1"))
        self.assertEqual(parsed.build, ("exp", "sha", "5114f85"))

    def test_build_only(self) -> None:
        parsed = parse_semver("1.0.0+20130313144700")
        self.assertEqual(parsed.prerelease, ())
        self.assertEqual(parsed.build, ("20130313144700",))

    def test_hyphens_and_zero_identifiers(self) -> None:
        parsed = parse_semver("0.0.0-0.x-y-z.--+001.-")
        self.assertEqual(parsed.prerelease, ("0", "x-y-z", "--"))
        self.assertEqual(parsed.build, ("001", "-"))

    def test_alphanumeric_with_leading_zero_is_allowed(self) -> None:
        self.assertEqual(parse_semver("1.0.0-0abc").prerelease, ("0abc",))

    def test_large_numbers(self) -> None:
        parsed = parse_semver("99999999999999999999.0.1")
        self.assertEqual(parsed.major, 99999999999999999999)

    def test_round_trip_str(self) -> None:
        for text in ["1.2.3", "1.0.0-rc.1", "1.0.0+b.1", "2.0.0-x.7.z.92+meta-data"]:
            with self.subTest(text=text):
                self.assertEqual(str(parse_semver(text)), text)

    def test_invalid_strings_raise_value_error(self) -> None:
        invalid = [
            "",
            "1",
            "1.2",
            "1.2.3.4",
            "v1.2.3",
            " 1.2.3",
            "1.2.3 ",
            "01.2.3",
            "1.02.3",
            "1.2.03",
            "1.2.3-",
            "1.2.3+",
            "1.2.3-alpha..1",
            "1.2.3-alpha.",
            "1.2.3-01",
            "1.2.3+build..1",
            "1.2.3-alpha_beta",
            "1.2.3+build!",
            "-1.2.3",
            "a.b.c",
            "1.2.3\n",
            "１.2.3",
        ]
        for text in invalid:
            with self.subTest(text=text):
                with self.assertRaises(ValueError):
                    parse_semver(text)

    def test_non_string_raises_type_error(self) -> None:
        for value in [None, 123, 1.2, b"1.2.3", ["1.2.3"]]:
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    parse_semver(value)  # type: ignore[arg-type]


class TestCompareSemver(unittest.TestCase):
    def test_spec_order_pairwise(self) -> None:
        for i, j in itertools.combinations(range(len(SPEC_ORDER)), 2):
            with self.subTest(lower=SPEC_ORDER[i], higher=SPEC_ORDER[j]):
                self.assertEqual(compare_semver(SPEC_ORDER[i], SPEC_ORDER[j]), -1)
                self.assertEqual(compare_semver(SPEC_ORDER[j], SPEC_ORDER[i]), 1)

    def test_core_numeric_comparison(self) -> None:
        self.assertEqual(compare_semver("1.0.0", "2.0.0"), -1)
        self.assertEqual(compare_semver("2.0.0", "2.1.0"), -1)
        self.assertEqual(compare_semver("2.1.0", "2.1.1"), -1)
        self.assertEqual(compare_semver("1.10.0", "1.9.0"), 1)

    def test_build_metadata_ignored(self) -> None:
        self.assertEqual(compare_semver("1.0.0+a", "1.0.0+b"), 0)
        self.assertEqual(compare_semver("1.0.0-rc.1+x", "1.0.0-rc.1"), 0)

    def test_numeric_identifier_below_alphanumeric(self) -> None:
        self.assertEqual(compare_semver("1.0.0-999", "1.0.0-a"), -1)
        self.assertEqual(compare_semver("1.0.0-1", "1.0.0-0a"), -1)

    def test_alphanumeric_ascii_order(self) -> None:
        self.assertEqual(compare_semver("1.0.0-Beta", "1.0.0-alpha"), -1)
        self.assertEqual(compare_semver("1.0.0--", "1.0.0-0a"), -1)

    def test_prerelease_on_higher_core_beats_release(self) -> None:
        self.assertEqual(compare_semver("1.0.1-alpha", "1.0.0"), 1)

    def test_accepts_semver_instances(self) -> None:
        self.assertEqual(compare_semver(SemVer(1, 0, 0), "1.0.0-rc.1"), 1)

    def test_invalid_operand_raises(self) -> None:
        with self.assertRaises(ValueError):
            compare_semver("1.0.0", "1.0")
        with self.assertRaises(TypeError):
            compare_semver(None, "1.0.0")  # type: ignore[arg-type]


class TestPrecedenceKey(unittest.TestCase):
    def test_key_ignores_build(self) -> None:
        self.assertEqual(precedence_key("1.0.0+a"), precedence_key("1.0.0+zzz"))

    def test_key_orders_release_after_prerelease(self) -> None:
        self.assertLess(precedence_key("1.0.0-rc.1"), precedence_key("1.0.0"))


class TestSortSemvers(unittest.TestCase):
    def test_spec_order_from_reversed(self) -> None:
        self.assertEqual(sort_semvers(reversed(SPEC_ORDER)), SPEC_ORDER)

    def test_deterministic_for_every_permutation(self) -> None:
        sample = ["1.0.0+b", "1.0.0-rc.1", "1.0.0+a", "0.9.0", "1.0.0"]
        expected = ["0.9.0", "1.0.0-rc.1", "1.0.0", "1.0.0+a", "1.0.0+b"]
        for perm in itertools.permutations(sample):
            with self.subTest(perm=perm):
                self.assertEqual(sort_semvers(perm), expected)

    def test_reverse(self) -> None:
        self.assertEqual(sort_semvers(SPEC_ORDER, reverse=True), SPEC_ORDER[::-1])

    def test_duplicates_preserved(self) -> None:
        self.assertEqual(
            sort_semvers(["1.0.0", "0.1.0", "1.0.0"]), ["0.1.0", "1.0.0", "1.0.0"]
        )

    def test_numeric_not_lexical(self) -> None:
        self.assertEqual(
            sort_semvers(["1.10.0", "1.2.0", "1.0.0-beta.11", "1.0.0-beta.2"]),
            ["1.0.0-beta.2", "1.0.0-beta.11", "1.2.0", "1.10.0"],
        )

    def test_empty_input(self) -> None:
        self.assertEqual(sort_semvers([]), [])

    def test_does_not_mutate_input(self) -> None:
        data = ["2.0.0", "1.0.0"]
        sort_semvers(data)
        self.assertEqual(data, ["2.0.0", "1.0.0"])

    def test_invalid_entry_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "1.0"):
            sort_semvers(["1.0.0", "1.0"])

    def test_non_string_entry_raises(self) -> None:
        with self.assertRaises(TypeError):
            sort_semvers(["1.0.0", 2])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            sort_semvers(["1.0.0", SemVer(1, 0, 0)])  # type: ignore[list-item]

    def test_single_string_rejected(self) -> None:
        with self.assertRaises(TypeError):
            sort_semvers("1.0.0")


if __name__ == "__main__":
    unittest.main()
