import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28d_semver_sort_019 import (
    SemVer,
    SemVerError,
    compare_semver,
    parse_semver,
    sort_semver,
)

# Precedence chain from the SemVer 2.0.0 specification, section 11.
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
    def test_parses_core_version(self) -> None:
        self.assertEqual(parse_semver("1.2.3"), SemVer(1, 2, 3))

    def test_parses_prerelease_and_build(self) -> None:
        version = parse_semver("1.0.0-alpha.1+build.001.sha-5114f85")
        self.assertEqual(version.prerelease, ("alpha", "1"))
        self.assertEqual(version.build, ("build", "001", "sha-5114f85"))
        self.assertTrue(version.is_prerelease)

    def test_parses_build_without_prerelease(self) -> None:
        version = parse_semver("1.0.0+20130313144700")
        self.assertEqual(version.prerelease, ())
        self.assertEqual(version.build, ("20130313144700",))
        self.assertFalse(version.is_prerelease)

    def test_boundary_values(self) -> None:
        self.assertEqual(parse_semver("0.0.0"), SemVer(0, 0, 0))
        huge = "18446744073709551616"
        self.assertEqual(parse_semver(f"{huge}.0.0").major, 2**64)

    def test_hyphen_and_leading_zero_alphanumeric_identifiers(self) -> None:
        self.assertEqual(parse_semver("1.0.0---").prerelease, ("--",))
        self.assertEqual(parse_semver("1.0.0-0a.01b").prerelease, ("0a", "01b"))
        self.assertEqual(parse_semver("1.0.0-0").prerelease, ("0",))

    def test_round_trips_to_string(self) -> None:
        for text in ["0.0.0", "1.2.3-rc.1", "1.2.3+b.2", "10.20.30-x.7.z.92+meta-data"]:
            with self.subTest(text=text):
                self.assertEqual(str(parse_semver(text)), text)

    def test_rejects_malformed_strings(self) -> None:
        invalid = [
            "",
            " ",
            "1",
            "1.2",
            "1.2.3.4",
            "v1.2.3",
            " 1.2.3",
            "1.2.3 ",
            "1.2.3\n",
            "01.2.3",
            "1.02.3",
            "1.2.03",
            "-1.2.3",
            "1.2.3-",
            "1.2.3+",
            "1.2.3-+",
            "1.2.3-alpha..1",
            "1.2.3-alpha.",
            "1.2.3+build..1",
            "1.2.3-01",
            "1.2.3-alpha.01",
            "1.2.3-alpha_beta",
            "1.2.3+build!",
            "1.2.3+a+b",
            "a.b.c",
            "١.0.0",
            "1.0.0-١",
        ]
        for text in invalid:
            with self.subTest(text=text):
                with self.assertRaises(SemVerError):
                    parse_semver(text)

    def test_rejects_non_string_input(self) -> None:
        for value in [None, 1, 1.0, b"1.0.0", ["1.0.0"]]:
            with self.subTest(value=value):
                with self.assertRaises(SemVerError):
                    parse_semver(value)  # type: ignore[arg-type]

    def test_error_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            parse_semver("nope")


class TestSemVerDataclass(unittest.TestCase):
    def test_is_frozen(self) -> None:
        version = SemVer(1, 0, 0)
        with self.assertRaises(FrozenInstanceError):
            version.major = 2  # type: ignore[misc]

    def test_validates_direct_construction(self) -> None:
        bad_kwargs = [
            {"major": -1, "minor": 0, "patch": 0},
            {"major": True, "minor": 0, "patch": 0},
            {"major": 1, "minor": 1.5, "patch": 0},
            {"major": 1, "minor": 0, "patch": "3"},
            {"major": 1, "minor": 0, "patch": 0, "prerelease": ["alpha"]},
            {"major": 1, "minor": 0, "patch": 0, "prerelease": ("",)},
            {"major": 1, "minor": 0, "patch": 0, "prerelease": ("01",)},
            {"major": 1, "minor": 0, "patch": 0, "prerelease": (1,)},
            {"major": 1, "minor": 0, "patch": 0, "build": ("a.b",)},
            {"major": 1, "minor": 0, "patch": 0, "build": ("",)},
        ]
        for kwargs in bad_kwargs:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(SemVerError):
                    SemVer(**kwargs)  # type: ignore[arg-type]

    def test_structural_equality_includes_build(self) -> None:
        self.assertNotEqual(parse_semver("1.0.0+a"), parse_semver("1.0.0+b"))
        self.assertEqual(hash(parse_semver("1.0.0+a")), hash(SemVer(1, 0, 0, (), ("a",))))


class TestCompareSemver(unittest.TestCase):
    def test_spec_precedence_chain(self) -> None:
        for lower, higher in zip(SPEC_ORDER, SPEC_ORDER[1:]):
            with self.subTest(lower=lower, higher=higher):
                self.assertEqual(compare_semver(lower, higher), -1)
                self.assertEqual(compare_semver(higher, lower), 1)

    def test_core_fields_compare_numerically(self) -> None:
        self.assertEqual(compare_semver("1.9.0", "1.10.0"), -1)
        self.assertEqual(compare_semver("2.0.0", "1.99.99"), 1)
        self.assertEqual(compare_semver("1.0.9", "1.0.10"), -1)

    def test_numeric_identifiers_sort_before_alphanumeric(self) -> None:
        self.assertEqual(compare_semver("1.0.0-999", "1.0.0-a"), -1)
        self.assertEqual(compare_semver("1.0.0-2", "1.0.0-10"), -1)
        # Alphanumeric identifiers compare in ASCII order.
        self.assertEqual(compare_semver("1.0.0-Z", "1.0.0-a"), -1)
        self.assertEqual(compare_semver("1.0.0-10a", "1.0.0-2a"), -1)

    def test_build_metadata_is_ignored(self) -> None:
        self.assertEqual(compare_semver("1.0.0+a", "1.0.0+b"), 0)
        self.assertEqual(compare_semver("1.0.0-rc.1+x", "1.0.0-rc.1"), 0)

    def test_accepts_parsed_versions(self) -> None:
        self.assertEqual(compare_semver(SemVer(1, 0, 0), "1.0.0"), 0)
        self.assertEqual(compare_semver(parse_semver("1.0.0-rc.1"), SemVer(1, 0, 0)), -1)

    def test_rejects_invalid_operands(self) -> None:
        with self.assertRaises(SemVerError):
            compare_semver("1.0.0", "1.0")
        with self.assertRaises(SemVerError):
            compare_semver(None, "1.0.0")  # type: ignore[arg-type]


class TestSortSemver(unittest.TestCase):
    def test_empty_input(self) -> None:
        self.assertEqual(sort_semver([]), [])
        self.assertEqual(sort_semver(iter(())), [])

    def test_sorts_spec_chain_from_any_order(self) -> None:
        shuffled = [SPEC_ORDER[i] for i in (7, 3, 0, 5, 1, 6, 2, 4)]
        result = [str(v) for v in sort_semver(shuffled)]
        self.assertEqual(result, SPEC_ORDER)

    def test_reverse(self) -> None:
        result = [str(v) for v in sort_semver(SPEC_ORDER, reverse=True)]
        self.assertEqual(result, list(reversed(SPEC_ORDER)))

    def test_ties_are_deterministic_regardless_of_input_order(self) -> None:
        versions = ["1.0.0+b", "1.0.0", "1.0.0+a", "0.9.0"]
        expected = ["0.9.0", "1.0.0", "1.0.0+a", "1.0.0+b"]
        self.assertEqual([str(v) for v in sort_semver(versions)], expected)
        self.assertEqual([str(v) for v in sort_semver(reversed(versions))], expected)

    def test_duplicates_are_kept(self) -> None:
        result = [str(v) for v in sort_semver(["1.0.0", "0.1.0", "1.0.0"])]
        self.assertEqual(result, ["0.1.0", "1.0.0", "1.0.0"])

    def test_accepts_mixed_inputs_and_returns_semver(self) -> None:
        result = sort_semver([SemVer(2, 0, 0), "1.0.0"])
        self.assertEqual(result, [SemVer(1, 0, 0), SemVer(2, 0, 0)])

    def test_rejects_malformed_record(self) -> None:
        with self.assertRaisesRegex(SemVerError, "1.0.0-01"):
            sort_semver(["1.0.0", "1.0.0-01"])
        with self.assertRaises(SemVerError):
            sort_semver(["1.0.0", 3])  # type: ignore[list-item]

    def test_rejects_bare_string(self) -> None:
        with self.assertRaises(SemVerError):
            sort_semver("1.0.0")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
