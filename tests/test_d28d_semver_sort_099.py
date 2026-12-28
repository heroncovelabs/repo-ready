import random
import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28d_semver_sort_099 import SemVer, compare_semver, parse_semver, sort_semver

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
    "2.0.0",
    "2.1.0",
    "2.1.1",
]


class TestParseSemver(unittest.TestCase):
    def test_parses_core_version(self) -> None:
        self.assertEqual(parse_semver("1.2.3"), SemVer(1, 2, 3))

    def test_parses_prerelease_and_build(self) -> None:
        version = parse_semver("1.0.0-alpha.1+exp.sha.5114f85")
        self.assertEqual(version.prerelease, ("alpha", "1"))
        self.assertEqual(version.build, ("exp", "sha", "5114f85"))
        self.assertTrue(version.is_prerelease)

    def test_build_only(self) -> None:
        version = parse_semver("1.0.0+20130313144700")
        self.assertEqual(version.prerelease, ())
        self.assertEqual(version.build, ("20130313144700",))
        self.assertFalse(version.is_prerelease)

    def test_valid_edge_identifiers(self) -> None:
        for text in (
            "0.0.0",
            "0.0.4",
            "1.0.0-0",
            "1.0.0-0A.is.legal",
            "1.0.0--",
            "1.0.0-x-y-z.--",
            "1.0.0-0alpha",
            "1.0.0+001",
            "1.0.0+0.build.-1",
            "1.0.0-alpha+beta-gamma",
        ):
            with self.subTest(text=text):
                self.assertEqual(str(parse_semver(text)), text)

    def test_large_numbers_are_exact(self) -> None:
        big = "99999999999999999999999"
        version = parse_semver(f"{big}.{big}.{big}-{big}")
        self.assertEqual(version.major, int(big))
        self.assertEqual(str(version), f"{big}.{big}.{big}-{big}")

    def test_round_trip(self) -> None:
        for text in SPEC_ORDER:
            with self.subTest(text=text):
                self.assertEqual(str(parse_semver(text)), text)

    def test_malformed_strings_raise_value_error(self) -> None:
        for text in (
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
            "1.2.3-+build",
            "1.2.3-alpha..1",
            "1.2.3-alpha.",
            "1.2.3-.alpha",
            "1.2.3+build..1",
            "1.2.3-01",
            "1.2.3-alpha.01",
            "1.2.3-alpha_beta",
            "1.2.3+build!",
            "1.2.3-é",
            "١.2.3",
            "a.b.c",
            "1.2.3-alpha+build+extra",
        ):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_semver(text)

    def test_non_string_raises_type_error(self) -> None:
        for value in (None, 1, 1.2, b"1.2.3", ["1.2.3"]):
            with self.subTest(value=value), self.assertRaises(TypeError):
                parse_semver(value)  # type: ignore[arg-type]


class TestSemVerDataclass(unittest.TestCase):
    def test_is_frozen(self) -> None:
        version = parse_semver("1.2.3")
        with self.assertRaises(FrozenInstanceError):
            version.major = 2  # type: ignore[misc]

    def test_direct_construction_validates(self) -> None:
        self.assertEqual(str(SemVer(1, 0, 0, ("rc", "1"), ("b",))), "1.0.0-rc.1+b")
        with self.assertRaises(ValueError):
            SemVer(-1, 0, 0)
        with self.assertRaises(TypeError):
            SemVer(True, 0, 0)
        with self.assertRaises(TypeError):
            SemVer(1, "0", 0)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            SemVer(1, 0, 0, ("01",))
        with self.assertRaises(ValueError):
            SemVer(1, 0, 0, ("",))
        with self.assertRaises(ValueError):
            SemVer(1, 0, 0, (), ("a.b",))
        with self.assertRaises(TypeError):
            SemVer(1, 0, 0, ["rc"])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            SemVer(1, 0, 0, (1,))  # type: ignore[arg-type]

    def test_ordering_operators(self) -> None:
        low, high = parse_semver("1.0.0-rc.1"), parse_semver("1.0.0")
        self.assertTrue(low < high)
        self.assertTrue(low <= high)
        self.assertTrue(high > low)
        self.assertTrue(high >= low)
        self.assertTrue(high >= parse_semver("1.0.0"))

    def test_equality_includes_build(self) -> None:
        self.assertEqual(parse_semver("1.0.0+a"), parse_semver("1.0.0+a"))
        self.assertNotEqual(parse_semver("1.0.0+a"), parse_semver("1.0.0+b"))
        self.assertLess(parse_semver("1.0.0"), parse_semver("1.0.0+a"))

    def test_comparison_with_other_types_is_unsupported(self) -> None:
        with self.assertRaises(TypeError):
            parse_semver("1.0.0") < "1.0.0"  # type: ignore[operator]


class TestCompareSemver(unittest.TestCase):
    def test_spec_precedence_chain(self) -> None:
        for low, high in zip(SPEC_ORDER, SPEC_ORDER[1:]):
            with self.subTest(low=low, high=high):
                self.assertEqual(compare_semver(low, high), -1)
                self.assertEqual(compare_semver(high, low), 1)

    def test_core_fields_compare_numerically(self) -> None:
        self.assertEqual(compare_semver("1.10.0", "1.9.0"), 1)
        self.assertEqual(compare_semver("10.0.0", "9.99.99"), 1)
        self.assertEqual(compare_semver("1.0.10", "1.0.9"), 1)

    def test_numeric_identifiers_before_alphanumeric(self) -> None:
        self.assertEqual(compare_semver("1.0.0-999", "1.0.0-a"), -1)
        self.assertEqual(compare_semver("1.0.0-1", "1.0.0-0a"), -1)

    def test_alphanumeric_identifiers_use_ascii_order(self) -> None:
        self.assertEqual(compare_semver("1.0.0-Beta", "1.0.0-alpha"), -1)
        self.assertEqual(compare_semver("1.0.0--", "1.0.0-0a"), -1)

    def test_build_metadata_ignored(self) -> None:
        self.assertEqual(compare_semver("1.0.0+a", "1.0.0+b"), 0)
        self.assertEqual(compare_semver("1.0.0-rc.1+x", "1.0.0-rc.1"), 0)

    def test_accepts_semver_instances(self) -> None:
        self.assertEqual(compare_semver(parse_semver("1.0.0"), "1.0.1"), -1)

    def test_invalid_inputs_raise(self) -> None:
        with self.assertRaises(ValueError):
            compare_semver("1.0", "1.0.0")
        with self.assertRaises(TypeError):
            compare_semver("1.0.0", None)  # type: ignore[arg-type]


class TestSortSemver(unittest.TestCase):
    def test_sorts_spec_chain_from_any_order(self) -> None:
        rng = random.Random(99)
        for _ in range(20):
            shuffled = SPEC_ORDER[:]
            rng.shuffle(shuffled)
            with self.subTest(shuffled=shuffled):
                self.assertEqual(sort_semver(shuffled), SPEC_ORDER)

    def test_reverse(self) -> None:
        self.assertEqual(sort_semver(SPEC_ORDER, reverse=True), SPEC_ORDER[::-1])

    def test_reverse_is_keyword_only(self) -> None:
        with self.assertRaises(TypeError):
            sort_semver(SPEC_ORDER, True)  # type: ignore[misc]

    def test_empty_and_generator_input(self) -> None:
        self.assertEqual(sort_semver([]), [])
        self.assertEqual(sort_semver(v for v in ("2.0.0", "1.0.0")), ["1.0.0", "2.0.0"])

    def test_duplicates_are_kept(self) -> None:
        self.assertEqual(sort_semver(["1.0.0", "0.1.0", "1.0.0"]), ["0.1.0", "1.0.0", "1.0.0"])

    def test_build_metadata_tie_break_is_deterministic(self) -> None:
        items = ["1.0.0+b", "1.0.0", "1.0.0+a.2", "1.0.0+a", "1.0.0-rc+z"]
        expected = ["1.0.0-rc+z", "1.0.0", "1.0.0+a", "1.0.0+a.2", "1.0.0+b"]
        self.assertEqual(sort_semver(items), expected)
        self.assertEqual(sort_semver(items[::-1]), expected)

    def test_malformed_record_raises(self) -> None:
        with self.assertRaises(ValueError):
            sort_semver(["1.0.0", "1.0", "2.0.0"])
        with self.assertRaises(TypeError):
            sort_semver(["1.0.0", None])  # type: ignore[list-item]


if __name__ == "__main__":
    unittest.main()
