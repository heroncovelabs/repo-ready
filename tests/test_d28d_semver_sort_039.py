import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28d_semver_sort_039 import (
    SemVer,
    SemVerError,
    compare_semver,
    parse_semver,
    sort_semver,
)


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

    def test_hyphens_inside_identifiers(self) -> None:
        version = parse_semver("1.0.0-x-y-z.--+b-c")
        self.assertEqual(version.prerelease, ("x-y-z", "--"))
        self.assertEqual(version.build, ("b-c",))

    def test_zero_and_large_boundary_values(self) -> None:
        self.assertEqual(parse_semver("0.0.0"), SemVer(0, 0, 0))
        big = 2**64
        self.assertEqual(parse_semver(f"{big}.0.{big}"), SemVer(big, 0, big))
        self.assertEqual(parse_semver("1.0.0-0").prerelease, ("0",))

    def test_round_trips_through_str(self) -> None:
        for text in ["0.0.0", "1.2.3-rc.1", "1.2.3+exp.sha.5114f85", "1.0.0-a.b+c.d"]:
            with self.subTest(text=text):
                self.assertEqual(str(parse_semver(text)), text)

    def test_is_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            parse_semver("1.2.3").major = 2  # type: ignore[misc]

    def test_rejects_non_string(self) -> None:
        for value in [None, 1, 1.0, b"1.0.0", ["1.0.0"]]:
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    parse_semver(value)  # type: ignore[arg-type]

    def test_rejects_malformed_strings(self) -> None:
        malformed = [
            "",
            " 1.0.0",
            "1.0.0 ",
            "1.0.0\n",
            "1.0.0-rc\n",
            "v1.0.0",
            "1",
            "1.0",
            "1.0.0.0",
            "1..0",
            "01.0.0",
            "1.01.0",
            "1.0.01",
            "-1.0.0",
            "1.a.0",
            "1.0.0-",
            "1.0.0+",
            "1.0.0-+build",
            "1.0.0-alpha..1",
            "1.0.0-alpha.",
            "1.0.0-.alpha",
            "1.0.0+build..1",
            "1.0.0-01",
            "1.0.0-alpha.007",
            "1.0.0-al_pha",
            "1.0.0+bu!ld",
            "1.0.0+a+b",
            "1.0.0-é",
            "１.0.0",
        ]
        for text in malformed:
            with self.subTest(text=text):
                with self.assertRaises(SemVerError):
                    parse_semver(text)

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(SemVerError, ValueError))


class TestCompareSemver(unittest.TestCase):
    def test_spec_precedence_chain(self) -> None:
        chain = [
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
        for lower, higher in zip(chain, chain[1:]):
            with self.subTest(lower=lower, higher=higher):
                self.assertEqual(compare_semver(lower, higher), -1)
                self.assertEqual(compare_semver(higher, lower), 1)

    def test_numeric_components_compare_numerically(self) -> None:
        self.assertEqual(compare_semver("1.10.0", "1.9.0"), 1)
        self.assertEqual(compare_semver("1.0.0-10", "1.0.0-9"), 1)

    def test_numeric_identifier_below_alphanumeric(self) -> None:
        self.assertEqual(compare_semver("1.0.0-999", "1.0.0-a"), -1)

    def test_alphanumeric_identifiers_compare_ascii(self) -> None:
        self.assertEqual(compare_semver("1.0.0-Beta", "1.0.0-alpha"), -1)

    def test_build_metadata_ignored(self) -> None:
        self.assertEqual(compare_semver("1.0.0+a", "1.0.0+b"), 0)
        self.assertEqual(compare_semver("1.0.0-rc.1+x", "1.0.0-rc.1"), 0)

    def test_accepts_parsed_versions(self) -> None:
        self.assertEqual(compare_semver(SemVer(1, 0, 0), "1.0.0"), 0)

    def test_rejects_invalid_operands(self) -> None:
        with self.assertRaises(SemVerError):
            compare_semver("1.0", "1.0.0")
        with self.assertRaises(TypeError):
            compare_semver("1.0.0", 1)  # type: ignore[arg-type]


class TestSortSemver(unittest.TestCase):
    def test_empty_input(self) -> None:
        self.assertEqual(sort_semver([]), [])

    def test_sorts_ascending_and_reverse(self) -> None:
        texts = ["1.0.0", "1.0.0-rc.1", "0.9.0", "1.0.0-alpha", "1.0.0-beta.11"]
        expected = ["0.9.0", "1.0.0-alpha", "1.0.0-beta.11", "1.0.0-rc.1", "1.0.0"]
        self.assertEqual([str(v) for v in sort_semver(texts)], expected)
        self.assertEqual(
            [str(v) for v in sort_semver(texts, reverse=True)], expected[::-1]
        )

    def test_accepts_generators_and_parsed_versions(self) -> None:
        result = sort_semver(v for v in [SemVer(2, 0, 0), "1.0.0"])
        self.assertEqual(result, [SemVer(1, 0, 0), SemVer(2, 0, 0)])

    def test_order_independent_of_input_order(self) -> None:
        texts = ["1.0.0+b", "1.0.0", "1.0.0+a", "1.0.0-rc+z", "1.0.0-rc"]
        expected = ["1.0.0-rc", "1.0.0-rc+z", "1.0.0", "1.0.0+a", "1.0.0+b"]
        self.assertEqual([str(v) for v in sort_semver(texts)], expected)
        self.assertEqual([str(v) for v in sort_semver(texts[::-1])], expected)

    def test_keeps_duplicates(self) -> None:
        self.assertEqual(
            sort_semver(["1.0.0", "1.0.0"]), [SemVer(1, 0, 0), SemVer(1, 0, 0)]
        )

    def test_malformed_item_reports_index(self) -> None:
        with self.assertRaisesRegex(SemVerError, r"^item 1: "):
            sort_semver(["1.0.0", "1.0", "2.0.0"])
        with self.assertRaisesRegex(TypeError, r"^item 0: "):
            sort_semver([None])  # type: ignore[list-item]

    def test_rejects_bare_string(self) -> None:
        with self.assertRaises(TypeError):
            sort_semver("1.0.0")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
