import unittest

from repo_ready.semver_prerelease_sorter_a23p1_d23m2_045 import (
    SemVer,
    SemVerError,
    compare_semver,
    parse_semver,
    sort_versions,
)


class TestParse(unittest.TestCase):
    def test_full(self) -> None:
        v = parse_semver("1.2.3-alpha.1+build.5")
        self.assertEqual(v, SemVer(1, 2, 3, ("alpha", "1"), ("build", "5")))
        self.assertEqual(str(v), "1.2.3-alpha.1+build.5")

    def test_plain(self) -> None:
        self.assertEqual(parse_semver("0.0.0"), SemVer(0, 0, 0))

    def test_hyphen_in_ident(self) -> None:
        self.assertEqual(parse_semver("1.0.0-a-b.0-1").prerelease, ("a-b", "0-1"))

    def test_invalid(self) -> None:
        for bad in ["", "1", "1.2", "1.2.3.4", "01.2.3", "1.02.3", "1.2.03",
                    "1.2.3-", "1.2.3+", "1.2.3-01", "1.2.3-a..b", "v1.2.3",
                    "1.2.3-a_b", " 1.2.3", "1.2.3\n", "1.2.3-a+b+c"]:
            with self.subTest(bad=bad):
                with self.assertRaises(SemVerError):
                    parse_semver(bad)

    def test_non_string(self) -> None:
        with self.assertRaises(SemVerError):
            parse_semver(None)  # type: ignore[arg-type]


class TestSort(unittest.TestCase):
    def test_spec_example(self) -> None:
        expected = ["1.0.0-alpha", "1.0.0-alpha.1", "1.0.0-alpha.beta",
                    "1.0.0-beta", "1.0.0-beta.2", "1.0.0-beta.11",
                    "1.0.0-rc.1", "1.0.0"]
        self.assertEqual(sort_versions(reversed(expected)), expected)

    def test_core_numeric(self) -> None:
        self.assertEqual(sort_versions(["1.10.0", "1.2.0", "2.0.0", "1.2.10", "1.2.9"]),
                         ["1.2.0", "1.2.9", "1.2.10", "1.10.0", "2.0.0"])

    def test_numeric_before_alnum(self) -> None:
        self.assertEqual(sort_versions(["1.0.0-a", "1.0.0-1"]), ["1.0.0-1", "1.0.0-a"])

    def test_build_ignored_deterministic(self) -> None:
        self.assertEqual(compare_semver("1.0.0+a", "1.0.0+b"), 0)
        self.assertEqual(sort_versions(["1.0.0+b", "1.0.0+a"]), ["1.0.0+a", "1.0.0+b"])
        self.assertEqual(sort_versions(["1.0.0+a", "1.0.0+b"]), ["1.0.0+a", "1.0.0+b"])

    def test_reverse_and_empty(self) -> None:
        self.assertEqual(sort_versions(["1.0.0", "2.0.0"], reverse=True), ["2.0.0", "1.0.0"])
        self.assertEqual(sort_versions([]), [])

    def test_invalid_raises(self) -> None:
        with self.assertRaises(SemVerError):
            sort_versions(["1.0.0", "bad"])

    def test_compare(self) -> None:
        self.assertEqual(compare_semver("1.0.0-rc.1", "1.0.0"), -1)
        self.assertEqual(compare_semver("1.0.1", "1.0.0"), 1)
        self.assertEqual(compare_semver(parse_semver("1.0.0"), "1.0.0"), 0)
        self.assertEqual(compare_semver("1.0.0-alpha", "1.0.0-alpha.1"), -1)


if __name__ == "__main__":
    unittest.main()
