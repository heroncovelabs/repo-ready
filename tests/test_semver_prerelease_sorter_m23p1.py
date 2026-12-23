import unittest

from repo_ready.semver_prerelease_sorter_m23p1 import (
    InvalidVersionError,
    SemVer,
    compare_semver,
    parse_semver,
    sort_semvers,
)


class TestParse(unittest.TestCase):
    def test_full(self) -> None:
        v = parse_semver("1.2.3-alpha.1+build.5")
        self.assertEqual(v, SemVer(1, 2, 3, ("alpha", "1"), ("build", "5")))
        self.assertEqual(str(v), "1.2.3-alpha.1+build.5")

    def test_plain(self) -> None:
        self.assertEqual(parse_semver("0.0.0"), SemVer(0, 0, 0))

    def test_hyphen_in_ids(self) -> None:
        self.assertEqual(parse_semver("1.0.0-a-b.0-1+x-y").prerelease, ("a-b", "0-1"))

    def test_invalid(self) -> None:
        for bad in ["", "1", "1.2", "1.2.3.4", "01.2.3", "1.02.3", "1.2.03",
                    "v1.2.3", " 1.2.3", "1.2.3 ", "1.2.3\n", "1.2.3-", "1.2.3+",
                    "1.2.3-01", "1.2.3-a..b", "1.2.3-a.", "1.2.3+a..b",
                    "1.2.3-é", "1.2.3-a_b", "-1.2.3"]:
            with self.subTest(bad=bad):
                with self.assertRaises(InvalidVersionError):
                    parse_semver(bad)

    def test_non_string(self) -> None:
        with self.assertRaises(InvalidVersionError):
            parse_semver(None)  # type: ignore[arg-type]


class TestSort(unittest.TestCase):
    def test_spec_example(self) -> None:
        expected = ["1.0.0-alpha", "1.0.0-alpha.1", "1.0.0-alpha.beta",
                    "1.0.0-beta", "1.0.0-beta.2", "1.0.0-beta.11",
                    "1.0.0-rc.1", "1.0.0"]
        self.assertEqual(sort_semvers(reversed(expected)), expected)
        self.assertEqual(sort_semvers(expected[::-1], reverse=True), expected[::-1])

    def test_numeric_not_lexical(self) -> None:
        self.assertEqual(sort_semvers(["1.10.0", "1.2.0", "1.2.10", "1.2.9"]),
                         ["1.2.0", "1.2.9", "1.2.10", "1.10.0"])

    def test_numeric_below_alnum(self) -> None:
        self.assertEqual(sort_semvers(["1.0.0-a", "1.0.0-9"]), ["1.0.0-9", "1.0.0-a"])

    def test_build_ignored_and_deterministic(self) -> None:
        self.assertEqual(compare_semver("1.0.0+a", "1.0.0+b"), 0)
        self.assertEqual(sort_semvers(["1.0.0+b", "1.0.0+a"]), ["1.0.0+a", "1.0.0+b"])
        self.assertEqual(sort_semvers(["1.0.0+a", "1.0.0+b"]), ["1.0.0+a", "1.0.0+b"])

    def test_empty_and_error(self) -> None:
        self.assertEqual(sort_semvers([]), [])
        with self.assertRaises(InvalidVersionError):
            sort_semvers(["1.0.0", "bad"])

    def test_accepts_semver_objects(self) -> None:
        self.assertEqual(sort_semvers([SemVer(2, 0, 0), "1.0.0"]), ["1.0.0", "2.0.0"])


class TestCompare(unittest.TestCase):
    def test_compare(self) -> None:
        self.assertEqual(compare_semver("1.0.0-rc.1", "1.0.0"), -1)
        self.assertEqual(compare_semver("1.0.1", "1.0.0"), 1)
        self.assertEqual(compare_semver("1.0.0-a", "1.0.0-a"), 0)
        self.assertEqual(compare_semver("1.0.0-a", "1.0.0-a.1"), -1)

    def test_compare_invalid(self) -> None:
        with self.assertRaises(InvalidVersionError):
            compare_semver("x", "1.0.0")


if __name__ == "__main__":
    unittest.main()
