import unittest

from repo_ready.semver_range_matcher import (
    SemverError,
    filter_versions,
    max_satisfying,
    parse_range,
    parse_version,
    satisfies,
    sort_versions,
)


class TestParse(unittest.TestCase):
    def test_basic(self) -> None:
        v = parse_version("1.2.3-alpha.1+b.5")
        self.assertEqual((v.major, v.minor, v.patch), (1, 2, 3))
        self.assertEqual(v.prerelease, ("alpha", "1"))
        self.assertEqual(str(v), "1.2.3-alpha.1+b.5")

    def test_invalid(self) -> None:
        for bad in ["", "1.2", "v1.2.3", "01.2.3", "1.2.3.4", "1.2.3-", "1.2.3-01", " 1.2.3", "a.b.c", "1.2.3-a..b"]:
            with self.assertRaises(SemverError, msg=bad):
                parse_version(bad)
        with self.assertRaises(SemverError):
            parse_version(None)

    def test_invalid_range(self) -> None:
        for bad in ["", " ^1.2.3", "^1.2", ">1.2.3", "^^1.2.3", "~", "1.x", "=>1.2.3"]:
            with self.assertRaises(SemverError, msg=bad):
                parse_range(bad)
        with self.assertRaises(SemverError):
            parse_range(5)


class TestOrdering(unittest.TestCase):
    def test_prerelease_order(self) -> None:
        order = ["1.0.0-alpha", "1.0.0-alpha.1", "1.0.0-alpha.beta", "1.0.0-beta", "1.0.0-beta.2", "1.0.0-beta.11", "1.0.0-rc.1", "1.0.0"]
        self.assertEqual([str(v) for v in sort_versions(reversed(order))], order)

    def test_numeric_not_lexical(self) -> None:
        self.assertEqual([str(v) for v in sort_versions(["1.10.0", "1.2.0"])], ["1.2.0", "1.10.0"])

    def test_reverse_and_deterministic(self) -> None:
        a = sort_versions(["1.0.0+b", "1.0.0+a"])
        b = sort_versions(["1.0.0+a", "1.0.0+b"])
        self.assertEqual(a, b)
        self.assertEqual(str(sort_versions(["1.0.0", "2.0.0"], reverse=True)[0]), "2.0.0")


class TestRanges(unittest.TestCase):
    def test_caret(self) -> None:
        self.assertTrue(satisfies("1.2.3", "^1.2.3"))
        self.assertTrue(satisfies("1.9.9", "^1.2.3"))
        self.assertFalse(satisfies("2.0.0", "^1.2.3"))
        self.assertFalse(satisfies("1.2.2", "^1.2.3"))
        self.assertTrue(satisfies("0.2.9", "^0.2.3"))
        self.assertFalse(satisfies("0.3.0", "^0.2.3"))
        self.assertTrue(satisfies("0.0.3", "^0.0.3"))
        self.assertFalse(satisfies("0.0.4", "^0.0.3"))

    def test_tilde(self) -> None:
        self.assertTrue(satisfies("1.2.9", "~1.2.3"))
        self.assertFalse(satisfies("1.3.0", "~1.2.3"))
        self.assertFalse(satisfies("1.2.2", "~1.2.3"))

    def test_bounds_and_exact(self) -> None:
        self.assertTrue(satisfies("1.2.3", ">=1.2.3"))
        self.assertFalse(satisfies("1.2.2", ">=1.2.3"))
        self.assertTrue(satisfies("1.2.3", "<=1.2.3"))
        self.assertFalse(satisfies("1.2.4", "<=1.2.3"))
        self.assertTrue(satisfies("1.2.3", "1.2.3"))
        self.assertTrue(satisfies("1.2.3+x", "=1.2.3"))
        self.assertFalse(satisfies("1.2.4", "1.2.3"))

    def test_prerelease(self) -> None:
        self.assertFalse(satisfies("1.3.0-rc.1", "^1.2.3"))
        self.assertTrue(satisfies("1.3.0-rc.1", "^1.2.3", include_prerelease=True))
        self.assertFalse(satisfies("2.0.0-rc.1", "^1.2.3", include_prerelease=True))
        self.assertTrue(satisfies("1.0.0-rc.1", "1.0.0-rc.1", include_prerelease=True))

    def test_filter_and_max(self) -> None:
        vs = ["2.0.0", "1.4.0", "1.2.3", "1.5.0-beta", "1.3.0", "bad"[:0] or "1.2.0"]
        self.assertEqual([str(v) for v in filter_versions(vs, "^1.2.3")], ["1.2.3", "1.3.0", "1.4.0"])
        self.assertEqual(str(max_satisfying(vs, "^1.2.3")), "1.4.0")
        self.assertEqual(str(max_satisfying(vs, "^1.2.3", True)), "1.5.0-beta")
        self.assertIsNone(max_satisfying(vs, "^9.0.0"))

    def test_invalid_inputs_raise(self) -> None:
        with self.assertRaises(SemverError):
            filter_versions(["1.0.0", "oops"], "^1.0.0")
        with self.assertRaises(SemverError):
            satisfies("1.0.0", "latest")


if __name__ == "__main__":
    unittest.main()
