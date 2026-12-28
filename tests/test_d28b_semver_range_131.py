import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28b_semver_range_131 import (
    SemVer,
    max_satisfying,
    parse_range,
    parse_version,
    resolve_versions,
    satisfies,
)

POOL = ["0.0.3", "0.0.4", "0.2.3", "0.2.9", "0.3.0", "1.2.2", "1.2.3", "1.2.9", "1.3.0", "1.9.9", "2.0.0"]


def names(versions: list[SemVer]) -> list[str]:
    return [str(v) for v in versions]


class TestParseVersion(unittest.TestCase):
    def test_full(self) -> None:
        v = parse_version("1.2.3-rc.1+b5")
        self.assertEqual((v.major, v.minor, v.patch), (1, 2, 3))
        self.assertEqual(v.prerelease, ("rc", "1"))
        self.assertEqual(v.build, ("b5",))
        self.assertEqual(str(v), "1.2.3-rc.1+b5")

    def test_invalid(self) -> None:
        for bad in ("", "1", "1.2", "v1.2.3", "01.2.3", "1.2.3.4", "1.2.3-", "1.2.3-01", " 1.2.3", "a.b.c", None, 3):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_version(bad)  # type: ignore[arg-type]

    def test_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            parse_version("1.0.0").major = 2  # type: ignore[misc]


class TestRanges(unittest.TestCase):
    def check(self, rng: str, expected: list[str]) -> None:
        self.assertEqual(names(resolve_versions(POOL, rng)), expected)

    def test_caret(self) -> None:
        self.check("^1.2.3", ["1.2.3", "1.2.9", "1.3.0", "1.9.9"])
        self.check("^0.2.3", ["0.2.3", "0.2.9"])
        self.check("^0.0.3", ["0.0.3"])
        self.check("^1.2", ["1.2.2", "1.2.3", "1.2.9", "1.3.0", "1.9.9"])
        self.check("^0", ["0.0.3", "0.0.4", "0.2.3", "0.2.9", "0.3.0"])

    def test_tilde(self) -> None:
        self.check("~1.2.3", ["1.2.3", "1.2.9"])
        self.check("~1.2", ["1.2.2", "1.2.3", "1.2.9"])
        self.check("~1", ["1.2.2", "1.2.3", "1.2.9", "1.3.0", "1.9.9"])

    def test_bounds_and_combination(self) -> None:
        self.check(">=1.9.9", ["1.9.9", "2.0.0"])
        self.check("<0.0.4", ["0.0.3"])
        self.check(">=1.2.3 <1.3.0", ["1.2.3", "1.2.9"])
        self.check("  >=1.2.3   <1.3.0 ", ["1.2.3", "1.2.9"])
        self.check(">=3.0.0", [])

    def test_prerelease(self) -> None:
        pool = ["1.0.0-alpha", "1.0.0-alpha.1", "1.0.0-beta", "1.0.0-2", "1.0.0", "1.0.1-rc.1"]
        self.assertEqual(names(resolve_versions(pool, "^1.0.0")), ["1.0.0"])
        self.assertEqual(
            names(resolve_versions(pool, ">=1.0.0-0 <1.0.1", include_prerelease=True)),
            ["1.0.0-2", "1.0.0-alpha", "1.0.0-alpha.1", "1.0.0-beta", "1.0.0", "1.0.1-rc.1"],
        )
        self.assertFalse(satisfies("1.0.0-rc.1", "<1.0.0"))
        self.assertTrue(satisfies("1.0.0-rc.1", "<1.0.0", include_prerelease=True))

    def test_deterministic_order_and_dedupe(self) -> None:
        a = ["1.2.9", "1.2.3", "1.3.0", "1.2.3"]
        self.assertEqual(resolve_versions(a, "^1.0.0"), resolve_versions(a[::-1], "^1.0.0"))
        self.assertEqual(names(resolve_versions(a, "^1.0.0")), ["1.2.3", "1.2.9", "1.3.0"])
        self.assertEqual(
            names(resolve_versions(["1.0.0+b", "1.0.0+a"], "^1.0.0")), ["1.0.0+a", "1.0.0+b"]
        )

    def test_empty_and_max(self) -> None:
        self.assertEqual(resolve_versions([], "^1.0.0"), [])
        self.assertIsNone(max_satisfying([], "^1.0.0"))
        self.assertIsNone(max_satisfying(POOL, ">=5.0.0"))
        self.assertEqual(str(max_satisfying(iter(POOL), "~1.2")), "1.2.9")

    def test_boundaries(self) -> None:
        self.assertTrue(satisfies("1.2.3", ">=1.2.3"))
        self.assertFalse(satisfies("1.2.3", "<1.2.3"))
        self.assertFalse(satisfies("2.0.0", "^1.2.3"))
        self.assertTrue(satisfies("1.999.999", "^1.2.3"))

    def test_range_text_normalised(self) -> None:
        r = parse_range("  ^1.2   <1.5.0 ")
        self.assertEqual(r.text, "^1.2 <1.5.0")
        self.assertEqual(len(r.comparators), 3)


class TestInvalid(unittest.TestCase):
    def test_bad_ranges(self) -> None:
        for bad in ("", "   ", "1.2.3", ">1.2.3", "<=1.2.3", "=1.2.3", "*", "^", "~", ">=", "^ 1.2.3",
                    "^1.2.x", "^1.2.3.4", "^v1.2.3", "^1.2.3 || ^2.0.0", "^1.2.3 ,", "^01.2", ">=1.2-rc", None, 5):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_range(bad)  # type: ignore[arg-type]

    def test_bad_versions_rejected_even_when_not_matching(self) -> None:
        with self.assertRaises(ValueError):
            resolve_versions(["1.0.0", "oops"], ">=5.0.0")
        with self.assertRaises(ValueError):
            resolve_versions("1.0.0", "^1.0.0")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            resolve_versions([1], "^1.0.0")  # type: ignore[list-item]


if __name__ == "__main__":
    unittest.main()
