import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28b_semver_range_141 import (
    Comparator,
    Version,
    VersionRange,
    max_satisfying,
    parse_range,
    parse_version,
    resolve_versions,
    satisfies,
)


def v(text: str) -> Version:
    return parse_version(text)


class TestParseVersion(unittest.TestCase):
    def test_happy_path(self) -> None:
        self.assertEqual(parse_version("1.2.3"), Version(1, 2, 3))
        self.assertEqual(parse_version("0.0.0"), Version(0, 0, 0))
        self.assertEqual(str(parse_version("10.20.30")), "10.20.30")

    def test_boundary_large_numbers(self) -> None:
        big = str(10**30)
        self.assertEqual(parse_version(f"{big}.0.1").major, 10**30)

    def test_malformed_rejected(self) -> None:
        for text in ("", "1", "1.2", "1.2.3.4", "01.2.3", "1.02.3", "1.2.03",
                     " 1.2.3", "1.2.3 ", "v1.2.3", "1.2.x", "1.-2.3", "1.2.3-rc1",
                     "1..3", "+1.2.3", "１.2.3"):
            with self.subTest(text=text):
                with self.assertRaises(ValueError):
                    parse_version(text)

    def test_wrong_types_rejected(self) -> None:
        for value in (None, 123, 1.2, b"1.2.3", ["1.2.3"], ("1", "2", "3"), True):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    parse_version(value)


class TestVersionDataclass(unittest.TestCase):
    def test_ordering(self) -> None:
        self.assertLess(Version(1, 9, 9), Version(2, 0, 0))
        self.assertLess(Version(1, 2, 3), Version(1, 2, 4))
        self.assertLess(Version(1, 2, 9), Version(1, 3, 0))

    def test_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            Version(1, 2, 3).major = 5  # type: ignore[misc]

    def test_rejects_bad_parts(self) -> None:
        with self.assertRaises(TypeError):
            Version("1", 2, 3)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            Version(True, 2, 3)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            Version(-1, 0, 0)


class TestParseRange(unittest.TestCase):
    def test_each_operator(self) -> None:
        self.assertEqual(parse_range("^1.2.3").comparators,
                         (Comparator("^", Version(1, 2, 3)),))
        self.assertEqual(parse_range("~1.2.3").comparators,
                         (Comparator("~", Version(1, 2, 3)),))
        self.assertEqual(parse_range(">=1.0.0").comparators,
                         (Comparator(">=", Version(1, 0, 0)),))
        self.assertEqual(parse_range("<2.0.0").comparators,
                         (Comparator("<", Version(2, 0, 0)),))

    def test_conjunction(self) -> None:
        rng = parse_range("  >=1.0.0   <2.0.0 ")
        self.assertEqual(len(rng.comparators), 2)
        self.assertEqual(rng.comparators[1].operator, "<")

    def test_empty_and_whitespace_rejected(self) -> None:
        for text in ("", "   ", "\t\n"):
            with self.subTest(text=text):
                with self.assertRaises(ValueError):
                    parse_range(text)

    def test_missing_operator_rejected(self) -> None:
        for text in ("1.2.3", "=1.2.3", ">1.2.3", "<=1.2.3", "*"):
            with self.subTest(text=text):
                with self.assertRaises(ValueError):
                    parse_range(text)

    def test_operator_without_version_rejected(self) -> None:
        for text in ("^", "^ 1.2.3", ">=", "~1.2", "^1.2.3 <"):
            with self.subTest(text=text):
                with self.assertRaises((ValueError, TypeError)):
                    parse_range(text)

    def test_wrong_types_rejected(self) -> None:
        for value in (None, 1, ["^1.2.3"], b"^1.2.3"):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    parse_range(value)


class TestDataclassValidation(unittest.TestCase):
    def test_comparator_rejects_bad_operator(self) -> None:
        with self.assertRaises(ValueError):
            Comparator("=", Version(1, 0, 0))  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            Comparator(["^"], Version(1, 0, 0))  # type: ignore[arg-type]

    def test_comparator_rejects_bad_version(self) -> None:
        with self.assertRaises(TypeError):
            Comparator("^", "1.0.0")  # type: ignore[arg-type]

    def test_range_rejects_empty_and_bad_items(self) -> None:
        with self.assertRaises(ValueError):
            VersionRange(())
        with self.assertRaises(TypeError):
            VersionRange([Comparator("^", Version(1, 0, 0))])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            VersionRange((Version(1, 0, 0),))  # type: ignore[arg-type]


class TestCaretSemantics(unittest.TestCase):
    def test_major_nonzero(self) -> None:
        rng = "^1.2.3"
        self.assertTrue(satisfies("1.2.3", rng))
        self.assertTrue(satisfies("1.9.9", rng))
        self.assertFalse(satisfies("1.2.2", rng))
        self.assertFalse(satisfies("2.0.0", rng))

    def test_minor_when_major_zero(self) -> None:
        rng = "^0.2.3"
        self.assertTrue(satisfies("0.2.3", rng))
        self.assertTrue(satisfies("0.2.99", rng))
        self.assertFalse(satisfies("0.3.0", rng))
        self.assertFalse(satisfies("0.2.2", rng))

    def test_patch_when_major_and_minor_zero(self) -> None:
        rng = "^0.0.3"
        self.assertTrue(satisfies("0.0.3", rng))
        self.assertFalse(satisfies("0.0.4", rng))
        self.assertFalse(satisfies("0.0.2", rng))
        self.assertFalse(satisfies("0.1.0", rng))

    def test_boundary_at_major_one(self) -> None:
        self.assertTrue(satisfies("1.0.0", "^1.0.0"))
        self.assertFalse(satisfies("2.0.0", "^1.0.0"))


class TestTildeSemantics(unittest.TestCase):
    def test_patch_range(self) -> None:
        rng = "~1.2.3"
        self.assertTrue(satisfies("1.2.3", rng))
        self.assertTrue(satisfies("1.2.99", rng))
        self.assertFalse(satisfies("1.2.2", rng))
        self.assertFalse(satisfies("1.3.0", rng))

    def test_zero_major(self) -> None:
        self.assertTrue(satisfies("0.0.0", "~0.0.0"))
        self.assertFalse(satisfies("0.1.0", "~0.0.0"))


class TestBoundsAndConjunction(unittest.TestCase):
    def test_lower_and_upper_bounds(self) -> None:
        rng = ">=1.0.0 <2.0.0"
        self.assertTrue(satisfies("1.0.0", rng))
        self.assertTrue(satisfies("1.99.99", rng))
        self.assertFalse(satisfies("0.9.9", rng))
        self.assertFalse(satisfies("2.0.0", rng))

    def test_zero_version_lower_bound(self) -> None:
        self.assertTrue(satisfies("0.0.0", ">=0.0.0"))
        self.assertFalse(satisfies("0.0.0", "<0.0.0"))


class TestResolveVersions(unittest.TestCase):
    def test_sorted_and_deduplicated(self) -> None:
        got = resolve_versions(["1.2.0", "1.10.0", "1.2.0", "1.9.0", "2.0.0"], "^1.0.0")
        self.assertEqual(got, (v("1.2.0"), v("1.9.0"), v("1.10.0")))

    def test_order_of_input_does_not_matter(self) -> None:
        a = resolve_versions(["1.0.0", "1.1.0", "1.2.0"], "^1.0.0")
        b = resolve_versions(["1.2.0", "1.0.0", "1.1.0"], "^1.0.0")
        self.assertEqual(a, b)

    def test_accepts_version_objects_and_strings(self) -> None:
        got = resolve_versions([Version(1, 0, 0), "1.5.0"], "<2.0.0")
        self.assertEqual(got, (v("1.0.0"), v("1.5.0")))

    def test_empty_candidates(self) -> None:
        self.assertEqual(resolve_versions([], "^1.0.0"), ())

    def test_no_matches(self) -> None:
        self.assertEqual(resolve_versions(["3.0.0"], "^1.0.0"), ())

    def test_accepts_range_object(self) -> None:
        rng = VersionRange((Comparator(">=", Version(1, 0, 0)),))
        self.assertEqual(resolve_versions(["0.9.0", "1.0.0"], rng), (v("1.0.0"),))

    def test_malformed_candidate_raises(self) -> None:
        with self.assertRaises(ValueError):
            resolve_versions(["1.0.0", "bogus"], "^1.0.0")

    def test_bad_candidate_types_raise(self) -> None:
        with self.assertRaises(TypeError):
            resolve_versions(["1.0.0", None], "^1.0.0")
        with self.assertRaises(TypeError):
            resolve_versions(["1.0.0", ["1.0.0"]], "^1.0.0")
        with self.assertRaises(TypeError):
            resolve_versions("1.0.0", "^1.0.0")
        with self.assertRaises(TypeError):
            resolve_versions(b"1.0.0", "^1.0.0")
        with self.assertRaises(TypeError):
            resolve_versions(None, "^1.0.0")  # type: ignore[arg-type]

    def test_bad_range_raises(self) -> None:
        with self.assertRaises(ValueError):
            resolve_versions(["1.0.0"], "")
        with self.assertRaises(TypeError):
            resolve_versions(["1.0.0"], None)  # type: ignore[arg-type]


class TestMaxSatisfying(unittest.TestCase):
    def test_returns_highest(self) -> None:
        self.assertEqual(max_satisfying(["1.2.0", "1.10.0", "2.0.0"], "^1.0.0"), v("1.10.0"))

    def test_none_when_no_match(self) -> None:
        self.assertIsNone(max_satisfying(["2.0.0"], "^1.0.0"))
        self.assertIsNone(max_satisfying([], "^1.0.0"))

    def test_validation_propagates(self) -> None:
        with self.assertRaises(ValueError):
            max_satisfying(["x"], "^1.0.0")


class TestSatisfiesValidation(unittest.TestCase):
    def test_bad_inputs(self) -> None:
        with self.assertRaises(TypeError):
            satisfies(None, "^1.0.0")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            satisfies("1.0", "^1.0.0")
        with self.assertRaises(ValueError):
            satisfies("1.0.0", "")
        with self.assertRaises(TypeError):
            satisfies("1.0.0", 5)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
