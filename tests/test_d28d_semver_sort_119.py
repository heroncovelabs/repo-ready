import unittest

from repo_ready.d28d_semver_sort_119 import (
    SemVer,
    compare_semver,
    parse_semver,
    sort_semvers,
)

# Ordered list taken verbatim from the SemVer 2.0.0 specification (section 11).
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
    def test_core_only(self) -> None:
        v = parse_semver("1.2.3")
        self.assertEqual((v.major, v.minor, v.patch), (1, 2, 3))
        self.assertEqual(v.prerelease, ())
        self.assertEqual(v.build, ())
        self.assertFalse(v.is_prerelease)
        self.assertEqual(str(v), "1.2.3")

    def test_prerelease_and_build(self) -> None:
        v = parse_semver("1.0.0-alpha.1+exp.sha.5114f85")
        self.assertEqual(v.prerelease, ("alpha", "1"))
        self.assertEqual(v.build, ("exp", "sha", "5114f85"))
        self.assertTrue(v.is_prerelease)
        self.assertEqual(str(v), "1.0.0-alpha.1+exp.sha.5114f85")

    def test_build_without_prerelease(self) -> None:
        v = parse_semver("2.0.0+20130313144700")
        self.assertEqual(v.prerelease, ())
        self.assertEqual(v.build, ("20130313144700",))

    def test_zero_and_large_boundaries(self) -> None:
        v = parse_semver("0.0.0")
        self.assertEqual((v.major, v.minor, v.patch), (0, 0, 0))
        big = parse_semver("18446744073709551616.0.0")
        self.assertEqual(big.major, 2**64)

    def test_zero_prerelease_identifier_allowed(self) -> None:
        self.assertEqual(parse_semver("1.0.0-0").prerelease, ("0",))

    def test_hyphen_inside_identifiers(self) -> None:
        self.assertEqual(parse_semver("1.0.0-x-y.z-1").prerelease, ("x-y", "z-1"))
        self.assertEqual(parse_semver("1.0.0+-.a-b").build, ("-", "a-b"))

    def test_leading_zero_in_build_is_allowed(self) -> None:
        self.assertEqual(parse_semver("1.0.0+001").build, ("001",))

    def test_malformed_strings_raise(self) -> None:
        bad = [
            "",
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
            "1.2.-3",
            "1.2.3-",
            "1.2.3+",
            "1.2.3-01",
            "1.2.3-alpha..1",
            "1.2.3-.alpha",
            "1.2.3+build..1",
            "1.2.3+build+meta",
            "1.2.3-alpha_beta",
            "1.2.3+bu ild",
            "1.2.x",
            "1.2.3-αlpha",
        ]
        for text in bad:
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_semver(text)

    def test_non_str_raises_type_error(self) -> None:
        for bad in (None, 123, b"1.2.3", ["1.2.3"], SemVer(1, 2, 3)):
            with self.subTest(value=bad), self.assertRaises(TypeError):
                parse_semver(bad)  # type: ignore[arg-type]

    def test_round_trip(self) -> None:
        for text in ("0.0.1", "1.2.3-rc.1", "1.2.3+b.2", "1.2.3-a.b+c.d"):
            with self.subTest(text=text):
                self.assertEqual(str(parse_semver(text)), text)


class TestSemVerDataclass(unittest.TestCase):
    def test_is_frozen(self) -> None:
        v = SemVer(1, 0, 0)
        with self.assertRaises(AttributeError):
            v.major = 2  # type: ignore[misc]

    def test_direct_construction_validates(self) -> None:
        bad_cases = [
            (dict(major=-1, minor=0, patch=0), ValueError),
            (dict(major=True, minor=0, patch=0), TypeError),
            (dict(major="1", minor=0, patch=0), TypeError),
            (dict(major=1, minor=0, patch=0, prerelease=["a"]), TypeError),
            (dict(major=1, minor=0, patch=0, prerelease=("",)), ValueError),
            (dict(major=1, minor=0, patch=0, prerelease=("01",)), ValueError),
            (dict(major=1, minor=0, patch=0, prerelease=(1,)), TypeError),
            (dict(major=1, minor=0, patch=0, build=("a b",)), ValueError),
            (dict(major=1, minor=0, patch=0, build=("",)), ValueError),
        ]
        for kwargs, exc in bad_cases:
            with self.subTest(kwargs=kwargs), self.assertRaises(exc):
                SemVer(**kwargs)  # type: ignore[arg-type]

    def test_repr_is_stable(self) -> None:
        self.assertEqual(
            repr(parse_semver("1.2.3-rc.1+b")),
            "SemVer(major=1, minor=2, patch=3, prerelease=('rc', '1'), build=('b',))",
        )


class TestComparison(unittest.TestCase):
    def test_spec_precedence_chain(self) -> None:
        versions = [parse_semver(s) for s in SPEC_ORDER]
        for lower, higher in zip(versions, versions[1:]):
            with self.subTest(lower=str(lower), higher=str(higher)):
                self.assertEqual(compare_semver(lower, higher), -1)
                self.assertEqual(compare_semver(higher, lower), 1)
                self.assertTrue(lower < higher)
                self.assertTrue(higher > lower)
                self.assertTrue(lower <= higher)
                self.assertTrue(higher >= lower)

    def test_numeric_components_compare_as_integers(self) -> None:
        self.assertEqual(compare_semver(parse_semver("1.10.0"), parse_semver("1.9.0")), 1)
        self.assertEqual(compare_semver(parse_semver("2.0.0"), parse_semver("10.0.0")), -1)
        self.assertEqual(compare_semver(parse_semver("1.0.10"), parse_semver("1.0.9")), 1)

    def test_numeric_prerelease_ids_compare_as_integers(self) -> None:
        self.assertEqual(
            compare_semver(parse_semver("1.0.0-2"), parse_semver("1.0.0-10")), -1
        )

    def test_numeric_prerelease_sorts_before_alphanumeric(self) -> None:
        self.assertEqual(
            compare_semver(parse_semver("1.0.0-99"), parse_semver("1.0.0-a")), -1
        )

    def test_shorter_prerelease_list_is_lower(self) -> None:
        self.assertEqual(
            compare_semver(parse_semver("1.0.0-a"), parse_semver("1.0.0-a.0")), -1
        )

    def test_alphanumeric_prerelease_ascii_order(self) -> None:
        self.assertEqual(
            compare_semver(parse_semver("1.0.0-Z"), parse_semver("1.0.0-a")), -1
        )
        self.assertEqual(
            compare_semver(parse_semver("1.0.0-alpha2"), parse_semver("1.0.0-alpha10")), 1
        )

    def test_build_metadata_ignored_for_precedence(self) -> None:
        a = parse_semver("1.0.0+build.1")
        b = parse_semver("1.0.0+build.2")
        self.assertEqual(compare_semver(a, b), 0)
        self.assertEqual(a, b)
        self.assertEqual(hash(a), hash(b))
        self.assertFalse(a < b)
        self.assertTrue(a <= b)
        self.assertTrue(a >= b)

    def test_equal_versions(self) -> None:
        self.assertEqual(compare_semver(parse_semver("1.0.0-rc.1"), parse_semver("1.0.0-rc.1")), 0)

    def test_equality_with_other_types(self) -> None:
        self.assertNotEqual(parse_semver("1.0.0"), "1.0.0")
        self.assertFalse(parse_semver("1.0.0") == None)  # noqa: E711
        with self.assertRaises(TypeError):
            parse_semver("1.0.0") < "1.0.1"  # type: ignore[operator]

    def test_compare_rejects_non_semver(self) -> None:
        v = parse_semver("1.0.0")
        with self.assertRaises(TypeError):
            compare_semver(v, "1.0.0")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            compare_semver("1.0.0", v)  # type: ignore[arg-type]

    def test_usable_in_sets_and_dicts(self) -> None:
        a = parse_semver("1.0.0+x")
        b = parse_semver("1.0.0+y")
        self.assertEqual(len({a, b}), 1)
        self.assertEqual({a: "first"}[b], "first")


class TestSortSemvers(unittest.TestCase):
    def test_spec_order_from_shuffled_input(self) -> None:
        shuffled = [SPEC_ORDER[i] for i in (5, 0, 7, 3, 1, 6, 2, 4)]
        self.assertEqual([str(v) for v in sort_semvers(shuffled)], SPEC_ORDER)

    def test_accepts_mixed_semver_and_str(self) -> None:
        result = sort_semvers(["2.0.0", parse_semver("1.0.0"), "1.0.0-rc.1"])
        self.assertEqual([str(v) for v in result], ["1.0.0-rc.1", "1.0.0", "2.0.0"])

    def test_empty_input(self) -> None:
        self.assertEqual(sort_semvers([]), [])
        self.assertEqual(sort_semvers(()), [])
        self.assertEqual(sort_semvers(iter([])), [])

    def test_generator_input(self) -> None:
        result = sort_semvers(s for s in ("1.1.0", "1.0.0"))
        self.assertEqual([str(v) for v in result], ["1.0.0", "1.1.0"])

    def test_single_item(self) -> None:
        self.assertEqual([str(v) for v in sort_semvers(["0.0.0-x"])], ["0.0.0-x"])

    def test_deterministic_tie_break_on_build(self) -> None:
        forward = sort_semvers(["1.0.0+b", "1.0.0+a", "1.0.0"])
        backward = sort_semvers(["1.0.0", "1.0.0+a", "1.0.0+b"])
        self.assertEqual([str(v) for v in forward], ["1.0.0", "1.0.0+a", "1.0.0+b"])
        self.assertEqual([str(v) for v in forward], [str(v) for v in backward])

    def test_input_not_mutated(self) -> None:
        items = ["2.0.0", "1.0.0"]
        sort_semvers(items)
        self.assertEqual(items, ["2.0.0", "1.0.0"])

    def test_single_string_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            sort_semvers("1.0.0")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            sort_semvers(b"1.0.0")  # type: ignore[arg-type]

    def test_malformed_entry_fails_whole_sort(self) -> None:
        with self.assertRaises(ValueError):
            sort_semvers(["1.0.0", "v2.0.0"])

    def test_non_string_entry_rejected(self) -> None:
        for bad in (None, 1, 1.0, ("1", 0, 0)):
            with self.subTest(value=bad), self.assertRaises(TypeError):
                sort_semvers(["1.0.0", bad])  # type: ignore[list-item]

    def test_none_input_rejected(self) -> None:
        with self.assertRaises(TypeError):
            sort_semvers(None)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
