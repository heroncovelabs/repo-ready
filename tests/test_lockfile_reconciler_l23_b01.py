import json
import unittest

from repo_ready.lockfile_reconciler_l23_b01 import (
    DriftReport,
    LockedPin,
    LockfileParseError,
    detect_drift,
    parse_lockfile,
    render_json,
    render_markdown,
)
from repo_ready.semver_solver_l23_b01 import (
    InvalidSpecifier,
    InvalidVersion,
    ResolutionError,
    Specifier,
    SpecifierSet,
    Version,
    parse_requirement,
    resolve,
)

HASH_A = "sha256:" + "a" * 64
HASH_B = "sha256:" + "b" * 64


def satisfies(spec: str, version: str) -> bool:
    return SpecifierSet.parse(spec).contains(version)


class TestVersion(unittest.TestCase):
    def test_parse_normalises_spelling_variants(self) -> None:
        self.assertEqual(str(Version.parse("v1.0-Alpha.1")), "1.0a1")
        self.assertEqual(str(Version.parse("1.0-1")), "1.0.post1")
        self.assertEqual(str(Version.parse("2!1.0c2.post.dev3+Ubuntu-1")), "2!1.0rc2.post0.dev3+ubuntu.1")

    def test_invalid_version_raises(self) -> None:
        for text in ("", "abc", "1.0+", "1..0"):
            with self.subTest(text=text), self.assertRaises(InvalidVersion):
                Version.parse(text)

    def test_trailing_zeros_are_equal(self) -> None:
        self.assertEqual(Version.parse("1.0"), Version.parse("1.0.0"))
        self.assertEqual(hash(Version.parse("1.0")), hash(Version.parse("1")))

    def test_pep440_ordering(self) -> None:
        ordered = [
            "1.0.dev0",
            "1.0a1.dev1",
            "1.0a1",
            "1.0b2",
            "1.0rc1",
            "1.0",
            "1.0+local.1",
            "1.0.post1.dev0",
            "1.0.post1",
            "1.1",
            "1.10",
            "1!0.1",
        ]
        versions = [Version.parse(text) for text in ordered]
        self.assertEqual(sorted(reversed(versions)), versions)

    def test_prerelease_flag(self) -> None:
        self.assertTrue(Version.parse("1.0rc1").is_prerelease)
        self.assertTrue(Version.parse("1.0.dev1").is_prerelease)
        self.assertFalse(Version.parse("1.0.post1").is_prerelease)


class TestSpecifier(unittest.TestCase):
    def test_comparison_operators(self) -> None:
        cases = [
            ("==1.2", "1.2.0", True),
            ("==1.2", "1.2.1", False),
            ("!=1.2", "1.2.1", True),
            ("!=1.2", "1.2", False),
            (">=1.2", "1.2", True),
            (">=1.2", "1.1.9", False),
            ("<=1.2", "1.2", True),
            ("<=1.2", "1.2.1", False),
            (">1.2", "1.2.1", True),
            (">1.2", "1.2", False),
            ("<1.2", "1.1", True),
            ("<1.2", "1.2", False),
        ]
        for spec, version, expected in cases:
            with self.subTest(spec=spec, version=version):
                self.assertEqual(satisfies(spec, version), expected)

    def test_compatible_release_two_segments(self) -> None:
        self.assertTrue(satisfies("~=2.2", "2.2"))
        self.assertTrue(satisfies("~=2.2", "2.9.1"))
        self.assertFalse(satisfies("~=2.2", "3.0"))
        self.assertFalse(satisfies("~=2.2", "2.1"))

    def test_compatible_release_three_segments(self) -> None:
        self.assertTrue(satisfies("~=1.4.5", "1.4.5"))
        self.assertTrue(satisfies("~=1.4.5", "1.4.99"))
        self.assertFalse(satisfies("~=1.4.5", "1.5.0"))
        self.assertFalse(satisfies("~=1.4.5", "1.4.4"))

    def test_compatible_release_requires_two_segments(self) -> None:
        with self.assertRaises(InvalidSpecifier):
            Specifier.parse("~=1")

    def test_wildcards(self) -> None:
        self.assertTrue(satisfies("==1.4.*", "1.4.7"))
        self.assertFalse(satisfies("==1.4.*", "1.5"))
        self.assertTrue(satisfies("!=1.4.*", "1.5"))
        with self.assertRaises(InvalidSpecifier):
            Specifier.parse(">=1.*")

    def test_exclusive_bounds_skip_pre_and_post_of_target(self) -> None:
        self.assertFalse(satisfies(">1.7", "1.7.post1"))
        self.assertTrue(satisfies(">1.7.post1", "1.7.post2"))
        self.assertFalse(satisfies("<1.7", "1.7rc1"))
        self.assertTrue(satisfies("<1.7rc2", "1.7rc1"))

    def test_local_versions(self) -> None:
        self.assertTrue(satisfies("==1.0", "1.0+abc"))
        self.assertFalse(satisfies("==1.0+abc", "1.0+def"))
        self.assertFalse(satisfies(">1.0", "1.0+abc"))

    def test_specifier_set_is_conjunction(self) -> None:
        self.assertTrue(satisfies(">=1.0, <2, !=1.5", "1.4"))
        self.assertFalse(satisfies(">=1.0, <2, !=1.5", "1.5"))
        self.assertTrue(satisfies("", "0.0.1"))

    def test_invalid_specifier(self) -> None:
        for text in ("=>1.0", ">=", ">=abc"):
            with self.subTest(text=text), self.assertRaises(InvalidSpecifier):
                SpecifierSet.parse(text)

    def test_parse_requirement_normalises_name_and_ignores_extras_markers(self) -> None:
        name, specs = parse_requirement("Requests_Toolbelt[security] >=1.0,<2 ; python_version>'3'")
        self.assertEqual(name, "requests-toolbelt")
        self.assertEqual(str(specs), ">=1.0,<2")


class TestResolve(unittest.TestCase):
    def test_selects_highest_compatible_transitively(self) -> None:
        index = {
            "app": {"1.0": {"lib": ">=1.0"}, "2.0": {"lib": "~=1.1"}},
            "lib": {"1.0": {}, "1.1": {"util": "<3"}, "1.5": {"util": "<3"}, "2.0": {}},
            "util": {"1.0": {}, "2.9": {}, "3.0": {}},
        }
        self.assertEqual(resolve({"app": ""}, index), {"app": "2.0", "lib": "1.5", "util": "2.9"})

    def test_accepts_requirement_strings_and_normalises_names(self) -> None:
        index = {"My_Pkg": {"1.0": {}, "1.2": {}}}
        self.assertEqual(resolve(["my.pkg<1.2"], index), {"my-pkg": "1.0"})

    def test_diamond_conflict_backtracks_to_older_version(self) -> None:
        # The newest b needs d>=2 while c pins d<2, so b must fall back to 1.0.
        index = {
            "a": {"1.0": {"b": ">=1.0", "c": ">=1.0"}},
            "b": {"1.0": {"d": ">=1.0"}, "2.0": {"d": ">=2.0"}},
            "c": {"1.0": {"d": "<2.0"}},
            "d": {"1.0": {}, "1.5": {}, "2.0": {}},
        }
        self.assertEqual(resolve({"a": ""}, index), {"a": "1.0", "b": "1.0", "c": "1.0", "d": "1.5"})

    def test_backtracks_over_already_pinned_package(self) -> None:
        # x is pinned first (fewest candidates); y 2.0 then clashes with it.
        index = {
            "x": {"1.0": {}},
            "y": {"1.0": {"x": "==1.0"}, "1.5": {}, "2.0": {"x": ">=2"}},
        }
        self.assertEqual(resolve({"x": "", "y": ""}, index), {"x": "1.0", "y": "1.5"})

    def test_unsatisfiable_diamond_explains_conflict(self) -> None:
        index = {
            "a": {"1.0": {"b": "", "c": ""}},
            "b": {"1.0": {"d": ">=2"}},
            "c": {"1.0": {"d": "<2"}},
            "d": {"1.0": {}, "2.0": {}},
        }
        with self.assertRaises(ResolutionError) as ctx:
            resolve({"a": ""}, index)
        conflict = ctx.exception.conflict
        self.assertEqual(conflict.package, "d")
        self.assertEqual(conflict.constraints, (("b==1.0", ">=2"), ("c==1.0", "<2")))
        self.assertEqual(conflict.available, ("1.0", "2.0"))
        self.assertEqual(
            str(ctx.exception),
            "no version of 'd' satisfies all constraints:\n"
            "  - b==1.0 requires d>=2\n"
            "  - c==1.0 requires d<2\n"
            "  available versions: 1.0, 2.0",
        )

    def test_unknown_package_is_reported(self) -> None:
        with self.assertRaises(ResolutionError) as ctx:
            resolve({"ghost": ">=1"}, {})
        self.assertIn("<root> requires ghost>=1", str(ctx.exception))
        self.assertIn("available versions: none", str(ctx.exception))

    def test_prereleases_excluded_unless_requested(self) -> None:
        index = {"p": {"1.0": {}, "2.0b1": {}}}
        self.assertEqual(resolve({"p": ""}, index), {"p": "1.0"})
        self.assertEqual(resolve({"p": ""}, index, allow_prereleases=True), {"p": "2.0b1"})
        self.assertEqual(resolve({"p": ">=2.0b1"}, index), {"p": "2.0b1"})


BASELINE = f"""\
# generated lockfile
--index-url https://pypi.org/simple
alpha==1.0.0 \\
    --hash={HASH_A}
beta==2.0 --hash={HASH_A}
gamma==3.1  # pinned for reasons
delta==1.0 ; python_version >= "3.8"
"""

CURRENT = f"""\
Alpha==1.0 \\
    --hash={HASH_B}
beta==1.9 --hash={HASH_A}
delta==1.1
epsilon==0.1
"""


class TestParseLockfile(unittest.TestCase):
    def test_parses_pins_hashes_and_continuations(self) -> None:
        pins = parse_lockfile(BASELINE)
        self.assertEqual(list(pins), ["alpha", "beta", "gamma", "delta"])
        self.assertEqual(pins["alpha"], LockedPin("alpha", "1.0.0", (HASH_A,)))
        self.assertEqual(pins["gamma"].hashes, ())
        self.assertEqual(pins["delta"].version, "1.0")

    def test_hashes_are_sorted_and_deduplicated(self) -> None:
        pins = parse_lockfile(f"pkg==1.0 --hash={HASH_B} --hash={HASH_A} --hash={HASH_B.upper()}")
        self.assertEqual(pins["pkg"].hashes, (HASH_A, HASH_B))

    def test_rejects_unpinned_requirement(self) -> None:
        with self.assertRaises(LockfileParseError) as ctx:
            parse_lockfile("ok==1.0\nloose>=1.0\n")
        self.assertEqual(ctx.exception.line_number, 2)

    def test_rejects_duplicates_and_bad_versions(self) -> None:
        with self.assertRaises(LockfileParseError):
            parse_lockfile("a==1.0\nA==1.1\n")
        with self.assertRaises(LockfileParseError):
            parse_lockfile("a==not-a-version\n")


class TestDetectDrift(unittest.TestCase):
    def setUp(self) -> None:
        self.report = detect_drift(parse_lockfile(BASELINE), parse_lockfile(CURRENT))

    def test_classifies_every_kind(self) -> None:
        kinds = {entry.name: entry.kind for entry in self.report.entries}
        self.assertEqual(
            kinds,
            {
                "alpha": "hash-mismatch",
                "beta": "downgraded",
                "delta": "upgraded",
                "epsilon": "added",
                "gamma": "removed",
            },
        )

    def test_entries_sorted_by_name(self) -> None:
        names = [entry.name for entry in self.report.entries]
        self.assertEqual(names, sorted(names))

    def test_hash_mismatch_detected_for_equal_version(self) -> None:
        (entry,) = self.report.of_kind("hash-mismatch")
        self.assertEqual(entry.baseline.hashes, (HASH_A,))
        self.assertEqual(entry.current.hashes, (HASH_B,))

    def test_identical_locks_have_no_drift(self) -> None:
        pins = parse_lockfile(BASELINE)
        self.assertFalse(detect_drift(pins, pins).has_drift)

    def test_summary_counts(self) -> None:
        self.assertEqual(
            self.report.summary(),
            {"added": 1, "removed": 1, "upgraded": 1, "downgraded": 1, "hash-mismatch": 1},
        )


class TestRendering(unittest.TestCase):
    def setUp(self) -> None:
        self.report = detect_drift(parse_lockfile(BASELINE), parse_lockfile(CURRENT))

    def test_markdown(self) -> None:
        self.assertEqual(
            render_markdown(self.report),
            "# Lockfile drift report\n"
            "\n"
            "| Package | Change | Baseline | Current |\n"
            "| --- | --- | --- | --- |\n"
            "| alpha | hash-mismatch | 1.0.0 | 1.0 |\n"
            "| beta | downgraded | 2.0 | 1.9 |\n"
            "| delta | upgraded | 1.0 | 1.1 |\n"
            "| epsilon | added | - | 0.1 |\n"
            "| gamma | removed | 3.1 | - |\n"
            "\n"
            "Summary: 1 added, 1 removed, 1 upgraded, 1 downgraded, 1 hash-mismatch.\n",
        )

    def test_markdown_without_drift(self) -> None:
        self.assertEqual(render_markdown(DriftReport()), "# Lockfile drift report\n\nNo drift detected.\n")

    def test_json(self) -> None:
        payload = json.loads(render_json(self.report))
        self.assertTrue(payload["has_drift"])
        self.assertEqual([entry["name"] for entry in payload["entries"]], ["alpha", "beta", "delta", "epsilon", "gamma"])
        self.assertEqual(
            payload["entries"][0],
            {
                "name": "alpha",
                "change": "hash-mismatch",
                "baseline_version": "1.0.0",
                "current_version": "1.0",
                "baseline_hashes": [HASH_A],
                "current_hashes": [HASH_B],
            },
        )
        self.assertEqual(payload["entries"][3]["baseline_version"], None)

    def test_rendering_is_deterministic_regardless_of_input_order(self) -> None:
        baseline = parse_lockfile(BASELINE)
        current = parse_lockfile(CURRENT)
        shuffled = detect_drift(dict(reversed(baseline.items())), dict(reversed(current.items())))
        self.assertEqual(render_json(shuffled), render_json(self.report))
        self.assertEqual(render_markdown(shuffled), render_markdown(self.report))
        self.assertEqual(render_json(self.report), render_json(self.report))


if __name__ == "__main__":
    unittest.main()
