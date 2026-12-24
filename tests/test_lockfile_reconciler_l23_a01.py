import json
import unittest

from repo_ready.lockfile_reconciler_l23_a01 import (
    DriftReport,
    LockfileParseError,
    compare_lockfiles,
    detect_drift,
    parse_lockfile,
    render_json,
    render_markdown,
)
from repo_ready.semver_solver_l23_a01 import (
    InvalidSpecifier,
    InvalidVersion,
    ResolutionConflict,
    SpecifierSet,
    parse_version,
    resolve,
)

HASH_A = "sha256:" + "a1" * 32
HASH_B = "sha256:" + "b2" * 32
HASH_C = "sha256:" + "c3" * 32


def satisfies(spec: str, version: str) -> bool:
    return SpecifierSet.parse(spec).contains(parse_version(version))


class TestVersionParsing(unittest.TestCase):
    def test_normalised_spellings(self) -> None:
        cases = {
            "1.0": "1.0",
            "v1.2.3": "1.2.3",
            "1!2.0": "1!2.0",
            "1.0alpha1": "1.0a1",
            "1.0-beta.2": "1.0b2",
            "1.0c3": "1.0rc3",
            "1.0-1": "1.0.post1",
            "1.0.rev2": "1.0.post2",
            "1.0-dev": "1.0.dev0",
            "1.0+Ubuntu-1": "1.0+ubuntu.1",
        }
        for raw, canonical in cases.items():
            with self.subTest(raw=raw):
                self.assertEqual(str(parse_version(raw)), canonical)

    def test_invalid_version_raises(self) -> None:
        for raw in ("", "abc", "1.0-foo", "1..0"):
            with self.subTest(raw=raw), self.assertRaises(InvalidVersion):
                parse_version(raw)

    def test_pep440_ordering(self) -> None:
        ordered = [
            "1.0.dev0",
            "1.0a1.dev1",
            "1.0a1",
            "1.0b1",
            "1.0rc1",
            "1.0",
            "1.0+local.1",
            "1.0.post1.dev0",
            "1.0.post1",
            "1.1",
            "1!0.1",
        ]
        versions = [parse_version(v) for v in ordered]
        self.assertEqual(sorted(reversed(versions)), versions)

    def test_trailing_zeros_are_equal(self) -> None:
        self.assertEqual(parse_version("1.0"), parse_version("1.0.0"))
        self.assertEqual(hash(parse_version("1.0")), hash(parse_version("1.0.0")))


class TestSpecifiers(unittest.TestCase):
    def test_comparison_operators(self) -> None:
        self.assertTrue(satisfies("==1.4", "1.4.0"))
        self.assertFalse(satisfies("==1.4", "1.4.1"))
        self.assertTrue(satisfies("!=1.4", "1.5"))
        self.assertFalse(satisfies("!=1.4", "1.4"))
        self.assertTrue(satisfies(">=1.4", "1.4"))
        self.assertTrue(satisfies("<=1.4", "1.4"))
        self.assertFalse(satisfies(">1.4", "1.4"))
        self.assertFalse(satisfies("<1.4", "1.4"))
        self.assertTrue(satisfies(">=1.0,<2.0,!=1.5", "1.9"))
        self.assertFalse(satisfies(">=1.0,<2.0,!=1.5", "1.5"))

    def test_compatible_release_three_segments(self) -> None:
        self.assertTrue(satisfies("~=1.4.2", "1.4.2"))
        self.assertTrue(satisfies("~=1.4.2", "1.4.9"))
        self.assertFalse(satisfies("~=1.4.2", "1.4.1"))
        self.assertFalse(satisfies("~=1.4.2", "1.5.0"))

    def test_compatible_release_two_segments(self) -> None:
        self.assertTrue(satisfies("~=2.2", "2.2"))
        self.assertTrue(satisfies("~=2.2", "2.9.1"))
        self.assertFalse(satisfies("~=2.2", "3.0"))
        self.assertFalse(satisfies("~=2.2", "2.1"))

    def test_compatible_release_requires_two_segments(self) -> None:
        with self.assertRaises(InvalidSpecifier):
            SpecifierSet.parse("~=1")

    def test_wildcard_and_local_versions(self) -> None:
        self.assertTrue(satisfies("==1.4.*", "1.4.7"))
        self.assertFalse(satisfies("==1.4.*", "1.5"))
        self.assertTrue(satisfies("!=1.4.*", "1.5"))
        self.assertTrue(satisfies("==1.4", "1.4+cpu"))
        self.assertFalse(satisfies("==1.4+gpu", "1.4+cpu"))

    def test_prerelease_policy(self) -> None:
        self.assertFalse(satisfies(">=1.0", "2.0rc1"))
        self.assertTrue(satisfies(">=2.0rc1", "2.0rc2"))
        self.assertFalse(satisfies("<2.0", "2.0rc1"))
        self.assertFalse(satisfies(">1.0", "1.0.post1"))
        self.assertTrue(satisfies(">1.0.post1", "1.0.post2"))

    def test_invalid_specifiers(self) -> None:
        for text in ("1.0", "=>1.0", ">=1.*", "==abc"):
            with self.subTest(text=text), self.assertRaises(InvalidSpecifier):
                SpecifierSet.parse(text)


class TestResolver(unittest.TestCase):
    def test_selects_highest_compatible_transitively(self) -> None:
        index = {
            "app": {"1.0": {"lib": "~=2.1"}, "2.0": {"lib": ">=3"}},
            "lib": {"2.0": {}, "2.1": {"util": ">=1"}, "2.5": {"util": ">=1"}, "3.0": {}},
            "util": {"1.0": {}, "1.2": {}, "2.0b1": {}},
        }
        result = resolve({"app": "<2"}, index)
        self.assertEqual(result.as_strings(), {"app": "1.0", "lib": "2.5", "util": "1.2"})

    def test_diamond_conflict_backtracks(self) -> None:
        # a 2.0 wants shared>=2 but b only works with shared<2, so a must drop to 1.0.
        index = {
            "a": {"1.0": {"shared": "<2"}, "2.0": {"shared": ">=2"}},
            "b": {"1.0": {"shared": "<2"}},
            "shared": {"1.0": {}, "1.5": {}, "2.0": {}},
        }
        result = resolve({"a": "", "b": ""}, index)
        self.assertEqual(result.as_strings(), {"a": "1.0", "b": "1.0", "shared": "1.5"})

    def test_backtracks_when_dependency_contradicts_existing_pin(self) -> None:
        index = {
            "a": {"1.0": {}, "2.0": {}},
            "b": {"1.0": {"a": "<2"}, "2.0": {"a": "<1"}},
        }
        # a 2.0 is pinned first, but every b rejects it, so a is lowered to 1.0.
        result = resolve({"a": "", "b": ""}, index)
        self.assertEqual(result.as_strings(), {"a": "1.0", "b": "1.0"})

    def test_names_are_normalised(self) -> None:
        index = {"Foo_Bar": {"1.0": {"BAZ.qux": ">=1"}}, "baz-qux": {"1.0": {}}}
        self.assertEqual(resolve({"foo-bar": ""}, index).as_strings(), {"baz-qux": "1.0", "foo-bar": "1.0"})

    def test_unsatisfiable_diamond_explains_conflict(self) -> None:
        index = {
            "a": {"2.0": {"shared": ">=2"}},
            "b": {"1.0": {"shared": "<2"}},
            "shared": {"1.0": {}, "2.0": {}},
        }
        with self.assertRaises(ResolutionConflict) as ctx:
            resolve({"a": ">=2", "b": ""}, index)
        error = ctx.exception
        self.assertEqual(error.package, "shared")
        message = str(error)
        self.assertIn("cannot resolve 'shared'", message)
        self.assertIn(">=2 (required by a==2.0)", message)
        self.assertIn("<2 (required by b==1.0)", message)
        self.assertIn("available: 2.0, 1.0", message)

    def test_missing_package_is_reported(self) -> None:
        with self.assertRaises(ResolutionConflict) as ctx:
            resolve({"ghost": ">=1"}, {})
        self.assertIn("required by <root>", str(ctx.exception))
        self.assertIn("not in index", str(ctx.exception))


BASELINE = f"""\
# generated lockfile
--index-url https://pypi.org/simple
alpha==1.0 --hash={HASH_A}
Beta_Pkg==2.0.0 \\
    --hash={HASH_B} \\
    --hash={HASH_A}
gamma==3.1 ; python_version >= "3.11"
delta==0.9 --hash={HASH_C}
removed-pkg==1.0
"""

CURRENT = f"""\
alpha==1.0.0 --hash={HASH_A}
beta-pkg==2.0 --hash={HASH_A} --hash={HASH_C}
gamma==3.0
delta==1.0 --hash={HASH_A}
new-pkg[extra]==0.1
"""


class TestLockfileParsing(unittest.TestCase):
    def test_parses_pins_hashes_continuations_and_markers(self) -> None:
        pins = parse_lockfile(BASELINE)
        self.assertEqual(sorted(pins), ["alpha", "beta-pkg", "delta", "gamma", "removed-pkg"])
        self.assertEqual(pins["beta-pkg"].hashes, (HASH_A, HASH_B))
        self.assertEqual(str(pins["gamma"].version), "3.1")
        self.assertEqual(pins["removed-pkg"].hashes, ())

    def test_rejects_unpinned_lines(self) -> None:
        with self.assertRaisesRegex(LockfileParseError, "line 2"):
            parse_lockfile("alpha==1.0\nbeta>=2\n")

    def test_rejects_duplicates_and_bad_versions(self) -> None:
        with self.assertRaisesRegex(LockfileParseError, "duplicate"):
            parse_lockfile("Alpha==1.0\nalpha==1.1\n")
        with self.assertRaisesRegex(LockfileParseError, "invalid version"):
            parse_lockfile("alpha==not-a-version\n")

    def test_repository_lockfile_parses(self) -> None:
        with open("requirements.lock", encoding="utf-8") as handle:
            pins = parse_lockfile(handle.read())
        self.assertIn("pytest", pins)
        self.assertEqual(len(pins["pytest"].hashes), 1)


class TestDriftDetection(unittest.TestCase):
    def setUp(self) -> None:
        self.report = compare_lockfiles(BASELINE, CURRENT)

    def test_classifies_every_kind(self) -> None:
        kinds = {entry.name: entry.kind for entry in self.report.entries}
        self.assertEqual(
            kinds,
            {
                "beta-pkg": "hash_mismatch",
                "delta": "upgraded",
                "gamma": "downgraded",
                "new-pkg": "added",
                "removed-pkg": "removed",
            },
        )

    def test_entries_sorted_by_name(self) -> None:
        names = [entry.name for entry in self.report.entries]
        self.assertEqual(names, sorted(names))

    def test_equal_versions_with_same_hashes_are_not_drift(self) -> None:
        self.assertNotIn("alpha", [entry.name for entry in self.report.entries])

    def test_hash_order_does_not_matter(self) -> None:
        report = compare_lockfiles(
            f"pkg==1.0 --hash={HASH_A} --hash={HASH_B}\n",
            f"pkg==1.0 --hash={HASH_B} --hash={HASH_A}\n",
        )
        self.assertFalse(report.has_drift)

    def test_added_or_dropped_hash_is_mismatch(self) -> None:
        report = compare_lockfiles("pkg==1.0\n", f"pkg==1.0 --hash={HASH_A}\n")
        self.assertEqual([entry.kind for entry in report.entries], ["hash_mismatch"])

    def test_counts(self) -> None:
        self.assertEqual(
            self.report.counts(),
            {"added": 1, "removed": 1, "upgraded": 1, "downgraded": 1, "hash_mismatch": 1},
        )

    def test_identical_lockfiles(self) -> None:
        pins = parse_lockfile(BASELINE)
        self.assertEqual(detect_drift(pins, pins), DriftReport())


class TestReportRendering(unittest.TestCase):
    def setUp(self) -> None:
        self.report = compare_lockfiles(BASELINE, CURRENT)

    def test_markdown_table(self) -> None:
        markdown = render_markdown(self.report)
        lines = markdown.splitlines()
        self.assertEqual(lines[0], "# Lockfile drift report")
        self.assertEqual(lines[2], "added: 1, removed: 1, upgraded: 1, downgraded: 1, hash_mismatch: 1")
        self.assertEqual(lines[4], "| Package | Change | Baseline | Current | Detail |")
        rows = lines[6:]
        self.assertEqual(
            [row.split("|")[1].strip() for row in rows],
            ["beta-pkg", "delta", "gamma", "new-pkg", "removed-pkg"],
        )
        self.assertEqual(rows[0], f"| beta-pkg | hash_mismatch | `2.0.0` | `2.0` | missing `{HASH_B}`; new `{HASH_C}` |")
        self.assertEqual(rows[3], "| new-pkg | added | - | `0.1` |  |")
        self.assertTrue(markdown.endswith("\n"))

    def test_markdown_without_drift(self) -> None:
        self.assertEqual(render_markdown(DriftReport()), "# Lockfile drift report\n\nNo drift detected.\n")

    def test_json_structure(self) -> None:
        data = json.loads(render_json(self.report))
        self.assertTrue(data["has_drift"])
        self.assertEqual(data["summary"]["upgraded"], 1)
        self.assertEqual([entry["name"] for entry in data["entries"]], sorted(e["name"] for e in data["entries"]))
        removed = data["entries"][-1]
        self.assertEqual(
            removed,
            {
                "name": "removed-pkg",
                "kind": "removed",
                "baseline_version": "1.0",
                "current_version": None,
                "baseline_hashes": [],
                "current_hashes": [],
            },
        )

    def test_rendering_is_deterministic(self) -> None:
        shuffled = "\n".join(reversed(CURRENT.splitlines())) + "\n"
        other = compare_lockfiles(BASELINE, shuffled)
        self.assertEqual(render_json(other), render_json(self.report))
        self.assertEqual(render_markdown(other), render_markdown(self.report))


if __name__ == "__main__":
    unittest.main()
