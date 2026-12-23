import json
import unittest

from repo_ready.lockfile_reconciler_l23_c01 import (
    DriftEntry,
    DriftReport,
    LockedPin,
    LockfileParseError,
    diff_lockfiles,
    drift_from_resolution,
    parse_lockfile,
    reconcile_lockfiles,
    render_json,
    render_markdown,
)
from repo_ready.semver_solver_l23_c01 import (
    InvalidSpecifier,
    InvalidVersion,
    ResolutionConflict,
    ResolutionError,
    Specifier,
    SpecifierSet,
    Version,
    normalize_name,
    parse_requirement,
    resolve,
)


def ok(spec: str, version: str) -> bool:
    return SpecifierSet.parse(spec).contains(version, prereleases=True)


class TestVersion(unittest.TestCase):
    def test_parse_and_normalise(self) -> None:
        self.assertEqual(str(Version.parse("1.0-ALPHA.1")), "1.0a1")
        self.assertEqual(str(Version.parse("v2!1.0r2")), "2!1.0.post2")
        self.assertEqual(str(Version.parse("1.0-3")), "1.0.post3")
        self.assertEqual(str(Version.parse("1.0.preview2.dev1")), "1.0rc2.dev1")
        self.assertEqual(str(Version.parse("1.0+Ubuntu-1")), "1.0+ubuntu.1")

    def test_invalid(self) -> None:
        for text in ("", "abc", "1.0.", "1..0", "1.0+"):
            with self.assertRaises(InvalidVersion, msg=text):
                Version.parse(text)

    def test_ordering(self) -> None:
        ordered = [
            "1.0.dev0", "1.0a1.dev1", "1.0a1", "1.0a2", "1.0b1", "1.0rc1", "1.0",
            "1.0+local", "1.0.post1.dev0", "1.0.post1", "1.1", "1!0.1",
        ]
        parsed = [Version.parse(v) for v in ordered]
        self.assertEqual(sorted(reversed(parsed)), parsed)
        for a, b in zip(parsed, parsed[1:]):
            self.assertLess(a, b, (str(a), str(b)))

    def test_trailing_zeros_are_equal(self) -> None:
        self.assertEqual(Version.parse("1.0"), Version.parse("1.0.0"))
        self.assertEqual(hash(Version.parse("1.0")), hash(Version.parse("1")))

    def test_flags(self) -> None:
        self.assertTrue(Version.parse("1.0rc1").is_prerelease)
        self.assertTrue(Version.parse("1.0.dev1").is_prerelease)
        self.assertFalse(Version.parse("1.0.post1").is_prerelease)
        self.assertTrue(Version.parse("1.0.post1").is_postrelease)


class TestSpecifiers(unittest.TestCase):
    def test_basic_operators(self) -> None:
        self.assertTrue(ok("==1.0", "1.0.0"))
        self.assertFalse(ok("==1.0", "1.0.1"))
        self.assertTrue(ok("!=1.0", "1.1"))
        self.assertFalse(ok("!=1.0", "1.0"))
        self.assertTrue(ok(">=1.0", "1.0"))
        self.assertFalse(ok(">=1.0", "0.9"))
        self.assertTrue(ok("<=1.0", "1.0"))
        self.assertFalse(ok("<=1.0", "1.0.1"))
        self.assertTrue(ok(">1.0", "1.1"))
        self.assertFalse(ok(">1.0", "1.0"))
        self.assertTrue(ok("<2", "1.9"))
        self.assertFalse(ok("<2", "2.0"))
        self.assertTrue(ok("===1.0+abc", "1.0+ABC"))
        self.assertFalse(ok("===1.0", "1.0.0"))

    def test_compatible_release(self) -> None:
        self.assertTrue(ok("~=1.4.2", "1.4.2"))
        self.assertTrue(ok("~=1.4.2", "1.4.9"))
        self.assertFalse(ok("~=1.4.2", "1.5.0"))
        self.assertFalse(ok("~=1.4.2", "1.4.1"))
        self.assertTrue(ok("~=1.4", "1.9"))
        self.assertFalse(ok("~=1.4", "2.0"))
        self.assertTrue(ok("~=1.4.5.0", "1.4.5.7"))
        self.assertFalse(ok("~=1.4.5.0", "1.4.6"))
        self.assertTrue(ok("~=2!1.4", "2!1.5"))
        self.assertFalse(ok("~=2!1.4", "1.5"))
        self.assertTrue(ok("~=1.4.2", "1.4.3+local"))
        with self.assertRaises(InvalidSpecifier):
            Specifier.parse("~=1")

    def test_compatible_release_prereleases(self) -> None:
        self.assertFalse(SpecifierSet.parse("~=1.4").contains("1.5rc1"))
        self.assertTrue(SpecifierSet.parse("~=1.4rc1").contains("1.4rc2"))
        self.assertTrue(SpecifierSet.parse("~=1.4").contains("1.5rc1", prereleases=True))

    def test_wildcards(self) -> None:
        self.assertTrue(ok("==1.1.*", "1.1"))
        self.assertTrue(ok("==1.1.*", "1.1.5.post1"))
        self.assertFalse(ok("==1.1.*", "1.10"))
        self.assertTrue(ok("!=1.1.*", "1.2"))
        self.assertFalse(ok("!=1.1.*", "1.1.3"))
        with self.assertRaises(InvalidSpecifier):
            Specifier.parse(">=1.*")

    def test_exclusive_ordering_rules(self) -> None:
        self.assertFalse(ok("<2.0", "2.0rc1"))
        self.assertTrue(ok("<2.0rc2", "2.0rc1"))
        self.assertTrue(ok("<2.0", "1.9rc1"))
        self.assertFalse(ok(">1.0", "1.0.post1"))
        self.assertTrue(ok(">1.0.post1", "1.0.post2"))
        self.assertFalse(ok(">1.0", "1.0+local"))

    def test_local_versions(self) -> None:
        self.assertTrue(ok("==1.0", "1.0+local"))
        self.assertFalse(ok("==1.0+a", "1.0+b"))
        self.assertTrue(ok(">=1.0", "1.0+local"))
        with self.assertRaises(InvalidSpecifier):
            Specifier.parse(">=1.0+local")

    def test_specifier_set(self) -> None:
        spec = SpecifierSet.parse(">=1.0, <2, !=1.5")
        self.assertEqual(str(spec), ">=1.0,<2,!=1.5")
        self.assertIn("1.4", spec)
        self.assertNotIn("1.5", spec)
        self.assertNotIn("2.0", spec)
        self.assertTrue(SpecifierSet.parse("").contains("9"))
        self.assertFalse(SpecifierSet.parse("").contains("9a1"))
        with self.assertRaises(InvalidSpecifier):
            SpecifierSet.parse(">=1.0,,<2")
        with self.assertRaises(InvalidSpecifier):
            SpecifierSet.parse("=>1.0")

    def test_parse_requirement(self) -> None:
        name, spec = parse_requirement("Foo_Bar[extra] (>=1.0,<2) ; python_version > '3'")
        self.assertEqual(name, "foo-bar")
        self.assertEqual(str(spec), ">=1.0,<2")
        self.assertEqual(normalize_name("Zope.Interface"), "zope-interface")
        with self.assertRaises(InvalidSpecifier):
            parse_requirement(">=1.0")


class TestResolver(unittest.TestCase):
    def test_highest_compatible_transitive(self) -> None:
        index = {
            "app": {"1.0": {"lib": ">=1.0", "util": "~=2.1"}},
            "lib": {"1.0": {}, "1.2": {"util": "<2.3"}, "2.0rc1": {}},
            "util": {"2.0": {}, "2.1": {}, "2.2.5": {}, "2.3": {}, "3.0": {}},
        }
        result = resolve(["app"], index)
        self.assertEqual(dict(result.pins), {"app": "1.0", "lib": "1.2", "util": "2.2.5"})
        self.assertEqual(result["Util"], "2.2.5")

    def test_mapping_requirements_and_prereleases(self) -> None:
        index = {"lib": {"1.0": {}, "2.0rc1": {}}}
        self.assertEqual(resolve({"lib": ""}, index).pins, {"lib": "1.0"})
        self.assertEqual(resolve({"lib": ""}, index, prereleases=True).pins, {"lib": "2.0rc1"})
        self.assertEqual(resolve({"lib": ">=2.0rc1"}, index).pins, {"lib": "2.0rc1"})

    def test_diamond_backtracking(self) -> None:
        # B 2.0 wants D>=2 but C only works with D<2: the solver must back off B.
        index = {
            "a": {"1.0": {"b": ">=1", "c": ">=1"}},
            "b": {"1.0": {"d": "<2"}, "2.0": {"d": ">=2"}},
            "c": {"1.0": {"d": "<2"}},
            "d": {"1.0": {}, "1.5": {}, "2.0": {}},
        }
        self.assertEqual(resolve(["a"], index).pins, {"a": "1.0", "b": "1.0", "c": "1.0", "d": "1.5"})

    def test_deep_backtracking_after_pin(self) -> None:
        # x 2.0 pins z 2.0 first; y's only version needs z<2, forcing x back to 1.0.
        index = {
            "x": {"1.0": {"z": "<2"}, "2.0": {"z": "==2.0"}},
            "y": {"1.0": {"w": ">=1"}},
            "w": {"1.0": {"z": "<2"}},
            "z": {"1.0": {}, "2.0": {}},
        }
        self.assertEqual(resolve(["x", "y"], index).pins, {"w": "1.0", "x": "1.0", "y": "1.0", "z": "1.0"})

    def test_diamond_conflict_explained(self) -> None:
        index = {
            "a": {"1.0": {"b": "", "c": ""}},
            "b": {"1.0": {"d": ">=2"}},
            "c": {"1.0": {"d": "<2"}},
            "d": {"1.0": {}, "2.0": {}},
        }
        with self.assertRaises(ResolutionConflict) as ctx:
            resolve(["a"], index)
        conflict = ctx.exception
        self.assertEqual(conflict.package, "d")
        self.assertEqual(set(conflict.constraints), {("b==1.0", ">=2"), ("c==1.0", "<2")})
        message = str(conflict)
        self.assertIn("cannot resolve d", message)
        self.assertIn("b==1.0 requires d>=2", message)
        self.assertIn("c==1.0 requires d<2", message)
        self.assertIn("available versions: 2.0, 1.0", message)

    def test_root_conflict_and_missing_package(self) -> None:
        index = {"lib": {"1.0": {}}}
        with self.assertRaises(ResolutionConflict) as ctx:
            resolve(["lib>=2"], index)
        self.assertIn("<root> requires lib>=2", str(ctx.exception))
        with self.assertRaises(ResolutionConflict) as ctx:
            resolve(["ghost"], index)
        self.assertEqual(ctx.exception.package, "ghost")
        self.assertIn("no versions in the index", str(ctx.exception))
        self.assertIn("available versions: none", str(ctx.exception))

    def test_attempt_budget(self) -> None:
        index = {"a": {"1.0": {"b": ">=1"}, "2.0": {"b": ">=1"}}, "b": {"1.0": {"c": ""}}}
        with self.assertRaises(ResolutionError):
            resolve(["a"], index, max_attempts=1)

    def test_deterministic(self) -> None:
        index = {"p": {"1.0": {"q": ""}}, "q": {"1.0": {}, "1.1": {}}}
        first = resolve(["p"], index)
        self.assertEqual(first, resolve(["p"], index))
        self.assertEqual(list(first.pins), ["p", "q"])


BASELINE = """\
# generated
--index-url https://example.invalid/simple
alpha==1.0 \\
    --hash=sha256:aaaa \\
    --hash=sha256:bbbb
beta==2.0 --hash=sha256:cccc
Gamma_Pkg==3.0  # inline comment
delta==1.0 ; python_version >= "3.8"
legacy===weird-build
"""

CURRENT = """\
alpha==1.0 --hash=sha256:aaaa --hash=sha256:dddd
beta==2.1 --hash=sha256:eeee
gamma-pkg==2.9
epsilon==0.1 --hash=SHA256:FFFF
legacy===other-build
"""


class TestLockfileParsing(unittest.TestCase):
    def test_parse(self) -> None:
        pins = parse_lockfile(BASELINE)
        self.assertEqual(sorted(pins), ["alpha", "beta", "delta", "gamma-pkg", "legacy"])
        self.assertEqual(pins["alpha"], LockedPin("alpha", "1.0", frozenset({"sha256:aaaa", "sha256:bbbb"})))
        self.assertEqual(pins["gamma-pkg"].version, "3.0")
        self.assertEqual(pins["delta"].hashes, frozenset())
        self.assertEqual(parse_lockfile(CURRENT)["epsilon"].hashes, frozenset({"sha256:ffff"}))

    def test_rejects_ranges_and_duplicates(self) -> None:
        with self.assertRaises(LockfileParseError) as ctx:
            parse_lockfile("ok==1\nbad>=1.0\n")
        self.assertEqual(ctx.exception.line_number, 2)
        with self.assertRaises(LockfileParseError):
            parse_lockfile("a==1\nA==2\n")

    def test_repository_lockfile_parses(self) -> None:
        text = "pytest==9.1.1 --hash=sha256:37a86b45\npackaging==26.3 --hash=sha256:d7193f7c\n"
        self.assertEqual(sorted(parse_lockfile(text)), ["packaging", "pytest"])


class TestDrift(unittest.TestCase):
    def setUp(self) -> None:
        self.report = reconcile_lockfiles(BASELINE, CURRENT)

    def test_classification(self) -> None:
        kinds = {entry.name: entry.kind for entry in self.report.entries}
        self.assertEqual(kinds, {
            "alpha": "hash-mismatch",
            "beta": "upgraded",
            "delta": "removed",
            "epsilon": "added",
            "gamma-pkg": "downgraded",
            "legacy": "changed",
        })
        self.assertEqual([e.name for e in self.report.entries], sorted(kinds))
        self.assertTrue(self.report.has_drift)

    def test_hash_mismatch_details(self) -> None:
        (entry,) = self.report.by_kind("hash-mismatch")
        self.assertEqual(entry.added_hashes, ("sha256:dddd",))
        self.assertEqual(entry.removed_hashes, ("sha256:bbbb",))
        self.assertEqual(entry.baseline_version, entry.current_version)

    def test_hashes_only_compared_when_both_sides_have_them(self) -> None:
        old = {"a": LockedPin("a", "1.0", frozenset({"sha256:aa"}))}
        new = {"a": LockedPin("a", "1.0")}
        self.assertFalse(diff_lockfiles(old, new).has_drift)
        self.assertEqual(diff_lockfiles(old, new).unchanged, ("a",))

    def test_equivalent_versions_unchanged(self) -> None:
        report = diff_lockfiles({"a": LockedPin("a", "1.0")}, {"a": LockedPin("a", "1.0.0")})
        self.assertFalse(report.has_drift)

    def test_version_change_wins_over_hash_change(self) -> None:
        old = {"a": LockedPin("a", "1.0", frozenset({"sha256:aa"}))}
        new = {"a": LockedPin("a", "1.1", frozenset({"sha256:bb"}))}
        self.assertEqual(diff_lockfiles(old, new).entries[0].kind, "upgraded")

    def test_drift_from_resolution(self) -> None:
        index = {"app": {"1.0": {"lib": "~=1.2"}}, "lib": {"1.2": {}, "1.3": {}}}
        resolution = resolve(["app"], index)
        locked = parse_lockfile("app==1.0 --hash=sha256:aa\nlib==1.2 --hash=sha256:bb\nold==0.1\n")
        report = drift_from_resolution(locked, resolution.pins)
        self.assertEqual(
            [(e.name, e.kind) for e in report.entries], [("lib", "upgraded"), ("old", "removed")]
        )
        self.assertEqual(report.unchanged, ("app",))

    def test_unknown_kind(self) -> None:
        with self.assertRaises(ValueError):
            self.report.by_kind("bogus")


class TestRendering(unittest.TestCase):
    def setUp(self) -> None:
        self.report = reconcile_lockfiles(BASELINE, CURRENT)

    def test_json(self) -> None:
        text = render_json(self.report)
        self.assertEqual(text, render_json(reconcile_lockfiles(BASELINE, CURRENT)))
        self.assertTrue(text.endswith("}\n"))
        data = json.loads(text)
        self.assertEqual([e["name"] for e in data["entries"]],
                         ["alpha", "beta", "delta", "epsilon", "gamma-pkg", "legacy"])
        self.assertEqual(data["summary"], {
            "added": 1, "removed": 1, "upgraded": 1, "downgraded": 1, "changed": 1, "hash-mismatch": 1,
        })
        self.assertEqual(data["entries"][2], {
            "name": "delta", "kind": "removed", "baseline_version": "1.0", "current_version": None,
            "added_hashes": [], "removed_hashes": [],
        })
        self.assertEqual(list(data), sorted(data))
        self.assertTrue(data["has_drift"])

    def test_markdown(self) -> None:
        expected = "\n".join([
            "# Lockfile drift report",
            "",
            "Drift detected: 1 added, 1 removed, 1 upgraded, 1 downgraded, 1 changed, 1 hash-mismatch.",
            "",
            "| Package | Change | Baseline | Current |",
            "| --- | --- | --- | --- |",
            "| alpha | hash-mismatch | 1.0 | 1.0 |",
            "| beta | upgraded | 2.0 | 2.1 |",
            "| delta | removed | 1.0 | - |",
            "| epsilon | added | - | 0.1 |",
            "| gamma-pkg | downgraded | 3.0 | 2.9 |",
            "| legacy | changed | weird-build | other-build |",
            "",
            "## Hash mismatches",
            "",
            "- `alpha`",
            "  - added `sha256:dddd`",
            "  - removed `sha256:bbbb`",
            "",
            "Unchanged packages: 0",
            "",
        ])
        self.assertEqual(render_markdown(self.report), expected)

    def test_markdown_no_drift(self) -> None:
        report = DriftReport(unchanged=("a", "b"))
        self.assertEqual(
            render_markdown(report), "# Lockfile drift report\n\nNo drift detected.\n\nUnchanged packages: 2\n"
        )

    def test_entry_order_is_input_independent(self) -> None:
        a = {"z": LockedPin("z", "1"), "a": LockedPin("a", "1")}
        b = {"a": LockedPin("a", "2"), "z": LockedPin("z", "0.5")}
        report = diff_lockfiles(a, b)
        self.assertEqual(report.entries, (DriftEntry("a", "upgraded", "1", "2"),
                                          DriftEntry("z", "downgraded", "1", "0.5")))
        self.assertEqual(render_json(report), render_json(diff_lockfiles(dict(reversed(a.items())), b)))


if __name__ == "__main__":
    unittest.main()
