import json
import unittest

from repo_ready.lockfile_reconciler_l23_c01 import (
    DriftEntry,
    DriftReport,
    LockedPin,
    LockfileError,
    detect_drift,
    parse_lockfile,
    reconcile,
    render_json,
    render_markdown,
)
from repo_ready.semver_solver_l23_c01 import (
    InvalidSpecifier,
    InvalidVersion,
    ResolutionError,
    Specifier,
    SpecifierSet,
    Version,
    normalize_name,
    resolve,
)


def ok(spec: str, version: str) -> bool:
    return SpecifierSet.parse(spec).contains(version)


class TestVersion(unittest.TestCase):
    def test_pep440_ordering(self) -> None:
        ordered = [
            "1.0.dev0",
            "1.0a1.dev1",
            "1.0a1",
            "1.0a2",
            "1.0b1",
            "1.0rc1",
            "1.0",
            "1.0+local.1",
            "1.0.post1.dev0",
            "1.0.post1",
            "1.1",
            "1!0.1",
        ]
        versions = [Version(v) for v in ordered]
        self.assertEqual(sorted(reversed(versions)), versions)

    def test_trailing_zeros_are_equal(self) -> None:
        self.assertEqual(Version("1.0"), Version("1.0.0"))
        self.assertEqual(hash(Version("1.0")), hash(Version("1.0.0")))

    def test_normalisation(self) -> None:
        self.assertEqual(str(Version("1.0-ALPHA.2")), "1.0a2")
        self.assertEqual(str(Version("v2.0-1")), "2.0.post1")
        self.assertEqual(str(Version("1.0c1")), "1.0rc1")
        self.assertEqual(str(Version("1!2.0.dev")), "1!2.0.dev0")
        self.assertEqual(str(Version("1.0+Ubuntu-1")), "1.0+ubuntu.1")

    def test_numeric_not_lexicographic(self) -> None:
        self.assertLess(Version("1.9"), Version("1.10"))

    def test_invalid(self) -> None:
        for bad in ("", "abc", "1.0.x", "1..0"):
            with self.assertRaises(InvalidVersion):
                Version(bad)

    def test_prerelease_flag(self) -> None:
        self.assertTrue(Version("1.0rc1").is_prerelease)
        self.assertTrue(Version("1.0.dev3").is_prerelease)
        self.assertFalse(Version("1.0.post1").is_prerelease)


class TestSpecifiers(unittest.TestCase):
    def test_comparison_operators(self) -> None:
        self.assertTrue(ok("==1.2", "1.2.0"))
        self.assertFalse(ok("==1.2", "1.2.1"))
        self.assertTrue(ok("!=1.2", "1.3"))
        self.assertFalse(ok("!=1.2", "1.2.0"))
        self.assertTrue(ok(">=1.2", "1.2"))
        self.assertFalse(ok(">=1.2", "1.1.9"))
        self.assertTrue(ok("<=1.2", "1.2"))
        self.assertFalse(ok("<=1.2", "1.2.1"))
        self.assertTrue(ok(">1.2", "1.2.1"))
        self.assertFalse(ok(">1.2", "1.2"))
        self.assertTrue(ok("<1.2", "1.1"))
        self.assertFalse(ok("<1.2", "1.2"))

    def test_conjunction(self) -> None:
        self.assertTrue(ok(">=1.0, <2.0, !=1.5", "1.4"))
        self.assertFalse(ok(">=1.0, <2.0, !=1.5", "1.5"))
        self.assertFalse(ok(">=1.0, <2.0, !=1.5", "2.0"))

    def test_compatible_release_two_segments(self) -> None:
        self.assertTrue(ok("~=2.2", "2.2"))
        self.assertTrue(ok("~=2.2", "2.9.3"))
        self.assertFalse(ok("~=2.2", "3.0"))
        self.assertFalse(ok("~=2.2", "2.1"))

    def test_compatible_release_three_segments(self) -> None:
        self.assertTrue(ok("~=1.4.5", "1.4.5"))
        self.assertTrue(ok("~=1.4.5", "1.4.99"))
        self.assertFalse(ok("~=1.4.5", "1.5.0"))
        self.assertFalse(ok("~=1.4.5", "1.4.4"))

    def test_compatible_release_with_post_and_epoch(self) -> None:
        self.assertTrue(ok("~=1.4.5.post2", "1.4.6"))
        self.assertFalse(ok("~=1.4.5.post2", "1.4.5"))
        self.assertFalse(ok("~=1.4", "1!1.5"))

    def test_compatible_release_requires_two_segments(self) -> None:
        with self.assertRaises(InvalidSpecifier):
            Specifier.parse("~=1")

    def test_prefix_match(self) -> None:
        self.assertTrue(ok("==1.4.*", "1.4.7"))
        self.assertTrue(ok("==1.4.*", "1.4"))
        self.assertFalse(ok("==1.4.*", "1.5"))
        self.assertTrue(ok("!=1.4.*", "1.5"))
        self.assertFalse(ok("!=1.4.*", "1.4.2"))
        with self.assertRaises(InvalidSpecifier):
            Specifier.parse(">=1.4.*")

    def test_prereleases_excluded_by_default(self) -> None:
        self.assertFalse(ok(">=1.0", "2.0a1"))
        self.assertTrue(ok(">=1.0rc1", "2.0a1"))
        self.assertTrue(SpecifierSet.parse(">=1.0", prereleases=True).contains("2.0a1"))

    def test_exclusive_bounds_special_cases(self) -> None:
        self.assertFalse(SpecifierSet.parse("<2.0", prereleases=True).contains("2.0rc1"))
        self.assertTrue(ok("<2.0rc2", "2.0rc1"))
        self.assertFalse(ok(">1.0", "1.0.post1"))
        self.assertTrue(ok(">1.0.post1", "1.0.post2"))

    def test_local_versions(self) -> None:
        self.assertTrue(ok("==1.0", "1.0+abc"))
        self.assertFalse(ok("==1.0+abc", "1.0+def"))
        self.assertTrue(ok("<=1.0", "1.0+abc"))

    def test_empty_and_marker(self) -> None:
        self.assertTrue(ok("", "3.1"))
        self.assertTrue(ok('>=1 ; python_version > "3"', "1.1"))

    def test_invalid_clause(self) -> None:
        for bad in ("=>1.0", ">=", "1.0", ">=1.0,,"):
            with self.assertRaises(InvalidSpecifier):
                SpecifierSet.parse(bad)

    def test_filter_is_descending(self) -> None:
        got = SpecifierSet.parse("~=1.2").filter(["1.1", "1.3", "1.2", "2.0", "1.10"])
        self.assertEqual([str(v) for v in got], ["1.10", "1.3", "1.2"])


class TestResolve(unittest.TestCase):
    def test_highest_compatible_transitive(self) -> None:
        index = {
            "app": {"1.0": {"lib": ">=1.0"}, "2.0": {"lib": ">=2.0", "util": "~=1.1"}},
            "lib": {"1.0": {}, "2.0": {}, "2.5": {}, "3.0a1": {}},
            "util": {"1.0": {}, "1.1": {}, "1.9": {}, "2.0": {}},
        }
        result = resolve({"app": ""}, index)
        self.assertEqual(result.as_dict(), {"app": "2.0", "lib": "2.5", "util": "1.9"})
        self.assertEqual(result.edges["app"], ("lib", "util"))

    def test_diamond_conflict_backtracks(self) -> None:
        # Highest a (2.0) needs shared>=2 while b needs shared<2:
        # the solver must fall back to a 1.0, which accepts shared 1.x.
        index = {
            "a": {"1.0": {"shared": ">=1.0,<2"}, "2.0": {"shared": ">=2.0"}},
            "b": {"1.0": {"shared": "<2.0"}},
            "shared": {"1.0": {}, "1.5": {}, "2.0": {}, "2.1": {}},
        }
        result = resolve({"a": "", "b": ""}, index)
        self.assertEqual(result.as_dict(), {"a": "1.0", "b": "1.0", "shared": "1.5"})
        self.assertGreater(result.attempts, 3)

    def test_backtracks_over_already_pinned_dependency(self) -> None:
        index = {
            "top": {"1.0": {"left": "", "right": ""}},
            "left": {"1.0": {"core": "==1.0"}, "2.0": {"core": "==2.0"}},
            "right": {"1.0": {"core": "==1.0"}},
            "core": {"1.0": {}, "2.0": {}},
        }
        result = resolve({"top": "==1.0"}, index)
        self.assertEqual(result.as_dict()["left"], "1.0")
        self.assertEqual(result.as_dict()["core"], "1.0")

    def test_unsatisfiable_diamond_explains_conflict(self) -> None:
        index = {
            "a": {"1.0": {"shared": ">=2.0"}},
            "b": {"1.0": {"shared": "<2.0"}},
            "shared": {"1.0": {}, "2.0": {}},
        }
        with self.assertRaises(ResolutionError) as ctx:
            resolve({"a": "", "b": ""}, index)
        message = str(ctx.exception)
        self.assertIn("shared", message)
        self.assertIn(">=2.0 (from a==1.0)", message)
        self.assertIn("<2.0 (from b==1.0)", message)
        self.assertIn("available: 1.0, 2.0", message)
        self.assertEqual([c.package for c in ctx.exception.conflicts], ["shared"])

    def test_missing_package(self) -> None:
        with self.assertRaises(ResolutionError) as ctx:
            resolve({"app": ""}, {"app": {"1.0": {"ghost": ">=1"}}})
        self.assertIn("ghost: not found in index", str(ctx.exception))

    def test_root_conflict(self) -> None:
        with self.assertRaises(ResolutionError) as ctx:
            resolve({"lib": ">=5"}, {"lib": {"1.0": {}}})
        self.assertIn(">=5 (from <root>)", str(ctx.exception))

    def test_names_normalised_and_deterministic(self) -> None:
        index = {"My_Pkg": {"1.0": {"Other.Lib": ""}}, "other-lib": {"0.1": {}}}
        first = resolve({"my-pkg": ""}, index).as_dict()
        reordered = dict(reversed(list(index.items())))
        self.assertEqual(first, resolve({"MY.PKG": ""}, reordered).as_dict())
        self.assertEqual(first, {"my-pkg": "1.0", "other-lib": "0.1"})
        self.assertEqual(normalize_name("A__b.C"), "a-b-c")

    def test_prereleases_opt_in(self) -> None:
        index = {"lib": {"1.0": {}, "2.0b1": {}}}
        self.assertEqual(resolve({"lib": ""}, index).as_dict(), {"lib": "1.0"})
        self.assertEqual(resolve({"lib": ""}, index, prereleases=True).as_dict(), {"lib": "2.0b1"})

    def test_attempt_limit(self) -> None:
        index = {
            "a": {f"1.{i}": {"z": "==9"} for i in range(10)},
            "z": {"1": {}},
        }
        with self.assertRaises(ResolutionError):
            resolve({"a": ""}, index, max_attempts=3)


BASELINE = """\
# generated
--index-url https://example.invalid/simple
Requests==2.31.0 \\
    --hash=sha256:AAAA \\
    --hash=sha256:bbbb
idna==3.6 ; python_version >= "3.8" \\
    --hash=sha256:1111
six==1.16.0
urllib3==2.0.0 --hash=sha256:cafe
old-pkg==0.1
"""

CURRENT = """\
requests==2.31.0 \\
    --hash=sha256:aaaa \\
    --hash=sha256:cccc
idna==3.6 --hash=sha256:1111
six==1.15
urllib3==2.1.0 --hash=sha256:beef
new_pkg[extra]==1.0.0  # comment
"""


class TestParseLockfile(unittest.TestCase):
    def test_parse(self) -> None:
        pins = parse_lockfile(BASELINE)
        self.assertEqual(list(pins), ["idna", "old-pkg", "requests", "six", "urllib3"])
        self.assertEqual(pins["requests"], LockedPin("requests", "2.31.0", frozenset({"sha256:aaaa", "sha256:bbbb"})))
        self.assertEqual(pins["idna"].marker, 'python_version >= "3.8"')
        self.assertEqual(pins["idna"].hashes, frozenset({"sha256:1111"}))
        self.assertEqual(pins["six"].hashes, frozenset())

    def test_extras_and_comments(self) -> None:
        pins = parse_lockfile(CURRENT)
        self.assertEqual(pins["new-pkg"].version, "1.0.0")

    def test_rejects_unpinned(self) -> None:
        with self.assertRaises(LockfileError) as ctx:
            parse_lockfile("ok==1.0\nloose>=1.0\n")
        self.assertEqual(ctx.exception.line_no, 2)

    def test_rejects_duplicates_and_bad_versions(self) -> None:
        with self.assertRaises(LockfileError):
            parse_lockfile("a==1.0\nA==2.0\n")
        with self.assertRaises(LockfileError):
            parse_lockfile("a==not.a.version\n")


class TestDetectDrift(unittest.TestCase):
    def setUp(self) -> None:
        self.report = reconcile(BASELINE, CURRENT)

    def test_classification(self) -> None:
        kinds = {entry.name: entry.kind for entry in self.report.entries}
        self.assertEqual(
            kinds,
            {
                "new-pkg": "added",
                "old-pkg": "removed",
                "requests": "hash-mismatch",
                "six": "downgraded",
                "urllib3": "upgraded",
            },
        )
        self.assertEqual(self.report.unchanged, ("idna",))
        self.assertTrue(self.report.has_drift)

    def test_sorted_by_name(self) -> None:
        names = [entry.name for entry in self.report.entries]
        self.assertEqual(names, sorted(names))

    def test_hash_mismatch_detail(self) -> None:
        (entry,) = self.report.by_kind("hash-mismatch")
        self.assertEqual(entry.removed_hashes, ("sha256:bbbb",))
        self.assertEqual(entry.added_hashes, ("sha256:cccc",))
        self.assertEqual(entry.old_version, entry.new_version)

    def test_hash_added_where_none_before_is_mismatch(self) -> None:
        report = detect_drift("a==1.0\n", "a==1.0 --hash=sha256:ff\n")
        self.assertEqual(report.entries[0].kind, "hash-mismatch")

    def test_equivalent_versions_unchanged(self) -> None:
        report = detect_drift("a==1.0\n", "a==1.0.0\n")
        self.assertFalse(report.has_drift)
        self.assertEqual(report.unchanged, ("a",))

    def test_pep440_ordering_used(self) -> None:
        report = detect_drift("a==1.9\nb==2.0\n", "a==1.10\nb==2.0rc1\n")
        self.assertEqual([e.kind for e in report.entries], ["upgraded", "downgraded"])

    def test_version_change_wins_over_hash_change(self) -> None:
        entry = self.report.by_kind("upgraded")[0]
        self.assertEqual(entry.removed_hashes, ("sha256:cafe",))
        self.assertEqual(entry.added_hashes, ("sha256:beef",))

    def test_accepts_parsed_mappings(self) -> None:
        self.assertEqual(detect_drift(parse_lockfile(BASELINE), parse_lockfile(CURRENT)), self.report)

    def test_counts(self) -> None:
        self.assertEqual(
            self.report.counts(),
            {"added": 1, "removed": 1, "upgraded": 1, "downgraded": 1, "hash-mismatch": 1},
        )


class TestRendering(unittest.TestCase):
    def setUp(self) -> None:
        self.report = reconcile(BASELINE, CURRENT)

    def test_markdown(self) -> None:
        expected = (
            "# Lockfile drift report\n"
            "\n"
            "5 drifted, 1 unchanged: 1 added, 1 removed, 1 upgraded, 1 downgraded, 1 hash-mismatch.\n"
            "\n"
            "| Package | Change | Baseline | Current |\n"
            "| --- | --- | --- | --- |\n"
            "| new-pkg | added | - | 1.0.0 |\n"
            "| old-pkg | removed | 0.1 | - |\n"
            "| requests | hash-mismatch | 2.31.0 | 2.31.0 |\n"
            "| six | downgraded | 1.16.0 | 1.15 |\n"
            "| urllib3 | upgraded | 2.0.0 | 2.1.0 |\n"
            "\n"
            "## Hash mismatches\n"
            "\n"
            "- **requests** 2.31.0\n"
            "  - removed `sha256:bbbb`\n"
            "  - added `sha256:cccc`\n"
        )
        self.assertEqual(render_markdown(self.report), expected)

    def test_markdown_no_drift(self) -> None:
        self.assertEqual(
            render_markdown(DriftReport(unchanged=("a",))),
            "# Lockfile drift report\n\nNo drift detected (1 unchanged).\n",
        )

    def test_json(self) -> None:
        text = render_json(self.report)
        data = json.loads(text)
        self.assertEqual([e["name"] for e in data["entries"]], ["new-pkg", "old-pkg", "requests", "six", "urllib3"])
        self.assertEqual(data["counts"]["hash-mismatch"], 1)
        self.assertEqual(data["unchanged"], ["idna"])
        self.assertTrue(data["has_drift"])
        self.assertEqual(text, json.dumps(data, indent=2, sort_keys=True) + "\n")

    def test_json_deterministic_across_input_order(self) -> None:
        shuffled = "\n".join(reversed(CURRENT.replace(" \\\n    ", " ").splitlines())) + "\n"
        self.assertEqual(render_json(reconcile(BASELINE, shuffled)), render_json(self.report))

    def test_entry_dict(self) -> None:
        entry = DriftEntry("a", "added", None, "1.0", (), ("sha256:ff",))
        self.assertEqual(
            entry.as_dict(),
            {
                "name": "a",
                "kind": "added",
                "old_version": None,
                "new_version": "1.0",
                "removed_hashes": [],
                "added_hashes": ["sha256:ff"],
            },
        )


if __name__ == "__main__":
    unittest.main()
