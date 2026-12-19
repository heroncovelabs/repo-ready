import dataclasses
import unittest

from repo_ready.lockfile_drift_checker import (
    DriftReport,
    VersionMismatch,
    check_lockfile_drift,
)


def python_ok(constraint: str, version: str) -> bool:
    report = check_lockfile_drift({"pkg": constraint}, {"pkg": version})
    assert not report.unchecked, (constraint, version)
    return not report.mismatched


def npm_ok(constraint: str, version: str) -> bool:
    report = check_lockfile_drift({"pkg": constraint}, {"pkg": version}, ecosystem="npm")
    assert not report.unchecked, (constraint, version)
    return not report.mismatched


class TestDriftReport(unittest.TestCase):
    def test_empty_report_has_no_drift(self) -> None:
        self.assertFalse(DriftReport().has_drift)

    def test_unchecked_alone_is_not_drift(self) -> None:
        self.assertFalse(DriftReport(unchecked=("a",)).has_drift)

    def test_each_category_is_drift(self) -> None:
        self.assertTrue(DriftReport(missing=("a",)).has_drift)
        self.assertTrue(DriftReport(orphaned=("a",)).has_drift)
        self.assertTrue(DriftReport(mismatched=(VersionMismatch("a", ">=2", "1"),)).has_drift)

    def test_is_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            DriftReport().missing = ("a",)  # type: ignore[misc]


class TestCheckLockfileDrift(unittest.TestCase):
    def test_in_sync_python_manifest(self) -> None:
        report = check_lockfile_drift(
            {"requests": ">=2.28,<3", "click": "~=8.1", "attrs": ""},
            {"requests": "2.31.0", "click": "8.1.7", "attrs": "23.1.0"},
        )
        self.assertEqual(report, DriftReport())
        self.assertFalse(report.has_drift)

    def test_reports_missing_orphaned_and_mismatched(self) -> None:
        report = check_lockfile_drift(
            {"requests": ">=2.28,<3", "zeta": ">=1", "alpha": "==1.0", "ok": ">=1"},
            {"requests": "3.0.0", "orphan-b": "1.0", "orphan-a": "1.0", "ok": "1.5"},
        )
        self.assertEqual(report.missing, ("alpha", "zeta"))
        self.assertEqual(report.orphaned, ("orphan-a", "orphan-b"))
        self.assertEqual(
            report.mismatched, (VersionMismatch("requests", ">=2.28,<3", "3.0.0"),)
        )
        self.assertEqual(report.unchecked, ())
        self.assertTrue(report.has_drift)

    def test_empty_inputs(self) -> None:
        self.assertEqual(check_lockfile_drift({}, {}), DriftReport())
        self.assertEqual(check_lockfile_drift({"a": ">=1"}, {}).missing, ("a",))
        self.assertEqual(check_lockfile_drift({}, {"a": "1.0"}).orphaned, ("a",))

    def test_python_names_are_pep503_normalised(self) -> None:
        report = check_lockfile_drift(
            {"Typing_Extensions": ">=4", "zope.interface": ">=5"},
            {"typing-extensions": "4.8.0", "Zope-Interface": "6.0"},
        )
        self.assertEqual(report, DriftReport())

    def test_mismatch_uses_manifest_name_and_orphan_uses_lock_name(self) -> None:
        report = check_lockfile_drift(
            {"Flask": "<2"}, {"flask": "2.3.0", "Extra_Pkg": "1.0"}
        )
        self.assertEqual(report.mismatched, (VersionMismatch("Flask", "<2", "2.3.0"),))
        self.assertEqual(report.orphaned, ("Extra_Pkg",))

    def test_npm_names_are_exact(self) -> None:
        report = check_lockfile_drift(
            {"lodash.merge": "^4.6.0", "@scope/pkg": "^1.0.0"},
            {"lodash-merge": "4.6.2", "@scope/pkg": "1.2.0"},
            ecosystem="npm",
        )
        self.assertEqual(report.missing, ("lodash.merge",))
        self.assertEqual(report.orphaned, ("lodash-merge",))
        self.assertEqual(report.mismatched, ())

    def test_results_are_sorted_and_deterministic(self) -> None:
        manifest = {name: "==1.0" for name in ("d", "b", "c", "a")}
        lock = {name: "2.0" for name in ("c", "a", "d", "b")}
        first = check_lockfile_drift(manifest, lock)
        second = check_lockfile_drift(dict(reversed(manifest.items())), lock)
        self.assertEqual(first, second)
        self.assertEqual([m.name for m in first.mismatched], ["a", "b", "c", "d"])

    def test_unknown_ecosystem_raises(self) -> None:
        with self.assertRaises(ValueError):
            check_lockfile_drift({}, {}, ecosystem="cargo")  # type: ignore[arg-type]

    def test_inputs_are_not_mutated(self) -> None:
        manifest = {"a": ">=1"}
        lock = {"a": "0.5", "b": "1.0"}
        check_lockfile_drift(manifest, lock)
        self.assertEqual(manifest, {"a": ">=1"})
        self.assertEqual(lock, {"a": "0.5", "b": "1.0"})


class TestUncheckedDependencies(unittest.TestCase):
    def test_python_url_and_garbage_constraints(self) -> None:
        report = check_lockfile_drift(
            {"a": "@ https://example.invalid/a.whl", "b": ">=not a version", "c": "~=1"},
            {"a": "1.0", "b": "1.0", "c": "1.0"},
        )
        self.assertEqual(report.unchecked, ("a", "b", "c"))
        self.assertEqual(report.mismatched, ())

    def test_npm_non_range_constraints(self) -> None:
        report = check_lockfile_drift(
            {
                "a": "latest",
                "b": "git+https://example.invalid/b.git",
                "c": "file:../c",
                "d": "workspace:^1.0.0",
            },
            {"a": "1.0.0", "b": "1.0.0", "c": "1.0.0", "d": "1.0.0"},
            ecosystem="npm",
        )
        self.assertEqual(report.unchecked, ("a", "b", "c", "d"))

    def test_unparseable_or_non_string_locked_version(self) -> None:
        report = check_lockfile_drift(
            {"a": ">=1", "b": ">=1", "c": None},
            {"a": "not-a-version", "b": None, "c": "1.0"},
        )
        self.assertEqual(report.unchecked, ("a", "b", "c"))

    def test_any_constraint_accepts_unparseable_pin(self) -> None:
        report = check_lockfile_drift({"a": "*"}, {"a": "weird"}, ecosystem="npm")
        self.assertEqual(report, DriftReport())


class TestPythonConstraints(unittest.TestCase):
    def test_comparison_operators(self) -> None:
        cases = [
            ("==1.2.3", "1.2.3", True),
            ("==1.2", "1.2.0", True),
            ("==1.2.3", "1.2.4", False),
            ("!=1.2.3", "1.2.3", False),
            ("!=1.2.3", "1.2.4", True),
            (">1.0", "1.0.1", True),
            (">1.0", "1.0", False),
            (">=1.0", "1.0", True),
            ("<2", "1.99", True),
            ("<2", "2.0", False),
            ("<=2", "2.0.0", True),
            ("<=2", "2.0.1", False),
            ("1.4", "1.4", True),
        ]
        for constraint, version, expected in cases:
            with self.subTest(constraint=constraint, version=version):
                self.assertEqual(python_ok(constraint, version), expected)

    def test_multiple_clauses_must_all_hold(self) -> None:
        self.assertTrue(python_ok(">=1.0, <2.0, !=1.5", "1.4"))
        self.assertFalse(python_ok(">=1.0, <2.0, !=1.5", "1.5"))
        self.assertFalse(python_ok(">=1.0, <2.0, !=1.5", "2.0"))

    def test_compatible_release(self) -> None:
        self.assertTrue(python_ok("~=1.4.2", "1.4.9"))
        self.assertFalse(python_ok("~=1.4.2", "1.5.0"))
        self.assertFalse(python_ok("~=1.4.2", "1.4.1"))
        self.assertTrue(python_ok("~=1.4", "1.9"))
        self.assertFalse(python_ok("~=1.4", "2.0"))

    def test_prefix_matching(self) -> None:
        self.assertTrue(python_ok("==1.2.*", "1.2.7"))
        self.assertTrue(python_ok("==1.2.*", "1.2"))
        self.assertFalse(python_ok("==1.2.*", "1.3.0"))
        self.assertFalse(python_ok("!=1.2.*", "1.2.7"))
        self.assertTrue(python_ok("!=1.2.*", "1.20.0"))

    def test_arbitrary_equality(self) -> None:
        self.assertTrue(python_ok("===1.0", "1.0"))
        self.assertFalse(python_ok("===1.0", "1.0.0"))

    def test_pre_and_post_release_ordering(self) -> None:
        self.assertFalse(python_ok(">=1.0", "1.0rc1"))
        self.assertTrue(python_ok("<1.0", "1.0a1"))
        self.assertTrue(python_ok(">1.0b2", "1.0rc1"))
        self.assertTrue(python_ok("<1.0a1", "1.0.dev3"))
        self.assertTrue(python_ok(">=1.0a1", "1.0alpha2"))
        self.assertTrue(python_ok(">1.0", "1.0.post1"))
        self.assertTrue(python_ok("==1.0.post1", "1.0-1"))

    def test_local_versions_epochs_and_v_prefix(self) -> None:
        self.assertTrue(python_ok("==1.0", "1.0+local.7"))
        self.assertFalse(python_ok("<2", "1!1.0"))
        self.assertTrue(python_ok(">=1.0", "v1.0"))

    def test_environment_markers_are_ignored(self) -> None:
        self.assertTrue(python_ok(">=1.0; python_version >= '3.8'", "1.2"))
        self.assertFalse(python_ok("<1.0 ; sys_platform == 'win32'", "1.2"))

    def test_star_and_empty_accept_anything(self) -> None:
        self.assertTrue(python_ok("*", "0.0.1"))
        self.assertTrue(python_ok("  ", "99.0"))


class TestNpmRanges(unittest.TestCase):
    def test_exact_and_comparators(self) -> None:
        cases = [
            ("1.2.3", "1.2.3", True),
            ("=1.2.3", "1.2.4", False),
            ("v1.2.3", "1.2.3", True),
            (">1.2.3", "1.2.4", True),
            (">=1.2.3", "1.2.2", False),
            ("<1.2.3", "1.2.2", True),
            ("<=1.2.3", "1.2.3", True),
            (">= 1.0.0 < 2.0.0", "1.9.9", True),
            (">=1.0.0 <2.0.0", "2.0.0", False),
        ]
        for constraint, version, expected in cases:
            with self.subTest(constraint=constraint, version=version):
                self.assertEqual(npm_ok(constraint, version), expected)

    def test_caret_ranges(self) -> None:
        cases = [
            ("^1.2.3", "1.9.0", True),
            ("^1.2.3", "1.2.2", False),
            ("^1.2.3", "2.0.0", False),
            ("^0.2.3", "0.2.9", True),
            ("^0.2.3", "0.3.0", False),
            ("^0.0.3", "0.0.3", True),
            ("^0.0.3", "0.0.4", False),
            ("^1.2", "1.9.9", True),
            ("^0.0", "0.0.9", True),
            ("^0.0", "0.1.0", False),
            ("^1.x", "1.0.0", True),
            ("^1.x", "2.0.0", False),
        ]
        for constraint, version, expected in cases:
            with self.subTest(constraint=constraint, version=version):
                self.assertEqual(npm_ok(constraint, version), expected)

    def test_tilde_ranges(self) -> None:
        cases = [
            ("~1.2.3", "1.2.9", True),
            ("~1.2.3", "1.3.0", False),
            ("~1.2", "1.2.0", True),
            ("~1", "1.9.0", True),
            ("~1", "2.0.0", False),
            ("~>1.2.3", "1.2.5", True),
        ]
        for constraint, version, expected in cases:
            with self.subTest(constraint=constraint, version=version):
                self.assertEqual(npm_ok(constraint, version), expected)

    def test_wildcards_and_partials(self) -> None:
        cases = [
            ("*", "3.4.5", True),
            ("", "3.4.5", True),
            ("x", "0.0.1", True),
            ("1.x", "1.5.0", True),
            ("1.X", "2.0.0", False),
            ("1.2.*", "1.2.9", True),
            ("1.2.*", "1.3.0", False),
            ("1", "1.9.9", True),
            (">1.2", "1.2.9", False),
            (">1.2", "1.3.0", True),
            ("<1.2", "1.1.9", True),
            ("<1.2", "1.2.0", False),
            ("<=1.2", "1.2.9", True),
            ("<=1.2", "1.3.0", False),
            (">=1.2", "1.2.0", True),
        ]
        for constraint, version, expected in cases:
            with self.subTest(constraint=constraint, version=version):
                self.assertEqual(npm_ok(constraint, version), expected)

    def test_hyphen_ranges(self) -> None:
        self.assertTrue(npm_ok("1.2.3 - 2.3.4", "2.3.4"))
        self.assertFalse(npm_ok("1.2.3 - 2.3.4", "2.3.5"))
        self.assertFalse(npm_ok("1.2.3 - 2.3.4", "1.2.2"))
        self.assertTrue(npm_ok("1.2 - 2.3", "2.3.9"))
        self.assertFalse(npm_ok("1.2 - 2.3", "2.4.0"))

    def test_or_alternatives(self) -> None:
        self.assertTrue(npm_ok("^1.0.0 || ^3.0.0", "3.1.0"))
        self.assertFalse(npm_ok("^1.0.0 || ^3.0.0", "2.0.0"))

    def test_prerelease_ordering(self) -> None:
        self.assertTrue(npm_ok("1.0.0-beta.2", "1.0.0-beta.2"))
        self.assertTrue(npm_ok(">1.0.0-alpha", "1.0.0-beta"))
        self.assertTrue(npm_ok(">1.0.0-beta.2", "1.0.0-beta.11"))
        self.assertTrue(npm_ok(">1.0.0-1", "1.0.0-alpha"))
        self.assertTrue(npm_ok("<1.0.0", "1.0.0-rc.1"))
        self.assertTrue(npm_ok("^1.0.0-rc.1", "1.0.0"))
        self.assertFalse(npm_ok("^1.2.3", "2.0.0-beta"))

    def test_build_metadata_is_ignored(self) -> None:
        self.assertTrue(npm_ok("1.2.3", "1.2.3+build.5"))


if __name__ == "__main__":
    unittest.main()
