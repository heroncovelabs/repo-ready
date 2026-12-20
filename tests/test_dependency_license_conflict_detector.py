import json
import unittest

from repo_ready.dependency_license_conflict_detector import (
    CATEGORIES,
    SEVERITIES,
    LicenseConflict,
    LicenseConflictReport,
    classify_license,
    detectLicenseConflicts,
)


def _severities(report: LicenseConflictReport) -> dict[str, str]:
    return {conflict.dependency: conflict.severity for conflict in report.conflicts}


def _reason(report: LicenseConflictReport, dependency: str) -> str:
    return next(c.reason for c in report.conflicts if c.dependency == dependency)


class TestClassifyLicense(unittest.TestCase):
    def test_categories(self) -> None:
        self.assertEqual(classify_license("MIT"), "permissive")
        self.assertEqual(classify_license("LGPL-2.1-only"), "weak_copyleft")
        self.assertEqual(classify_license("GPL-3.0-only"), "strong_copyleft")
        self.assertEqual(classify_license("AGPL-3.0-or-later"), "network_copyleft")
        self.assertEqual(classify_license("Proprietary"), "proprietary")

    def test_case_insensitive_and_or_later_suffix(self) -> None:
        self.assertEqual(classify_license("  apache-2.0 "), "permissive")
        self.assertEqual(classify_license("GPL-2.0+"), "strong_copyleft")

    def test_unknown_inputs(self) -> None:
        for value in (None, "", "   ", "Made-Up-1.0", "MIT OR GPL-3.0", "(MIT)"):
            with self.subTest(value=value):
                self.assertEqual(classify_license(value), "unknown")


class TestDetectLicenseConflicts(unittest.TestCase):
    def test_permissive_project_with_permissive_dependencies_is_clean(self) -> None:
        report = detectLicenseConflicts("MIT", {"requests": "Apache-2.0", "attrs": "MIT"})
        self.assertEqual(report.conflicts, ())
        self.assertTrue(report.summary["ok"])
        self.assertIsNone(report.summary["highest_severity"])
        self.assertEqual(report.summary["dependencies"], 2)
        self.assertEqual(report.summary["by_category"]["permissive"], 2)

    def test_permissive_project_severity_classification(self) -> None:
        report = detectLicenseConflicts(
            "MIT",
            {
                "lgpl": "LGPL-3.0-only",
                "gpl": "GPL-3.0-only",
                "agpl": "AGPL-3.0-only",
                "closed": "Proprietary",
                "mystery": "Made-Up-1.0",
            },
        )
        self.assertEqual(
            _severities(report),
            {
                "agpl": "critical",
                "gpl": "high",
                "closed": "medium",
                "mystery": "medium",
                "lgpl": "low",
            },
        )
        self.assertFalse(report.summary["ok"])
        self.assertEqual(report.summary["highest_severity"], "critical")
        self.assertEqual(
            report.summary["by_severity"], {"low": 1, "medium": 2, "high": 1, "critical": 1}
        )

    def test_conflicts_sorted_by_severity_then_name(self) -> None:
        report = detectLicenseConflicts(
            "MIT", {"zeta": "GPL-2.0-only", "alpha": "LGPL-2.1", "beta": "GPL-3.0", "gamma": "SSPL-1.0"}
        )
        self.assertEqual(
            [conflict.dependency for conflict in report.conflicts], ["gamma", "beta", "zeta", "alpha"]
        )

    def test_conflict_record_fields(self) -> None:
        report = detectLicenseConflicts("Apache-2.0", {" pkg ": " gpl-3.0-only "})
        self.assertEqual(len(report.conflicts), 1)
        conflict = report.conflicts[0]
        self.assertIsInstance(conflict, LicenseConflict)
        self.assertEqual(conflict.dependency, "pkg")
        self.assertEqual(conflict.license, "gpl-3.0-only")
        self.assertEqual(conflict.category, "strong_copyleft")
        self.assertEqual(conflict.severity, "high")
        self.assertIn("GPL-3.0-only", conflict.reason)
        self.assertIn("Apache-2.0", conflict.reason)

    def test_copyleft_project_accepts_permissive_and_copyleft(self) -> None:
        report = detectLicenseConflicts(
            "GPL-3.0-or-later",
            {"a": "MIT", "b": "LGPL-2.1-or-later", "c": "GPL-3.0-only", "d": "Apache-2.0"},
        )
        self.assertEqual(report.conflicts, ())

    def test_copyleft_project_flags_proprietary_and_network_copyleft(self) -> None:
        report = detectLicenseConflicts(
            "GPL-3.0-only", {"closed": "UNLICENSED", "agpl": "AGPL-3.0-only"}
        )
        self.assertEqual(_severities(report), {"closed": "high", "agpl": "medium"})

    def test_weak_copyleft_project(self) -> None:
        report = detectLicenseConflicts(
            "MPL-2.0", {"lgpl": "LGPL-3.0", "gpl": "GPL-2.0", "agpl": "AGPL-3.0"}
        )
        self.assertEqual(_severities(report), {"gpl": "high", "agpl": "critical"})

    def test_network_copyleft_project_only_flags_proprietary(self) -> None:
        report = detectLicenseConflicts(
            "AGPL-3.0-only", {"gpl": "GPL-3.0", "mit": "MIT", "closed": "Commercial"}
        )
        self.assertEqual(_severities(report), {"closed": "high"})

    def test_proprietary_project(self) -> None:
        report = detectLicenseConflicts(
            "Proprietary",
            {"mit": "MIT", "lgpl": "LGPL-2.1", "gpl": "GPL-2.0", "agpl": "AGPL-3.0", "vendor": "Commercial"},
        )
        self.assertEqual(
            _severities(report), {"lgpl": "medium", "gpl": "critical", "agpl": "critical"}
        )

    def test_gpl2_only_project_rejects_apache_and_gpl3(self) -> None:
        report = detectLicenseConflicts(
            "GPL-2.0-only",
            {"apache": "Apache-2.0", "gpl3": "GPL-3.0-or-later", "mit": "MIT", "gpl2": "GPL-2.0+"},
        )
        self.assertEqual(_severities(report), {"apache": "high", "gpl3": "high"})

    def test_gpl2_or_later_project_accepts_apache(self) -> None:
        report = detectLicenseConflicts("GPL-2.0+", {"apache": "Apache-2.0"})
        self.assertEqual(report.conflicts, ())
        self.assertEqual(report.summary["project_license"], "GPL-2.0-or-later")
        self.assertEqual(report.summary["project_category"], "strong_copyleft")

    def test_or_expression_picks_least_conflicting_option(self) -> None:
        report = detectLicenseConflicts("MIT", {"dual": "GPL-3.0-only OR MIT"})
        self.assertEqual(report.conflicts, ())
        self.assertEqual(report.summary["by_category"]["permissive"], 1)

    def test_and_expression_picks_most_conflicting_term(self) -> None:
        report = detectLicenseConflicts("MIT", {"combo": "MIT AND GPL-3.0-only"})
        self.assertEqual(_severities(report), {"combo": "high"})
        self.assertEqual(report.conflicts[0].category, "strong_copyleft")

    def test_and_binds_tighter_than_or(self) -> None:
        report = detectLicenseConflicts("MIT", {"pkg": "MIT AND AGPL-3.0 or GPL-3.0"})
        self.assertEqual(_severities(report), {"pkg": "high"})

    def test_malformed_or_missing_license_is_unknown(self) -> None:
        report = detectLicenseConflicts(
            "MIT",
            {"none": None, "empty": "", "dangling": "MIT OR", "parens": "(MIT OR GPL-3.0)", "twice": "MIT MIT"},
        )
        self.assertEqual(
            _severities(report),
            {name: "medium" for name in ("none", "empty", "dangling", "parens", "twice")},
        )
        self.assertTrue(all(conflict.category == "unknown" for conflict in report.conflicts))
        self.assertEqual(report.summary["by_category"]["unknown"], 5)
        self.assertIn("(none)", _reason(report, "none"))

    def test_unknown_project_license(self) -> None:
        report = detectLicenseConflicts(
            None, {"mit": "MIT", "lgpl": "LGPL-3.0", "gpl": "GPL-3.0", "agpl": "AGPL-3.0"}
        )
        self.assertEqual(report.summary["project_category"], "unknown")
        self.assertEqual(report.summary["project_license"], "")
        self.assertEqual(_severities(report), {"lgpl": "low", "gpl": "medium", "agpl": "high"})
        self.assertIn("unknown license (none)", _reason(report, "gpl"))

    def test_sequence_of_pairs_and_duplicates(self) -> None:
        report = detectLicenseConflicts(
            "MIT", [("lib", "GPL-3.0"), ("lib", "MIT"), ["other", "GPL-3.0"]]
        )
        self.assertEqual(report.summary["dependencies"], 3)
        self.assertEqual(
            [(c.dependency, c.license) for c in report.conflicts],
            [("lib", "GPL-3.0"), ("other", "GPL-3.0")],
        )

    def test_empty_inventory(self) -> None:
        report = detectLicenseConflicts("MIT", {})
        self.assertEqual(report.conflicts, ())
        self.assertEqual(report.summary["dependencies"], 0)
        self.assertEqual(report.summary["by_severity"], {severity: 0 for severity in SEVERITIES})
        self.assertEqual(report.summary["by_category"], {category: 0 for category in CATEGORIES})

    def test_deterministic_regardless_of_input_order(self) -> None:
        inventory = [("b", "GPL-3.0"), ("a", "AGPL-3.0"), ("c", "Proprietary"), ("d", "MIT")]
        first = detectLicenseConflicts("MIT", inventory).to_dict()
        second = detectLicenseConflicts("MIT", list(reversed(inventory))).to_dict()
        self.assertEqual(json.dumps(first, sort_keys=True), json.dumps(second, sort_keys=True))

    def test_to_dict_is_json_ready(self) -> None:
        report = detectLicenseConflicts("MIT", {"gpl": "GPL-3.0"})
        data = json.loads(json.dumps(report.to_dict()))
        self.assertEqual(data["conflicts"][0]["severity"], "high")
        self.assertEqual(data["summary"]["conflicts"], 1)

    def test_invalid_inputs(self) -> None:
        with self.assertRaises(TypeError):
            detectLicenseConflicts(42, {})
        with self.assertRaises(TypeError):
            detectLicenseConflicts("MIT", "requests")
        with self.assertRaises(TypeError):
            detectLicenseConflicts("MIT", None)
        with self.assertRaises(TypeError):
            detectLicenseConflicts("MIT", [("only-name",)])
        with self.assertRaises(TypeError):
            detectLicenseConflicts("MIT", ["MIT"])
        with self.assertRaises(TypeError):
            detectLicenseConflicts("MIT", {"pkg": 3})
        with self.assertRaises(ValueError):
            detectLicenseConflicts("MIT", {"  ": "MIT"})


if __name__ == "__main__":
    unittest.main()
