import json
import unittest

from repo_ready.dependency_license_auditor import (
    CATEGORIES,
    LicenseFinding,
    audit_dependency_licenses,
    classify_license,
    render_license_report_json,
    render_license_report_md,
)


def pkg(name: str, license: str | None, version: str = "1.0") -> dict:
    return {"name": name, "version": version, "license": license}


def audit_one(license: str | None, **kwargs) -> LicenseFinding:
    (finding,) = audit_dependency_licenses([pkg("dep", license)], **kwargs)
    return finding


class TestClassifyLicense(unittest.TestCase):
    def test_single_identifiers(self) -> None:
        cases = {
            "MIT": "permissive",
            "Apache-2.0": "permissive",
            "BSD-3-Clause": "permissive",
            "LGPL-2.1-only": "weak-copyleft",
            "MPL-2.0": "weak-copyleft",
            "GPL-3.0-or-later": "strong-copyleft",
            "AGPL-3.0-only": "strong-copyleft",
            "Proprietary": "proprietary",
            "UNLICENSED": "proprietary",
            "Unlicense": "permissive",
            "NOASSERTION": "unknown",
            "Made-Up-License": "unknown",
        }
        for expression, category in cases.items():
            with self.subTest(expression=expression):
                self.assertEqual(classify_license(expression), category)

    def test_case_insensitive_and_plus_suffix(self) -> None:
        self.assertEqual(classify_license("mit"), "permissive")
        self.assertEqual(classify_license("GPL-2.0+"), "strong-copyleft")
        self.assertEqual(classify_license("+"), "unknown")

    def test_or_picks_least_restrictive(self) -> None:
        self.assertEqual(classify_license("GPL-3.0-only OR MIT"), "permissive")
        self.assertEqual(classify_license("Weird OR LGPL-3.0-only"), "weak-copyleft")

    def test_and_picks_most_restrictive(self) -> None:
        self.assertEqual(classify_license("MIT AND GPL-2.0-only"), "strong-copyleft")
        self.assertEqual(classify_license("MIT AND Weird"), "unknown")

    def test_and_binds_tighter_than_or_and_parentheses_group(self) -> None:
        self.assertEqual(classify_license("MIT OR GPL-3.0-only AND LGPL-2.1-only"), "permissive")
        self.assertEqual(classify_license("(MIT OR GPL-3.0-only) AND LGPL-2.1-only"), "weak-copyleft")
        self.assertEqual(classify_license("mit or (gpl-3.0-only and mpl-2.0)"), "permissive")

    def test_linking_exception_relaxes_strong_copyleft(self) -> None:
        self.assertEqual(
            classify_license("GPL-2.0-only WITH Classpath-exception-2.0"), "weak-copyleft"
        )
        self.assertEqual(
            classify_license("GPL-2.0-only WITH Some-other-exception"), "strong-copyleft"
        )
        self.assertEqual(classify_license("Apache-2.0 WITH LLVM-exception"), "permissive")

    def test_aliases(self) -> None:
        self.assertEqual(classify_license("MIT License"), "permissive")
        self.assertEqual(classify_license("Apache Software License"), "permissive")

    def test_empty_and_malformed_are_unknown(self) -> None:
        for expression in (None, "", "   ", "(MIT", "MIT)", "MIT AND", "OR MIT", "MIT MIT", "MIT WITH"):
            with self.subTest(expression=expression):
                self.assertEqual(classify_license(expression), "unknown")

    def test_extra_licenses_extend_table(self) -> None:
        self.assertEqual(classify_license("LicenseRef-Acme", {"LicenseRef-Acme": "proprietary"}), "proprietary")
        self.assertEqual(classify_license("MIT", {"MIT": "strong-copyleft"}), "strong-copyleft")


class TestAuditDependencyLicenses(unittest.TestCase):
    def test_default_policy_allows_permissive_and_weak_copyleft(self) -> None:
        findings = audit_dependency_licenses(
            [pkg("requests", "Apache-2.0"), pkg("chardet", "LGPL-2.1-only"), pkg("gpl-lib", "GPL-3.0-only")]
        )
        verdicts = {f.name: (f.category, f.allowed) for f in findings}
        self.assertEqual(
            verdicts,
            {
                "chardet": ("weak-copyleft", True),
                "gpl-lib": ("strong-copyleft", False),
                "requests": ("permissive", True),
            },
        )
        gpl = next(f for f in findings if f.name == "gpl-lib")
        self.assertEqual(gpl.reason, "GPL-3.0-only is strong-copyleft, which policy does not allow")
        self.assertEqual(gpl.licenses, ("GPL-3.0-only",))

    def test_findings_sorted_deterministically(self) -> None:
        findings = audit_dependency_licenses(
            [pkg("zeta", "MIT"), pkg("Alpha", "MIT", "2.0"), pkg("alpha", "MIT"), pkg("Alpha", "MIT", "1.0")]
        )
        self.assertEqual(
            [(f.name, f.version) for f in findings],
            [("Alpha", "1.0"), ("Alpha", "2.0"), ("alpha", "1.0"), ("zeta", "1.0")],
        )

    def test_canonicalises_license_ids(self) -> None:
        finding = audit_one("mit AND (apache-2.0 OR bsd-3-clause)")
        self.assertEqual(finding.licenses, ("Apache-2.0", "BSD-3-Clause", "MIT"))
        self.assertEqual(finding.license, "mit AND (apache-2.0 OR bsd-3-clause)")
        self.assertTrue(finding.allowed)
        self.assertIsNone(finding.reason)

    def test_missing_license(self) -> None:
        for license in (None, "", "  "):
            with self.subTest(license=license):
                finding = audit_one(license)
                self.assertEqual(finding.category, "unknown")
                self.assertFalse(finding.allowed)
                self.assertEqual(finding.reason, "no license declared")
                self.assertEqual(finding.license, "")

    def test_malformed_expression(self) -> None:
        finding = audit_one("(MIT OR Apache-2.0")
        self.assertEqual(finding.category, "unknown")
        self.assertFalse(finding.allowed)
        self.assertTrue(finding.reason.startswith("malformed license expression"))

    def test_or_allowed_if_any_option_allowed(self) -> None:
        self.assertTrue(audit_one("GPL-3.0-only OR MIT").allowed)

    def test_and_requires_every_part_allowed(self) -> None:
        finding = audit_one("MIT AND GPL-3.0-only AND AGPL-3.0-only")
        self.assertFalse(finding.allowed)
        self.assertEqual(
            finding.reason,
            "GPL-3.0-only is strong-copyleft, which policy does not allow; "
            "AGPL-3.0-only is strong-copyleft, which policy does not allow",
        )

    def test_or_violation_lists_every_option_once(self) -> None:
        finding = audit_one("GPL-3.0-only OR (GPL-3.0-only AND Proprietary)")
        self.assertEqual(
            finding.reason,
            "GPL-3.0-only is strong-copyleft, which policy does not allow; "
            "Proprietary is proprietary, which policy does not allow",
        )

    def test_policy_allowed_categories(self) -> None:
        policy = {"allowed_categories": ["permissive"]}
        self.assertFalse(audit_one("MPL-2.0", policy=policy).allowed)
        self.assertTrue(audit_one("MIT", policy=policy).allowed)
        self.assertTrue(audit_one("Weird", policy={"allowed_categories": ["unknown"]}).allowed)

    def test_policy_allowed_and_denied_licenses(self) -> None:
        policy = {"allowed_licenses": ["gpl-2.0-only"], "denied_licenses": ["MPL-2.0"]}
        self.assertTrue(audit_one("GPL-2.0-only", policy=policy).allowed)
        denied = audit_one("MPL-2.0", policy=policy)
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.reason, "MPL-2.0 is denied by policy")
        self.assertTrue(audit_one("MPL-2.0 OR MIT", policy=policy).allowed)

    def test_denied_license_matches_plus_variant(self) -> None:
        finding = audit_one("LGPL-2.1+", policy={"denied_licenses": ["LGPL-2.1"]})
        self.assertFalse(finding.allowed)
        self.assertEqual(finding.licenses, ("LGPL-2.1+",))

    def test_deny_wins_over_allow(self) -> None:
        policy = {"allowed_licenses": ["MIT"], "denied_licenses": ["MIT"]}
        self.assertFalse(audit_one("MIT", policy=policy).allowed)

    def test_ignored_packages_are_exempt(self) -> None:
        findings = audit_dependency_licenses(
            [pkg("internal", "Proprietary"), pkg("other", "Proprietary")],
            policy={"ignored_packages": ["internal"]},
        )
        internal, other = findings
        self.assertTrue(internal.allowed)
        self.assertEqual(internal.reason, "exempted by policy")
        self.assertEqual(internal.category, "proprietary")
        self.assertFalse(other.allowed)

    def test_extra_licenses_policy(self) -> None:
        policy = {"extra_licenses": {"LicenseRef-Acme-Internal": "permissive"}}
        finding = audit_one("licenseref-acme-internal", policy=policy)
        self.assertEqual(finding.category, "permissive")
        self.assertEqual(finding.licenses, ("LicenseRef-Acme-Internal",))
        self.assertTrue(finding.allowed)

    def test_version_optional_and_name_stripped(self) -> None:
        (finding,) = audit_dependency_licenses([{"name": " pkg ", "license": "MIT"}])
        self.assertEqual((finding.name, finding.version), ("pkg", ""))

    def test_empty_input(self) -> None:
        self.assertEqual(audit_dependency_licenses([]), [])

    def test_invalid_policy(self) -> None:
        with self.assertRaises(ValueError):
            audit_dependency_licenses([], policy={"allow": ["MIT"]})
        with self.assertRaises(ValueError):
            audit_dependency_licenses([], policy={"allowed_categories": ["copyleft"]})
        with self.assertRaises(ValueError):
            audit_dependency_licenses([], policy={"extra_licenses": {"X": "free"}})
        with self.assertRaises(TypeError):
            audit_dependency_licenses([], policy={"allowed_licenses": "MIT"})
        with self.assertRaises(TypeError):
            audit_dependency_licenses([], policy={"denied_licenses": [1]})
        with self.assertRaises(TypeError):
            audit_dependency_licenses([], policy={"extra_licenses": ["MIT"]})

    def test_invalid_packages(self) -> None:
        with self.assertRaises(TypeError):
            audit_dependency_licenses(["requests"])
        with self.assertRaises(ValueError):
            audit_dependency_licenses([{"name": "  ", "license": "MIT"}])
        with self.assertRaises(ValueError):
            audit_dependency_licenses([{"license": "MIT"}])
        with self.assertRaises(TypeError):
            audit_dependency_licenses([{"name": "x", "license": ["MIT"]}])
        with self.assertRaises(TypeError):
            audit_dependency_licenses([{"name": "x", "version": 1.0, "license": "MIT"}])

    def test_default_policy_not_mutated(self) -> None:
        audit_dependency_licenses([pkg("a", "MIT")], policy={"allowed_categories": []})
        self.assertTrue(audit_one("MIT").allowed)


class TestReports(unittest.TestCase):
    def setUp(self) -> None:
        self.findings = audit_dependency_licenses(
            [pkg("b|pipe", "GPL-3.0-only"), pkg("a", "MIT"), pkg("c", None, "")]
        )

    def test_json_report(self) -> None:
        report = json.loads(render_license_report_json(self.findings))
        self.assertFalse(report["ok"])
        self.assertEqual(report["total"], 3)
        self.assertEqual(report["violations"], 2)
        self.assertEqual(list(report["by_category"]), sorted(CATEGORIES))
        self.assertEqual(report["by_category"]["permissive"], 1)
        self.assertEqual(report["by_category"]["strong-copyleft"], 1)
        self.assertEqual(report["by_category"]["unknown"], 1)
        self.assertEqual([f["name"] for f in report["findings"]], ["a", "b|pipe", "c"])
        self.assertEqual(
            report["findings"][0],
            {
                "name": "a",
                "version": "1.0",
                "license": "MIT",
                "licenses": ["MIT"],
                "category": "permissive",
                "allowed": True,
                "reason": None,
            },
        )

    def test_json_report_is_deterministic(self) -> None:
        shuffled = audit_dependency_licenses(
            [pkg("c", None, ""), pkg("a", "MIT"), pkg("b|pipe", "GPL-3.0-only")]
        )
        self.assertEqual(render_license_report_json(self.findings), render_license_report_json(shuffled))
        self.assertTrue(render_license_report_json(self.findings).endswith("}\n"))

    def test_markdown_report(self) -> None:
        md = render_license_report_md(self.findings)
        self.assertEqual(
            md,
            "# Dependency License Report\n"
            "\n"
            "**Status:** FAIL (2 of 3 dependencies violate the license policy)\n"
            "\n"
            "| Category | Dependencies |\n"
            "| --- | ---: |\n"
            "| permissive | 1 |\n"
            "| weak-copyleft | 0 |\n"
            "| strong-copyleft | 1 |\n"
            "| proprietary | 0 |\n"
            "| unknown | 1 |\n"
            "\n"
            "## Violations\n"
            "\n"
            "| Package | Version | License | Category | Reason |\n"
            "| --- | --- | --- | --- | --- |\n"
            "| b\\|pipe | 1.0 | GPL-3.0-only | strong-copyleft "
            "| GPL-3.0-only is strong-copyleft, which policy does not allow |\n"
            "| c | - | - | unknown | no license declared |\n"
            "\n"
            "## Dependencies\n"
            "\n"
            "| Package | Version | License | Category | Allowed |\n"
            "| --- | --- | --- | --- | --- |\n"
            "| a | 1.0 | MIT | permissive | yes |\n"
            "| b\\|pipe | 1.0 | GPL-3.0-only | strong-copyleft | no |\n"
            "| c | - | - | unknown | no |\n",
        )

    def test_markdown_report_passing(self) -> None:
        md = render_license_report_md(audit_dependency_licenses([pkg("a", "MIT")]))
        self.assertIn("**Status:** PASS (0 of 1 dependencies violate the license policy)", md)
        self.assertIn("No policy violations.", md)

    def test_markdown_report_empty(self) -> None:
        md = render_license_report_md([])
        self.assertIn("**Status:** PASS (0 of 0", md)
        self.assertIn("No dependencies audited.", md)
        json_report = json.loads(render_license_report_json([]))
        self.assertTrue(json_report["ok"])
        self.assertEqual(json_report["findings"], [])


if __name__ == "__main__":
    unittest.main()
