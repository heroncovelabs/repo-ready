import dataclasses
import json
import unittest

from repo_ready.dependency_license_risk_checker import (
    DEFAULT_POLICY,
    TIERS,
    LicenseFinding,
    checkDependencyLicenseRisk,
    classify_license,
    renderRiskReportJson,
)


def pkg(name: str, license: object = "MIT", version: str = "1.0.0") -> dict:
    record: dict = {"name": name, "version": version}
    if license is not None:
        record["license"] = license
    return record


def report_for(dependencies: list, **kwargs) -> dict:
    return checkDependencyLicenseRisk({"dependencies": dependencies}, **kwargs)


def finding_for(name: str, license: object, **kwargs) -> dict:
    report = checkDependencyLicenseRisk([pkg(name, license)], **kwargs)
    return report["dependencies"][0]


class TestClassifyLicense(unittest.TestCase):
    def test_permissive_licenses_are_allowed(self) -> None:
        for expression in ("MIT", "Apache-2.0", "BSD-3-Clause", "BSD-2-Clause", "ISC", "0BSD", "Zlib"):
            with self.subTest(expression=expression):
                self.assertEqual(classify_license(expression), "allowed")

    def test_weak_copyleft_licenses_need_review(self) -> None:
        for expression in ("LGPL-2.1-only", "LGPL-3.0-or-later", "MPL-2.0", "EPL-2.0", "CDDL-1.0"):
            with self.subTest(expression=expression):
                self.assertEqual(classify_license(expression), "review")

    def test_strong_copyleft_licenses_are_blocked(self) -> None:
        for expression in ("GPL-2.0-only", "GPL-3.0-only", "AGPL-3.0-only", "EUPL-1.2", "SSPL-1.0"):
            with self.subTest(expression=expression):
                self.assertEqual(classify_license(expression), "blocked")

    def test_proprietary_licenses_are_blocked(self) -> None:
        for expression in ("Proprietary", "UNLICENSED", "BUSL-1.1", "LicenseRef-Proprietary"):
            with self.subTest(expression=expression):
                self.assertEqual(classify_license(expression), "blocked")

    def test_identifiers_match_case_insensitively(self) -> None:
        self.assertEqual(classify_license("mit"), "allowed")
        self.assertEqual(classify_license("apache-2.0"), "allowed")
        self.assertEqual(classify_license("gpl-3.0-only"), "blocked")
        self.assertEqual(classify_license("lGpL-2.1-only"), "review")

    def test_aliases_map_to_spdx_ids(self) -> None:
        self.assertEqual(classify_license("MIT License"), "allowed")
        self.assertEqual(classify_license("Apache License 2.0"), "allowed")
        self.assertEqual(classify_license("GPLv3"), "blocked")
        self.assertEqual(classify_license("Mozilla Public License 2.0"), "review")

    def test_plus_suffix_is_accepted(self) -> None:
        self.assertEqual(classify_license("LGPL-2.1+"), "review")
        self.assertEqual(classify_license("GPL-3.0+"), "blocked")
        self.assertEqual(classify_license("MIT+"), "allowed")

    def test_or_takes_the_least_risky_option(self) -> None:
        self.assertEqual(classify_license("GPL-3.0-only OR MIT"), "allowed")
        self.assertEqual(classify_license("GPL-3.0-only OR LGPL-2.1-only"), "review")

    def test_and_takes_the_most_risky_option(self) -> None:
        self.assertEqual(classify_license("MIT AND Apache-2.0"), "allowed")
        self.assertEqual(classify_license("MIT AND LGPL-2.1-only"), "review")
        self.assertEqual(classify_license("MIT AND GPL-3.0-only"), "blocked")

    def test_and_binds_tighter_than_or(self) -> None:
        # "(GPL-3.0-only AND Proprietary) OR MIT" -> allowed via MIT.
        self.assertEqual(classify_license("GPL-3.0-only AND Proprietary OR MIT"), "allowed")
        # "(GPL-3.0-only OR MIT) AND Proprietary" -> blocked via Proprietary.
        self.assertEqual(classify_license("(GPL-3.0-only OR MIT) AND Proprietary"), "blocked")

    def test_parentheses_group(self) -> None:
        self.assertEqual(classify_license("MIT OR (GPL-3.0-only AND Proprietary)"), "allowed")
        self.assertEqual(classify_license("(MIT OR GPL-3.0-only) AND LGPL-2.1-only"), "review")

    def test_linking_exception_relaxes_strong_copyleft_to_review(self) -> None:
        self.assertEqual(classify_license("GPL-2.0-only WITH Classpath-exception-2.0"), "review")
        self.assertEqual(classify_license("GPL-3.0-only WITH GCC-exception-3.1"), "review")
        self.assertEqual(
            classify_license("GPL-3.0-only WITH Classpath-exception-2.0 OR GPL-2.0-only"), "review"
        )
        self.assertEqual(
            classify_license("GPL-3.0-only WITH Classpath-exception-2.0 AND LGPL-2.1-only"), "review"
        )

    def test_unknown_exception_does_not_relax(self) -> None:
        self.assertEqual(classify_license("GPL-3.0-only WITH Some-Other-exception"), "blocked")

    def test_unknown_and_invalid_licenses_need_review(self) -> None:
        for expression in (
            None, "", "   ", "NOASSERTION", "Wat", "(MIT OR Apache-2.0", "MIT AND", "MIT WITH",
        ):
            with self.subTest(expression=expression):
                self.assertEqual(classify_license(expression), "review")

    def test_unrecognised_ids_are_not_allowed(self) -> None:
        self.assertEqual(classify_license("Custom-Acme-License"), "review")

    def test_undefined_license_ref_is_unknown(self) -> None:
        self.assertEqual(classify_license("LicenseRef-Custom"), "review")

    def test_see_license_in_file_is_unknown(self) -> None:
        self.assertEqual(classify_license("SEE LICENSE IN LICENSE.md"), "review")

    def test_policy_overrides_tier(self) -> None:
        self.assertEqual(classify_license("GPL-3.0-only", tiers={"GPL-3.0-only": "allowed"}), "allowed")
        self.assertEqual(classify_license("MIT", tiers={"MIT": "blocked"}), "blocked")
        with self.assertRaises(ValueError):
            classify_license("MIT", tiers={"MIT": "totally-safe"})

    def test_policy_linking_exceptions_can_be_replaced(self) -> None:
        self.assertEqual(
            classify_license("GPL-3.0-only WITH Classpath-exception-2.0", linking_exceptions=()), "blocked"
        )
        self.assertEqual(
            classify_license("MIT", linking_exceptions=("Classpath-exception-2.0",)), "allowed"
        )


class TestCheckDependencyLicenseRisk(unittest.TestCase):
    def test_manifest_with_all_allowed_licenses_is_ok(self) -> None:
        report = report_for(
            [pkg("requests", "Apache-2.0"), pkg("click", "BSD-3-Clause"), pkg("six", "MIT")]
        )
        self.assertTrue(report["ok"])
        self.assertEqual(report["total"], 3)
        self.assertEqual(
            report["totals"], {"allowed": 3, "review": 0, "blocked": 0, "copyleft": 0, "unknown": 0}
        )
        self.assertEqual(report["findings"], [])
        self.assertEqual([d["name"] for d in report["dependencies"]], ["click", "requests", "six"])

    def test_manifest_with_blocked_license_is_not_ok(self) -> None:
        report = report_for([pkg("copyleft", "GPL-3.0-only")])
        self.assertFalse(report["ok"])
        self.assertEqual(report["totals"]["blocked"], 1)
        self.assertEqual(report["totals"]["copyleft"], 1)
        [finding] = report["findings"]
        self.assertEqual(finding["tier"], "blocked")
        self.assertTrue(finding["copyleft"])
        self.assertFalse(finding["unknown"])
        self.assertEqual(finding["licenses"], ["GPL-3.0-only"])
        self.assertEqual(finding["reason"], "copyleft license: GPL-3.0-only")

    def test_manifest_with_unknown_license_is_not_ok(self) -> None:
        report = checkDependencyLicenseRisk([{"name": "mystery", "version": "1.0.0"}])
        self.assertFalse(report["ok"])
        self.assertEqual(report["totals"]["unknown"], 1)
        [finding] = report["findings"]
        self.assertEqual(finding["tier"], "review")
        self.assertFalse(finding["copyleft"])
        self.assertTrue(finding["unknown"])
        self.assertEqual(finding["license"], "")
        self.assertEqual(finding["reason"], "no license declared")

    def test_review_finding_for_weak_copyleft(self) -> None:
        report = report_for([pkg("weak", "LGPL-2.1-only")])
        self.assertTrue(report["ok"])
        self.assertEqual(report["totals"]["review"], 1)
        self.assertEqual(report["totals"]["copyleft"], 1)
        self.assertEqual(report["totals"]["unknown"], 0)
        [finding] = report["findings"]
        self.assertEqual(finding["tier"], "review")
        self.assertTrue(finding["copyleft"])
        self.assertEqual(finding["reason"], "copyleft license: LGPL-2.1-only")

    def test_unknown_flags_include_unrecognised_and_malformed(self) -> None:
        for license in (
            "NOASSERTION", "Wat", "(MIT OR Apache-2.0", "SEE LICENSE IN LICENSE.md", "LicenseRef-Acme",
        ):
            with self.subTest(license=license):
                finding = finding_for("pkg", license)
                self.assertEqual(finding["tier"], "review")
                self.assertTrue(finding["unknown"])

    def test_dual_license_or_expression_resolves_to_allowed(self) -> None:
        finding = finding_for("dual", "GPL-3.0-only OR MIT")
        self.assertEqual(finding["tier"], "allowed")
        self.assertFalse(finding["copyleft"])
        self.assertEqual(finding["licenses"], ["GPL-3.0-only", "MIT"])
        self.assertIsNone(finding["reason"])

    def test_and_expression_lists_both_licenses(self) -> None:
        finding = finding_for("both", "mit AND (apache-2.0 OR bsd-3-clause)")
        self.assertEqual(finding["licenses"], ["Apache-2.0", "BSD-3-Clause", "MIT"])
        self.assertEqual(finding["tier"], "allowed")
        self.assertEqual(finding["license"], "mit AND (apache-2.0 OR bsd-3-clause)")

    def test_license_can_be_supplied_as_a_list(self) -> None:
        report = checkDependencyLicenseRisk([{"name": "multi", "licenses": ["GPL-3.0-only", "MIT"]}])
        self.assertTrue(report["ok"])
        finding = report["dependencies"][0]
        self.assertEqual(finding["tier"], "allowed")
        self.assertEqual(finding["licenses"], ["GPL-3.0-only", "MIT"])
        self.assertEqual(finding["license"], "GPL-3.0-only; MIT")

    def test_license_list_classification(self) -> None:
        self.assertEqual(finding_for("a", ["GPL-3.0-only", "LGPL-2.1-only"])["tier"], "review")
        self.assertEqual(finding_for("a", ["GPL-3.0-only", "Proprietary"])["tier"], "blocked")
        empty = finding_for("a", [])
        self.assertEqual(empty["tier"], "review")
        self.assertTrue(empty["unknown"])
        self.assertEqual(empty["reason"], "no license declared")

    def test_whitespace_is_trimmed(self) -> None:
        report = checkDependencyLicenseRisk([{"name": "  pkg  ", "license": "  mit  ", "version": " 1.0 "}])
        finding = report["dependencies"][0]
        self.assertEqual((finding["name"], finding["version"], finding["license"]), ("pkg", "1.0", "mit"))
        self.assertEqual(finding["tier"], "allowed")
        self.assertEqual(finding["licenses"], ["MIT"])

    def test_license_can_be_supplied_as_a_mapping(self) -> None:
        record = {"name": "obj", "license": {"type": "Apache-2.0"}}
        finding = checkDependencyLicenseRisk([record])["dependencies"][0]
        self.assertEqual(finding["tier"], "allowed")
        self.assertEqual(finding["licenses"], ["Apache-2.0"])

    def test_missing_version_defaults_to_empty_string(self) -> None:
        report = checkDependencyLicenseRisk([{"name": "no-version", "license": "MIT"}])
        self.assertEqual(report["dependencies"][0]["version"], "")

    def test_non_string_license_value_is_flagged_unknown(self) -> None:
        self.assertEqual(finding_for("weird", 42)["tier"], "review")
        self.assertTrue(finding_for("weird", 42)["unknown"])
        self.assertEqual(finding_for("weird", ["MIT", 42])["tier"], "allowed")

    def test_empty_manifest(self) -> None:
        report = checkDependencyLicenseRisk([])
        self.assertTrue(report["ok"])
        self.assertEqual(report["total"], 0)
        self.assertEqual(report["dependencies"], [])
        self.assertEqual(report["findings"], [])
        self.assertEqual(
            report["totals"], {"allowed": 0, "review": 0, "blocked": 0, "copyleft": 0, "unknown": 0}
        )

    def test_mapping_manifest_without_dependencies(self) -> None:
        report = checkDependencyLicenseRisk({"name": "root"})
        self.assertEqual(report["total"], 0)
        self.assertEqual(checkDependencyLicenseRisk({"dependencies": []}), report)

    def test_dependencies_are_sorted_case_insensitively(self) -> None:
        report = report_for(
            [
                pkg("zeta", "MIT", "1.0"),
                pkg("Alpha", "MIT", "2.0"),
                pkg("alpha", "MIT", "1.0"),
                pkg("Alpha", "MIT", "1.0"),
            ]
        )
        self.assertEqual(
            [(d["name"], d["version"]) for d in report["dependencies"]],
            [("Alpha", "1.0"), ("Alpha", "2.0"), ("alpha", "1.0"), ("zeta", "1.0")],
        )

    def test_findings_put_unknown_and_copyleft_first(self) -> None:
        report = report_for(
            [
                pkg("a-blocked", "Proprietary"),
                pkg("b-weak", "LGPL-2.1-only"),
                {"name": "c-missing", "version": "1.0.0"},
                pkg("d-strong", "GPL-3.0-only"),
                pkg("e-ok", "MIT"),
            ]
        )
        self.assertEqual(
            [f["name"] for f in report["findings"]],
            ["b-weak", "c-missing", "d-strong", "a-blocked"],
        )
        self.assertEqual(
            report["totals"], {"allowed": 1, "review": 2, "blocked": 2, "copyleft": 2, "unknown": 1}
        )

    def test_report_is_deterministic_for_any_input_order(self) -> None:
        records = [
            pkg("b|pipe", "GPL-3.0-only"),
            pkg("a", "MIT"),
            {"name": "c", "version": ""},
            pkg("d", "LGPL-2.1-only", "2.0"),
        ]
        first = report_for(records)
        self.assertEqual(first, report_for(list(reversed(records))))
        self.assertEqual(first, report_for(records))
        self.assertEqual(
            renderRiskReportJson(first), renderRiskReportJson(report_for(list(reversed(records))))
        )

    def test_report_is_json_serialisable(self) -> None:
        report = report_for([pkg("a", "MIT"), pkg("b", "GPL-3.0-only"), {"name": "c"}])
        text = renderRiskReportJson(report)
        self.assertEqual(json.loads(text), report)
        self.assertTrue(text.endswith("}\n"))

    def test_report_json_escapes_non_ascii(self) -> None:
        report = report_for([pkg("naïve", "Proprietary")])
        text = renderRiskReportJson(report)
        self.assertTrue(text.isascii())
        self.assertEqual(json.loads(text)["dependencies"][0]["name"], "naïve")

    def test_policy_overrides_tier_and_ignored_packages(self) -> None:
        report = report_for(
            [pkg("internal", "Proprietary"), pkg("other", "Proprietary")],
            policy={"tiers": {"Proprietary": "review"}, "ignored_packages": ["internal"]},
        )
        by_name = {d["name"]: d for d in report["dependencies"]}
        self.assertEqual(by_name["internal"]["tier"], "allowed")
        self.assertEqual(by_name["internal"]["reason"], "exempted by policy")
        self.assertEqual(by_name["other"]["tier"], "review")
        self.assertEqual(by_name["other"]["reason"], "review license: Proprietary")
        self.assertTrue(report["ok"])
        self.assertEqual(report["findings"], [by_name["other"]])

    def test_default_policy_is_not_mutated(self) -> None:
        before = json.dumps(DEFAULT_POLICY, sort_keys=True)
        report_for([pkg("a", "MIT")], policy={"tiers": {"MIT": "blocked"}})
        self.assertEqual(json.dumps(DEFAULT_POLICY, sort_keys=True), before)
        self.assertEqual(report_for([pkg("a", "MIT")])["dependencies"][0]["tier"], "allowed")

    def test_invalid_policy(self) -> None:
        with self.assertRaises(ValueError):
            report_for([], policy={"allow": ["MIT"]})
        with self.assertRaises(ValueError):
            report_for([], policy={"tiers": {"MIT": "free"}})
        with self.assertRaises(TypeError):
            report_for([], policy={"tiers": ["MIT"]})
        with self.assertRaises(TypeError):
            report_for([], policy={"ignored_packages": "internal"})
        with self.assertRaises(TypeError):
            report_for([], policy={"ignored_packages": [1]})
        with self.assertRaises(TypeError):
            report_for([], policy="MIT")
        with self.assertRaises(TypeError):
            report_for([], policy={"tiers": {"": "allowed"}})

    def test_invalid_manifest(self) -> None:
        with self.assertRaises(TypeError):
            checkDependencyLicenseRisk("MIT")
        with self.assertRaises(TypeError):
            checkDependencyLicenseRisk(["requests"])
        with self.assertRaises(TypeError):
            checkDependencyLicenseRisk({"dependencies": "MIT"})
        with self.assertRaises(TypeError):
            checkDependencyLicenseRisk({"dependencies": [{"name": "x", "license": b"MIT"}]})
        with self.assertRaises(ValueError):
            checkDependencyLicenseRisk([{"name": "  ", "license": "MIT"}])
        with self.assertRaises(ValueError):
            checkDependencyLicenseRisk([{"license": "MIT"}])
        with self.assertRaises(TypeError):
            checkDependencyLicenseRisk([{"name": "x", "version": 1.0, "license": "MIT"}])

    def test_report_keys(self) -> None:
        report = report_for([pkg("a", "MIT")])
        self.assertEqual(set(report), {"ok", "total", "totals", "dependencies", "findings"})
        self.assertEqual(
            set(report["dependencies"][0]),
            {"name", "version", "license", "licenses", "tier", "copyleft", "unknown", "reason"},
        )


class TestLicenseFinding(unittest.TestCase):
    def _finding(self) -> LicenseFinding:
        return LicenseFinding("pkg", "1.0", "MIT", ("MIT",), "allowed", False, False, None)

    def test_is_frozen(self) -> None:
        finding = self._finding()
        with self.assertRaises(dataclasses.FrozenInstanceError):
            finding.tier = "blocked"  # type: ignore[misc]

    def test_properties(self) -> None:
        self.assertTrue(self._finding().allowed)
        self.assertFalse(self._finding().blocked)
        blocked = LicenseFinding(
            "pkg", "1.0", "GPL-3.0-only", ("GPL-3.0-only",), "blocked", True, False, "no"
        )
        self.assertFalse(blocked.allowed)
        self.assertTrue(blocked.blocked)

    def test_to_dict(self) -> None:
        self.assertEqual(
            self._finding().to_dict(),
            {
                "name": "pkg",
                "version": "1.0",
                "license": "MIT",
                "licenses": ["MIT"],
                "tier": "allowed",
                "copyleft": False,
                "unknown": False,
                "reason": None,
            },
        )

    def test_tiers_order(self) -> None:
        self.assertEqual(TIERS, ("allowed", "review", "blocked"))


if __name__ == "__main__":
    unittest.main()
