import json
import unittest

from repo_ready.models import FAIL, PASS, SKIP, WARN, Finding, Report
from repo_ready.sarif_report import SARIF_SCHEMA, render_sarif


def sample_report() -> dict:
    return Report(
        projects=("pkg/a",),
        test_commands=("SECRET_TOKEN=abc123 python -m pytest -q",),
        findings=(
            Finding("lock.missing", WARN, "no lockfile", ("pkg/b/pyproject.toml",)),
            Finding("deps.unpinned", FAIL, "unpinned dependency", ("z.txt", "a.txt")),
            Finding("deps.unpinned", WARN, "loosely pinned dependency", ("b.txt",)),
            Finding("tests.found", PASS, "tests detected"),
            Finding("repeat.skipped", SKIP, "repeat not run"),
        ),
        contract={"token": "hunter2"},
    ).to_dict()


def run_of(log: dict) -> dict:
    return log["runs"][0]


class TestStructure(unittest.TestCase):
    def test_top_level_log(self) -> None:
        log = render_sarif(sample_report())
        self.assertEqual(log["$schema"], SARIF_SCHEMA)
        self.assertEqual(log["version"], "2.1.0")
        self.assertEqual(len(log["runs"]), 1)
        driver = run_of(log)["tool"]["driver"]
        self.assertEqual(driver["name"], "repo-ready")
        self.assertEqual(driver["version"], "0.3.0")

    def test_custom_tool_version(self) -> None:
        driver = run_of(render_sarif({}, tool_version="9.9.9"))["tool"]["driver"]
        self.assertEqual(driver["version"], "9.9.9")

    def test_output_is_json_serializable(self) -> None:
        log = render_sarif(sample_report())
        self.assertEqual(json.loads(json.dumps(log)), log)


class TestRules(unittest.TestCase):
    def test_rules_deduplicated_and_sorted(self) -> None:
        rules = run_of(render_sarif(sample_report()))["tool"]["driver"]["rules"]
        self.assertEqual(
            [rule["id"] for rule in rules],
            ["deps.unpinned", "lock.missing", "repeat.skipped", "tests.found"],
        )

    def test_rule_takes_most_severe_finding(self) -> None:
        rules = run_of(render_sarif(sample_report()))["tool"]["driver"]["rules"]
        deps = rules[0]
        self.assertEqual(deps["defaultConfiguration"], {"level": "error"})
        self.assertEqual(deps["shortDescription"], {"text": "unpinned dependency"})

    def test_results_reference_rules_by_index(self) -> None:
        run = run_of(render_sarif(sample_report()))
        rules = run["tool"]["driver"]["rules"]
        self.assertEqual(len(run["results"]), 5)
        for result in run["results"]:
            self.assertEqual(rules[result["ruleIndex"]]["id"], result["ruleId"])


class TestSeverityMapping(unittest.TestCase):
    def level_for(self, severity: object) -> str:
        report = {"findings": [{"id": "x", "severity": severity, "message": "m"}]}
        return run_of(render_sarif(report))["results"][0]["level"]

    def test_known_severities(self) -> None:
        self.assertEqual(self.level_for(FAIL), "error")
        self.assertEqual(self.level_for(WARN), "warning")
        self.assertEqual(self.level_for(SKIP), "note")
        self.assertEqual(self.level_for(PASS), "none")

    def test_severity_is_case_insensitive(self) -> None:
        self.assertEqual(self.level_for(" fail "), "error")

    def test_unknown_or_missing_severity_defaults_to_warning(self) -> None:
        self.assertEqual(self.level_for("CRITICAL"), "warning")
        self.assertEqual(self.level_for(None), "warning")
        self.assertEqual(self.level_for(["FAIL"]), "warning")


class TestLocations(unittest.TestCase):
    def test_evidence_becomes_sorted_artifact_uris(self) -> None:
        results = run_of(render_sarif(sample_report()))["results"]
        locations = results[0]["locations"]
        self.assertEqual(
            [loc["physicalLocation"]["artifactLocation"] for loc in locations],
            [{"uri": "a.txt", "uriBaseId": "%SRCROOT%"}, {"uri": "z.txt", "uriBaseId": "%SRCROOT%"}],
        )

    def test_repository_level_finding_has_no_locations(self) -> None:
        results = run_of(render_sarif(sample_report()))["results"]
        by_rule = {r["ruleId"]: r for r in results}
        self.assertNotIn("locations", by_rule["tests.found"])

    def test_string_evidence_and_windows_separators(self) -> None:
        report = {"findings": [{"id": "x", "severity": WARN, "message": "m", "evidence": "a\\b.txt"}]}
        result = run_of(render_sarif(report))["results"][0]
        uri = result["locations"][0]["physicalLocation"]["artifactLocation"]["uri"]
        self.assertEqual(uri, "a/b.txt")

    def test_unsafe_and_malformed_paths_are_dropped(self) -> None:
        evidence = ["/etc/passwd", "C:\\Users\\me\\key.pem", "../outside", "", ".", 42, None, "ok.txt"]
        report = {"findings": [{"id": "x", "severity": WARN, "message": "m", "evidence": evidence}]}
        result = run_of(render_sarif(report))["results"][0]
        self.assertEqual(
            [loc["physicalLocation"]["artifactLocation"]["uri"] for loc in result["locations"]],
            ["ok.txt"],
        )


class TestDeterminism(unittest.TestCase):
    def test_same_input_same_output(self) -> None:
        self.assertEqual(render_sarif(sample_report()), render_sarif(sample_report()))

    def test_finding_order_does_not_matter(self) -> None:
        report = sample_report()
        shuffled = dict(report, findings=list(reversed(report["findings"])))
        self.assertEqual(
            json.dumps(render_sarif(report), sort_keys=True),
            json.dumps(render_sarif(shuffled), sort_keys=True),
        )

    def test_duplicate_findings_collapse(self) -> None:
        finding = {"id": "x", "severity": WARN, "message": "m", "evidence": ["b", "a"]}
        same = {"id": "x", "severity": WARN, "message": "m", "evidence": ["a", "b", "a"]}
        results = run_of(render_sarif({"findings": [finding, same]}))["results"]
        self.assertEqual(len(results), 1)

    def test_fingerprints_are_stable_and_distinct(self) -> None:
        results = run_of(render_sarif(sample_report()))["results"]
        prints = [r["partialFingerprints"]["repoReadyFinding/v1"] for r in results]
        self.assertEqual(len(set(prints)), len(prints))
        again = run_of(render_sarif(sample_report()))["results"]
        self.assertEqual(prints, [r["partialFingerprints"]["repoReadyFinding/v1"] for r in again])


class TestEdgeCases(unittest.TestCase):
    def test_empty_report(self) -> None:
        run = run_of(render_sarif({}))
        self.assertEqual(run["results"], [])
        self.assertEqual(run["tool"]["driver"]["rules"], [])

    def test_malformed_findings_container(self) -> None:
        for findings in (None, "FAIL", 7, {"id": "x"}, b"x"):
            with self.subTest(findings=findings):
                self.assertEqual(run_of(render_sarif({"findings": findings}))["results"], [])

    def test_malformed_finding_entries_are_skipped(self) -> None:
        report = {"findings": [None, "x", 3, ["id"], {"id": "ok", "severity": FAIL, "message": "m"}]}
        results = run_of(render_sarif(report))["results"]
        self.assertEqual([r["ruleId"] for r in results], ["ok"])

    def test_missing_id_and_message_get_fallbacks(self) -> None:
        results = run_of(render_sarif({"findings": [{"severity": FAIL, "message": "  "}]}))["results"]
        self.assertEqual(results[0]["ruleId"], "repo-ready.unknown")
        self.assertEqual(results[0]["message"], {"text": "repo-ready.unknown"})

    def test_unrelated_report_fields_do_not_leak(self) -> None:
        serialized = json.dumps(render_sarif(sample_report()))
        for secret in ("SECRET_TOKEN", "abc123", "hunter2", "pkg/a"):
            self.assertNotIn(secret, serialized)

    def test_non_mapping_report_raises_type_error(self) -> None:
        for report in (None, [], "report"):
            with self.subTest(report=report):
                with self.assertRaises(TypeError):
                    render_sarif(report)  # type: ignore[arg-type]

    def test_invalid_tool_version_raises_value_error(self) -> None:
        for version in ("", "   ", None, 3):
            with self.subTest(version=version):
                with self.assertRaises(ValueError):
                    render_sarif({}, tool_version=version)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
