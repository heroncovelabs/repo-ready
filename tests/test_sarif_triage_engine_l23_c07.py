import copy
import json
import unittest
from datetime import date

from repo_ready.sarif_gate_l23_c07 import (
    GateThresholds,
    Suppression,
    evaluate_gate,
    merge_findings,
    merge_logs,
    parse_baseline,
    render_markdown,
)
from repo_ready.sarif_normalizer_l23_c07 import (
    SarifError,
    fingerprint,
    normalize_sarif,
    parse_sarif,
)

TODAY = date(2026, 12, 24)


def result(rule="R1", level="warning", text="bad thing", uri="src/app.py", line=3):
    entry = {"ruleId": rule, "message": {"text": text}}
    if level is not None:
        entry["level"] = level
    if uri is not None:
        location = {"artifactLocation": {"uri": uri}}
        if line is not None:
            location["region"] = {"startLine": line}
        entry["locations"] = [{"physicalLocation": location}]
    return entry


def log(*results, tool="scanner", rules=None):
    driver = {"name": tool}
    if rules is not None:
        driver["rules"] = rules
    return {"version": "2.1.0", "runs": [{"tool": {"driver": driver}, "results": list(results)}]}


class TestNormalize(unittest.TestCase):
    def test_parses_json_into_finding(self) -> None:
        (finding,) = parse_sarif(json.dumps(log(result())))
        self.assertEqual(finding.rule_id, "R1")
        self.assertEqual(finding.level, "warning")
        self.assertEqual(finding.message, "bad thing")
        self.assertEqual(finding.path, "src/app.py")
        self.assertEqual(finding.line, 3)
        self.assertEqual(finding.tools, ("scanner",))
        self.assertRegex(finding.fingerprint, r"^[0-9a-f]{64}$")

    def test_level_falls_back_to_rule_default_then_warning(self) -> None:
        rules = [{"id": "R1", "defaultConfiguration": {"level": "error"}}]
        findings = normalize_sarif(log(result("R1", level=None), result("R2", level=None), rules=rules))
        self.assertEqual({f.rule_id: f.level for f in findings}, {"R1": "error", "R2": "warning"})

    def test_rule_id_from_rule_reference(self) -> None:
        entry = result()
        del entry["ruleId"]
        entry["rule"] = {"id": "R9"}
        self.assertEqual(normalize_sarif(log(entry))[0].rule_id, "R9")

    def test_result_without_locations_has_empty_path(self) -> None:
        (finding,) = normalize_sarif(log(result(uri=None)))
        self.assertEqual((finding.path, finding.line), ("", None))

    def test_fingerprint_is_stable_across_tool_line_and_formatting(self) -> None:
        a = normalize_sarif(log(result(line=3), tool="a"))[0]
        b = normalize_sarif(log(result(text="bad   thing", uri="./src/app.py", line=90), tool="b"))[0]
        self.assertEqual(a.fingerprint, b.fingerprint)
        self.assertEqual(a.fingerprint, fingerprint("R1", "src/app.py", "bad thing"))

    def test_fingerprint_distinguishes_rule_path_and_message(self) -> None:
        base = fingerprint("R1", "a.py", "msg")
        self.assertNotEqual(base, fingerprint("R2", "a.py", "msg"))
        self.assertNotEqual(base, fingerprint("R1", "b.py", "msg"))
        self.assertNotEqual(base, fingerprint("R1", "a.py", "other"))

    def test_windows_and_file_uris_are_normalized(self) -> None:
        paths = [f.path for f in normalize_sarif(log(result(uri="src\\a.py"), result(uri="file://src/b.py")))]
        self.assertEqual(paths, ["src/a.py", "src/b.py"])

    def test_findings_are_sorted_most_severe_first(self) -> None:
        findings = normalize_sarif(log(result("N", "note"), result("E", "error"), result("W", "warning")))
        self.assertEqual([f.rule_id for f in findings], ["E", "W", "N"])


class TestMalformedSarif(unittest.TestCase):
    def assert_rejected(self, document) -> None:
        with self.assertRaises(SarifError):
            normalize_sarif(document)

    def test_invalid_json(self) -> None:
        with self.assertRaises(SarifError):
            parse_sarif("{not json")

    def test_non_object_log(self) -> None:
        self.assert_rejected([])

    def test_wrong_or_missing_version(self) -> None:
        for version in ("2.0.0", None):
            document = log(result())
            document["version"] = version
            self.assert_rejected(document)

    def test_missing_runs(self) -> None:
        self.assert_rejected({"version": "2.1.0"})

    def test_run_not_object(self) -> None:
        self.assert_rejected({"version": "2.1.0", "runs": ["run"]})

    def test_missing_tool_driver_name(self) -> None:
        for tool in ({}, {"driver": {}}, {"driver": {"name": " "}}):
            document = log(result())
            document["runs"][0]["tool"] = tool
            self.assert_rejected(document)

    def test_missing_results(self) -> None:
        document = log()
        del document["runs"][0]["results"]
        self.assert_rejected(document)

    def test_result_missing_rule_id(self) -> None:
        entry = result()
        del entry["ruleId"]
        self.assert_rejected(log(entry))

    def test_result_missing_message_text(self) -> None:
        for message in (None, {}, {"text": ""}):
            entry = result()
            entry["message"] = message
            self.assert_rejected(log(entry))

    def test_unknown_level(self) -> None:
        self.assert_rejected(log(result(level="critical")))
        self.assert_rejected(log(result(level=None), rules=[{"id": "R1", "defaultConfiguration": {"level": "x"}}]))

    def test_bad_location(self) -> None:
        missing_uri = result()
        missing_uri["locations"][0]["physicalLocation"]["artifactLocation"] = {}
        bad_line = result(line=0)
        self.assert_rejected(log(missing_uri))
        self.assert_rejected(log(bad_line))
        self.assert_rejected(log(result(line="3")))

    def test_one_bad_run_rejects_whole_log(self) -> None:
        document = log(result())
        document["runs"].append({"tool": {"driver": {"name": "x"}}})
        self.assert_rejected(document)


class TestDeduplication(unittest.TestCase):
    def test_same_issue_from_two_tools_merges(self) -> None:
        findings = merge_logs(
            [log(result(level="note", line=8), tool="beta"), log(result(level="error", line=5), tool="alpha")]
        )
        self.assertEqual(len(findings), 1)
        merged = findings[0]
        self.assertEqual(merged.tools, ("alpha", "beta"))
        self.assertEqual(merged.level, "error")
        self.assertEqual(merged.line, 5)

    def test_distinct_issues_are_kept(self) -> None:
        findings = merge_logs([log(result("R1"), result("R2"), result("R1", uri="other.py"))])
        self.assertEqual(len(findings), 3)

    def test_merge_is_order_independent(self) -> None:
        first = normalize_sarif(log(result("R1"), result("R2", "error"), tool="a"))
        second = normalize_sarif(log(result("R1", line=1), tool="b"))
        self.assertEqual(merge_findings(first + second), merge_findings(second + first))


class TestBaseline(unittest.TestCase):
    def entry(self, **overrides):
        data = {"fingerprint": "a" * 64, "reason": "accepted risk", "expires": "2027-01-31"}
        data.update(overrides)
        return data

    def test_parses_suppressions(self) -> None:
        (suppression,) = parse_baseline({"suppressions": [self.entry()]})
        self.assertEqual(suppression, Suppression("a" * 64, "accepted risk", date(2027, 1, 31)))

    def test_rejects_malformed_baselines(self) -> None:
        bad = [
            None,
            {},
            {"suppressions": ["x"]},
            {"suppressions": [self.entry(fingerprint="xyz")]},
            {"suppressions": [self.entry(reason="")]},
            {"suppressions": [self.entry(expires=None)]},
            {"suppressions": [self.entry(expires="next week")]},
            {"suppressions": [self.entry(), self.entry()]},
        ]
        for data in bad:
            with self.subTest(data=data), self.assertRaises(SarifError):
                parse_baseline(data)


class TestGate(unittest.TestCase):
    def setUp(self) -> None:
        self.findings = merge_logs(
            [log(result("E1", "error"), result("W1", "warning"), result("W2", "warning"), result("N1", "note"))]
        )
        self.error_fp = next(f.fingerprint for f in self.findings if f.rule_id == "E1")

    def test_default_thresholds_fail_on_any_error(self) -> None:
        gate = evaluate_gate(self.findings, [], GateThresholds(), today=TODAY)
        self.assertFalse(gate.passed)
        self.assertEqual(gate.counts, {"error": 1, "warning": 2, "note": 1})
        self.assertEqual(gate.violations, ("error: 1 active finding(s) exceed cap of 0",))

    def test_passes_when_counts_within_caps(self) -> None:
        gate = evaluate_gate(self.findings, [], GateThresholds(error=1, warning=2, note=1), today=TODAY)
        self.assertTrue(gate.passed)
        self.assertEqual(gate.violations, ())

    def test_each_cap_is_enforced(self) -> None:
        for thresholds, level in (
            (GateThresholds(error=None, warning=1), "warning"),
            (GateThresholds(error=None, note=0), "note"),
        ):
            gate = evaluate_gate(self.findings, [], thresholds, today=TODAY)
            self.assertFalse(gate.passed)
            self.assertEqual(len(gate.violations), 1)
            self.assertTrue(gate.violations[0].startswith(level))

    def test_level_none_is_never_gated(self) -> None:
        findings = merge_logs([log(result(level="none"))])
        gate = evaluate_gate(findings, [], GateThresholds(error=0, warning=0, note=0), today=TODAY)
        self.assertTrue(gate.passed)

    def test_invalid_thresholds_rejected(self) -> None:
        for kwargs in ({"error": -1}, {"warning": 1.5}, {"note": True}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                GateThresholds(**kwargs)

    def test_active_suppression_hides_finding(self) -> None:
        suppression = Suppression(self.error_fp, "false positive", TODAY)
        gate = evaluate_gate(self.findings, [suppression], GateThresholds(error=0), today=TODAY)
        self.assertTrue(gate.passed)
        self.assertEqual([f.rule_id for f in gate.suppressed], ["E1"])
        self.assertEqual(gate.expired, ())

    def test_expired_suppression_counts_as_active_and_fails(self) -> None:
        suppression = Suppression(self.error_fp, "false positive", date(2026, 12, 23))
        gate = evaluate_gate(self.findings, [suppression], GateThresholds(error=0), today=TODAY)
        self.assertFalse(gate.passed)
        self.assertEqual(gate.counts["error"], 1)
        self.assertEqual(gate.suppressed, ())
        self.assertEqual(gate.expired, (suppression,))

    def test_unmatched_suppression_has_no_effect(self) -> None:
        gate = evaluate_gate(self.findings, [Suppression("b" * 64, "x", TODAY)], GateThresholds(), today=TODAY)
        self.assertEqual(len(gate.active), 4)
        self.assertEqual(gate.expired, ())


class TestMarkdown(unittest.TestCase):
    def test_render_is_deterministic_and_complete(self) -> None:
        logs = [log(result("E1", "error", text="a | b"), tool="z"), log(result("W1"), tool="y")]
        findings = merge_logs(logs)
        expired_fp = next(f.fingerprint for f in findings if f.rule_id == "W1")
        suppressions = [Suppression(expired_fp, "old", date(2026, 1, 1))]
        gate = evaluate_gate(findings, suppressions, GateThresholds(), today=TODAY)
        reversed_gate = evaluate_gate(
            merge_logs(reversed(copy.deepcopy(logs))), suppressions, GateThresholds(), today=TODAY
        )
        markdown = render_markdown(gate)
        self.assertEqual(markdown, render_markdown(reversed_gate))
        self.assertTrue(markdown.startswith("## SARIF gate: FAIL\n"))
        self.assertIn("| error | 1 | 0 |", markdown)
        self.assertIn("| warning | 1 | unlimited |", markdown)
        self.assertIn("- error: 1 active finding(s) exceed cap of 0", markdown)
        self.assertIn(f"- `{expired_fp[:12]}` expired 2026-01-01: old", markdown)
        self.assertIn("| error | E1 | src/app.py:3 | z | a \\| b |", markdown)
        self.assertLess(markdown.index("| E1 |"), markdown.index("| W1 |"))

    def test_render_passing_gate_has_no_findings_section(self) -> None:
        gate = evaluate_gate([], [], GateThresholds(), today=TODAY)
        markdown = render_markdown(gate)
        self.assertTrue(markdown.startswith("## SARIF gate: PASS\n"))
        self.assertNotIn("### Active findings", markdown)


if __name__ == "__main__":
    unittest.main()
