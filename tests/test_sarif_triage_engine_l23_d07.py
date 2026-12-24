import json
import unittest
from datetime import date

from repo_ready.sarif_gate_l23_d07 import (
    BaselineError,
    GateConfig,
    evaluate_gate,
    load_baseline,
    merge_findings,
    render_markdown,
)
from repo_ready.sarif_normalizer_l23_d07 import SarifError, parse_sarif

TODAY = date(2026, 6, 1)


def result(rule="R1", level="error", text="Bad thing", uri="src/app.py", line=10):
    entry = {"ruleId": rule, "message": {"text": text}}
    if level is not None:
        entry["level"] = level
    if uri is not None:
        entry["locations"] = [
            {"physicalLocation": {"artifactLocation": {"uri": uri}, "region": {"startLine": line}}}
        ]
    return entry


def sarif(tool="tool-a", results=None):
    return {
        "version": "2.1.0",
        "runs": [{"tool": {"driver": {"name": tool}}, "results": results or []}],
    }


def baseline(*entries):
    return {"suppressions": list(entries)}


def suppression(fingerprint, expires="2026-12-31", reason="tracked in TICKET-1"):
    return {"fingerprint": fingerprint, "reason": reason, "expires": expires}


class TestParseSarif(unittest.TestCase):
    def test_normalizes_result_fields(self) -> None:
        [finding] = parse_sarif(json.dumps(sarif(results=[result(uri="./src\\app.py", text="Bad   thing\n")])))
        self.assertEqual(finding.rule_id, "R1")
        self.assertEqual(finding.level, "error")
        self.assertEqual(finding.message, "Bad thing")
        self.assertEqual(finding.path, "src/app.py")
        self.assertEqual(finding.start_line, 10)
        self.assertEqual(finding.tools, ("tool-a",))
        self.assertRegex(finding.fingerprint, r"^[0-9a-f]{64}$")

    def test_level_defaults_to_warning_and_location_is_optional(self) -> None:
        [finding] = parse_sarif(sarif(results=[result(level=None, uri=None)]))
        self.assertEqual(finding.level, "warning")
        self.assertEqual((finding.path, finding.start_line), ("", 0))

    def test_accepts_bytes_and_rule_object(self) -> None:
        entry = {"rule": {"id": "R9"}, "message": {"text": "m"}}
        [finding] = parse_sarif(json.dumps(sarif(results=[entry])).encode("utf-8"))
        self.assertEqual(finding.rule_id, "R9")

    def test_fingerprint_is_stable_and_ignores_tool_and_level(self) -> None:
        [a] = parse_sarif(sarif(tool="tool-a", results=[result(level="error")]))
        [b] = parse_sarif(sarif(tool="tool-b", results=[result(level="note", text=" Bad thing ")]))
        self.assertEqual(a.fingerprint, b.fingerprint)

    def test_fingerprint_distinguishes_rule_path_line_and_message(self) -> None:
        base = parse_sarif(sarif(results=[result()]))[0].fingerprint
        for variant in (result(rule="R2"), result(uri="src/other.py"), result(line=11), result(text="Other")):
            self.assertNotEqual(parse_sarif(sarif(results=[variant]))[0].fingerprint, base)

    def test_results_are_sorted_deterministically(self) -> None:
        results = [result(level="note", line=1), result(level="error", line=5), result(level="error", line=2)]
        findings = parse_sarif(sarif(results=results))
        self.assertEqual([(f.level, f.start_line) for f in findings], [("error", 2), ("error", 5), ("note", 1)])
        self.assertEqual(findings, parse_sarif(sarif(results=list(reversed(results)))))


class TestMalformedSarif(unittest.TestCase):
    def assert_rejected(self, log) -> None:
        with self.assertRaises(SarifError):
            parse_sarif(log)

    def test_invalid_json(self) -> None:
        self.assert_rejected("{not json")
        self.assert_rejected(b"\xff\xfe")

    def test_top_level_structure(self) -> None:
        self.assert_rejected("[]")
        self.assert_rejected({"version": "2.0.0", "runs": []})
        self.assert_rejected({"runs": []})
        self.assert_rejected({"version": "2.1.0"})
        self.assert_rejected({"version": "2.1.0", "runs": {}})

    def test_missing_run_fields(self) -> None:
        self.assert_rejected({"version": "2.1.0", "runs": ["run"]})
        self.assert_rejected({"version": "2.1.0", "runs": [{"results": []}]})
        self.assert_rejected({"version": "2.1.0", "runs": [{"tool": {"driver": {}}, "results": []}]})
        self.assert_rejected({"version": "2.1.0", "runs": [{"tool": {"driver": {"name": "t"}}}]})

    def test_missing_result_fields(self) -> None:
        self.assert_rejected(sarif(results=["result"]))
        self.assert_rejected(sarif(results=[{"message": {"text": "m"}}]))
        self.assert_rejected(sarif(results=[{"ruleId": "R1"}]))
        self.assert_rejected(sarif(results=[{"ruleId": "R1", "message": {"text": "  "}}]))
        self.assert_rejected(sarif(results=[result(level="critical")]))

    def test_malformed_locations(self) -> None:
        self.assert_rejected(sarif(results=[dict(result(), locations={})]))
        self.assert_rejected(sarif(results=[dict(result(), locations=[{"physicalLocation": {}}])]))
        bad_line = {"physicalLocation": {"artifactLocation": {"uri": "a.py"}, "region": {"startLine": "3"}}}
        self.assert_rejected(sarif(results=[dict(result(), locations=[bad_line])]))


class TestMergeFindings(unittest.TestCase):
    def test_deduplicates_across_tools_keeping_most_severe_level(self) -> None:
        a = parse_sarif(sarif(tool="tool-b", results=[result(level="note"), result(rule="R2")]))
        b = parse_sarif(sarif(tool="tool-a", results=[result(level="error")]))
        merged = merge_findings(a, b)
        self.assertEqual(len(merged), 2)
        duplicate = next(f for f in merged if f.rule_id == "R1")
        self.assertEqual(duplicate.level, "error")
        self.assertEqual(duplicate.tools, ("tool-a", "tool-b"))

    def test_merge_is_order_independent(self) -> None:
        a = parse_sarif(sarif(tool="tool-a", results=[result(), result(line=3)]))
        b = parse_sarif(sarif(tool="tool-b", results=[result(level="warning")]))
        self.assertEqual(merge_findings(a, b), merge_findings(b, a))


class TestBaseline(unittest.TestCase):
    def test_loads_valid_baseline(self) -> None:
        loaded = load_baseline(baseline(suppression("a" * 64, expires="2026-07-01")))
        self.assertEqual(loaded["a" * 64].expires, date(2026, 7, 1))

    def test_rejects_malformed_baseline(self) -> None:
        bad = [
            [],
            {},
            baseline("entry"),
            baseline(suppression("A" * 64)),
            baseline(suppression("abc")),
            baseline(suppression("a" * 64, reason="")),
            baseline(suppression("a" * 64, expires="2026-13-01")),
            baseline(suppression("a" * 64, expires=None)),
            baseline(suppression("a" * 64), suppression("a" * 64)),
        ]
        for data in bad:
            with self.subTest(data=data), self.assertRaises(BaselineError):
                load_baseline(data)


class TestEvaluateGate(unittest.TestCase):
    def setUp(self) -> None:
        self.findings = parse_sarif(
            sarif(
                results=[
                    result(rule="E1", level="error"),
                    result(rule="W1", level="warning"),
                    result(rule="N1", level="note"),
                    result(rule="X1", level="none"),
                ]
            )
        )
        self.by_rule = {f.rule_id: f for f in self.findings}

    def test_counts_active_findings_and_fails_on_error_by_default(self) -> None:
        outcome = evaluate_gate(self.findings, {}, GateConfig(), TODAY)
        self.assertFalse(outcome.passed)
        self.assertEqual(outcome.counts, {"error": 1, "warning": 1, "note": 1})
        self.assertEqual(outcome.violations, ("1 active error finding(s) exceed the cap of 0",))

    def test_passes_at_cap_and_fails_above(self) -> None:
        self.assertTrue(evaluate_gate(self.findings, {}, GateConfig(1, 1, 1), TODAY).passed)
        failing = evaluate_gate(self.findings, {}, GateConfig(max_errors=1, max_warnings=0, max_notes=0), TODAY)
        self.assertFalse(failing.passed)
        self.assertEqual(len(failing.violations), 2)

    def test_none_cap_is_unlimited(self) -> None:
        config = GateConfig(max_errors=None, max_warnings=None, max_notes=None)
        self.assertTrue(evaluate_gate(self.findings, {}, config, TODAY).passed)

    def test_rejects_invalid_caps(self) -> None:
        for bad in (-1, 1.5, True, "1"):
            with self.subTest(cap=bad), self.assertRaises(ValueError):
                GateConfig(max_errors=bad)

    def test_active_suppression_hides_finding(self) -> None:
        error = self.by_rule["E1"]
        suppressions = load_baseline(baseline(suppression(error.fingerprint, expires="2026-06-01")))
        outcome = evaluate_gate(self.findings, suppressions, GateConfig(), TODAY)
        self.assertTrue(outcome.passed)
        self.assertEqual(outcome.suppressed, (error,))
        self.assertEqual(outcome.expired, ())
        self.assertNotIn(error, outcome.active)

    def test_expired_suppression_fails_gate_as_active(self) -> None:
        error = self.by_rule["E1"]
        suppressions = load_baseline(baseline(suppression(error.fingerprint, expires="2026-05-31")))
        outcome = evaluate_gate(self.findings, suppressions, GateConfig(), TODAY)
        self.assertFalse(outcome.passed)
        self.assertEqual(outcome.expired, (error,))
        self.assertIn(error, outcome.active)
        self.assertEqual(outcome.suppressed, ())

    def test_unmatched_suppression_is_ignored(self) -> None:
        suppressions = load_baseline(baseline(suppression("f" * 64)))
        outcome = evaluate_gate(self.findings, suppressions, GateConfig(max_errors=1), TODAY)
        self.assertTrue(outcome.passed)
        self.assertEqual(outcome.suppressed, ())


class TestRenderMarkdown(unittest.TestCase):
    def test_renders_deterministic_summary(self) -> None:
        findings = parse_sarif(sarif(results=[result(rule="E1", text="a | b"), result(rule="W1", level="warning")]))
        suppressions = load_baseline(baseline(suppression(findings[1].fingerprint, expires="2026-01-01")))
        outcome = evaluate_gate(findings, suppressions, GateConfig(), TODAY)
        rendered = render_markdown(outcome)
        self.assertEqual(rendered, render_markdown(evaluate_gate(list(reversed(findings)), suppressions, GateConfig(), TODAY)))
        self.assertEqual(
            rendered,
            "\n".join(
                [
                    "## SARIF gate: FAILED",
                    "",
                    "| Level | Active |",
                    "| --- | ---: |",
                    "| error | 1 |",
                    "| warning | 1 |",
                    "| note | 0 |",
                    "",
                    "Suppressed: 0, expired suppressions: 1",
                    "",
                    "### Violations",
                    "",
                    "- 1 active error finding(s) exceed the cap of 0",
                    "",
                    "### Active findings",
                    "",
                    "| Level | Rule | Location | Tools | Message |",
                    "| --- | --- | --- | --- | --- |",
                    "| error | `E1` | src/app.py:10 | tool-a | a \\| b |",
                    "| warning | `W1` | src/app.py:10 | tool-a | Bad thing (suppression expired) |",
                ]
            )
            + "\n",
        )

    def test_passing_summary_has_no_finding_sections(self) -> None:
        outcome = evaluate_gate([], {}, GateConfig(), TODAY)
        rendered = render_markdown(outcome)
        self.assertTrue(rendered.startswith("## SARIF gate: PASSED\n"))
        self.assertNotIn("### Active findings", rendered)


if __name__ == "__main__":
    unittest.main()
