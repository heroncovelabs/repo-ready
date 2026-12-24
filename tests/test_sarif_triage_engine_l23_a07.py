import json
import unittest
from datetime import date

from repo_ready.sarif_gate_l23_a07 import (
    BaselineError,
    GateThresholds,
    apply_baseline,
    deduplicate,
    evaluate_gate,
    merge_sarif,
    parse_baseline,
    render_markdown,
)
from repo_ready.sarif_normalizer_l23_a07 import SarifError, fingerprint, parse_sarif

TODAY = date(2026, 6, 15)


def result(
    rule: str = "PY001",
    level: str | None = "error",
    message: str = "Unsafe call",
    uri: str = "src/app.py",
    line: int = 10,
) -> dict:
    entry = {
        "ruleId": rule,
        "message": {"text": message},
        "locations": [
            {
                "physicalLocation": {
                    "artifactLocation": {"uri": uri},
                    "region": {"startLine": line},
                }
            }
        ],
    }
    if level is not None:
        entry["level"] = level
    return entry


def sarif(tool: str, *results: dict) -> dict:
    return {
        "version": "2.1.0",
        "runs": [{"tool": {"driver": {"name": tool}}, "results": list(results)}],
    }


def suppression(fp: str, expires: str = "2026-12-31", reason: str = "tracked") -> dict:
    return {"fingerprint": fp, "expires": expires, "reason": reason}


class TestParseSarif(unittest.TestCase):
    def test_normalizes_result_fields(self) -> None:
        doc = sarif("lint", result(uri="file://./src\\app.py", message="Unsafe \n  call"))
        (finding,) = parse_sarif(json.dumps(doc))
        self.assertEqual(finding.tool, "lint")
        self.assertEqual(finding.rule_id, "PY001")
        self.assertEqual(finding.level, "error")
        self.assertEqual(finding.message, "Unsafe call")
        self.assertEqual(finding.path, "src/app.py")
        self.assertEqual(finding.start_line, 10)
        self.assertRegex(finding.fingerprint, r"^[0-9a-f]{64}$")

    def test_level_defaults_to_warning(self) -> None:
        (finding,) = parse_sarif(sarif("lint", result(level=None)))
        self.assertEqual(finding.level, "warning")

    def test_rule_id_from_rule_reference(self) -> None:
        entry = result()
        del entry["ruleId"]
        entry["rule"] = {"id": "PY002"}
        (finding,) = parse_sarif(sarif("lint", entry))
        self.assertEqual(finding.rule_id, "PY002")

    def test_result_without_locations(self) -> None:
        entry = result()
        del entry["locations"]
        (finding,) = parse_sarif(sarif("lint", entry))
        self.assertEqual((finding.path, finding.start_line), ("", 0))

    def test_fingerprint_is_stable_and_content_based(self) -> None:
        a = parse_sarif(sarif("tool-a", result()))[0]
        b = parse_sarif(sarif("tool-b", result(uri="./src/app.py", message=" Unsafe  call ")))[0]
        self.assertEqual(a.fingerprint, b.fingerprint)
        self.assertEqual(a.fingerprint, fingerprint("PY001", "src/app.py", 10, "Unsafe call"))
        for changed in (result(rule="PY002"), result(uri="src/b.py"), result(line=11),
                        result(message="Other")):
            self.assertNotEqual(parse_sarif(sarif("tool-a", changed))[0].fingerprint, a.fingerprint)

    def test_empty_results_are_allowed(self) -> None:
        self.assertEqual(parse_sarif(sarif("lint")), [])


class TestMalformedSarif(unittest.TestCase):
    def assert_rejected(self, document: object, fragment: str) -> None:
        with self.assertRaises(SarifError) as ctx:
            parse_sarif(document)
        self.assertIn(fragment, str(ctx.exception))

    def test_invalid_json(self) -> None:
        self.assert_rejected("{not json", "not valid JSON")

    def test_top_level_not_object(self) -> None:
        self.assert_rejected("[]", "$ must be an object")

    def test_wrong_or_missing_version(self) -> None:
        doc = sarif("lint")
        doc["version"] = "2.0.0"
        self.assert_rejected(doc, "$.version")
        del doc["version"]
        self.assert_rejected(doc, "$.version")

    def test_missing_runs(self) -> None:
        self.assert_rejected({"version": "2.1.0"}, "$.runs must be an array")

    def test_missing_tool_driver_name(self) -> None:
        doc = sarif("lint")
        del doc["runs"][0]["tool"]["driver"]["name"]
        self.assert_rejected(doc, "$.runs[0].tool.driver.name")
        del doc["runs"][0]["tool"]
        self.assert_rejected(doc, "$.runs[0].tool must be an object")

    def test_missing_results(self) -> None:
        doc = sarif("lint")
        del doc["runs"][0]["results"]
        self.assert_rejected(doc, "$.runs[0].results must be an array")

    def test_result_missing_rule_id(self) -> None:
        entry = result()
        del entry["ruleId"]
        self.assert_rejected(sarif("lint", entry), "$.runs[0].results[0].ruleId")

    def test_result_missing_message_text(self) -> None:
        entry = result()
        entry["message"] = {"markdown": "x"}
        self.assert_rejected(sarif("lint", entry), "$.runs[0].results[0].message.text")
        del entry["message"]
        self.assert_rejected(sarif("lint", entry), "$.runs[0].results[0].message")

    def test_invalid_level(self) -> None:
        self.assert_rejected(sarif("lint", result(level="critical")), "level must be one of")

    def test_invalid_location(self) -> None:
        entry = result()
        del entry["locations"][0]["physicalLocation"]["artifactLocation"]["uri"]
        self.assert_rejected(sarif("lint", entry), "artifactLocation.uri")
        self.assert_rejected(sarif("lint", result(line=-1)), "startLine")

    def test_result_not_object(self) -> None:
        self.assert_rejected(sarif("lint", "oops"), "$.runs[0].results[0] must be an object")

    def test_merge_fails_closed_on_any_bad_document(self) -> None:
        with self.assertRaises(SarifError):
            merge_sarif([sarif("lint", result()), {"version": "2.1.0", "runs": {}}])


class TestDeduplication(unittest.TestCase):
    def test_same_finding_from_multiple_tools_collapses(self) -> None:
        merged = merge_sarif(
            [
                sarif("semgrep", result(level="warning")),
                sarif("bandit", result(level="error"), result(rule="PY009", level="note", line=3)),
                sarif("semgrep", result(level="note")),
            ]
        )
        self.assertEqual(len(merged), 2)
        first = merged[0]
        self.assertEqual(first.rule_id, "PY001")
        self.assertEqual(first.level, "error")
        self.assertEqual(first.tools, ("bandit", "semgrep"))

    def test_order_independent(self) -> None:
        docs = [
            sarif("a", result(rule="R1", level="note", uri="z.py")),
            sarif("b", result(rule="R2", level="warning", uri="a.py")),
            sarif("c", result(rule="R3", level="error", uri="m.py")),
        ]
        forward = merge_sarif(docs)
        self.assertEqual(forward, merge_sarif(reversed(docs)))
        self.assertEqual([f.rule_id for f in forward], ["R3", "R2", "R1"])

    def test_distinct_findings_kept(self) -> None:
        findings = parse_sarif(sarif("lint", result(line=1), result(line=2)))
        self.assertEqual(len(deduplicate(findings)), 2)


class TestBaseline(unittest.TestCase):
    def setUp(self) -> None:
        self.findings = merge_sarif(
            [sarif("lint", result(rule="A"), result(rule="B"), result(rule="C"))]
        )
        self.fp = {f.rule_id: f.fingerprint for f in self.findings}

    def test_active_and_expired_suppressions(self) -> None:
        baseline = parse_baseline(
            {
                "suppressions": [
                    suppression(self.fp["A"], "2026-12-31"),
                    suppression(self.fp["B"], "2026-06-14"),
                ]
            }
        )
        active, suppressed, expired = apply_baseline(self.findings, baseline, TODAY)
        self.assertEqual([f.rule_id for f in suppressed], ["A"])
        self.assertEqual([f.rule_id for f in expired], ["B"])
        self.assertEqual([f.rule_id for f in active], ["B", "C"])

    def test_suppression_valid_through_expiry_day(self) -> None:
        baseline = parse_baseline({"suppressions": [suppression(self.fp["A"], "2026-06-15")]})
        _, suppressed, expired = apply_baseline(self.findings, baseline, TODAY)
        self.assertEqual([f.rule_id for f in suppressed], ["A"])
        self.assertEqual(expired, [])

    def test_unknown_fingerprint_is_ignored(self) -> None:
        baseline = parse_baseline({"suppressions": [suppression("0" * 64)]})
        active, suppressed, _ = apply_baseline(self.findings, baseline, TODAY)
        self.assertEqual(len(active), 3)
        self.assertEqual(suppressed, [])

    def test_malformed_baselines_rejected(self) -> None:
        fp = self.fp["A"]
        bad = [
            [],
            {},
            {"suppressions": {}},
            {"suppressions": ["x"]},
            {"suppressions": [suppression("abc")]},
            {"suppressions": [suppression(fp, "31/12/2026")]},
            {"suppressions": [{"fingerprint": fp, "reason": "r"}]},
            {"suppressions": [suppression(fp, reason=" ")]},
            {"suppressions": [suppression(fp), suppression(fp)]},
        ]
        for document in bad:
            with self.subTest(document=document), self.assertRaises(BaselineError):
                parse_baseline(document)


class TestGate(unittest.TestCase):
    def setUp(self) -> None:
        self.findings = merge_sarif(
            [
                sarif(
                    "lint",
                    result(rule="E1", level="error"),
                    result(rule="W1", level="warning"),
                    result(rule="W2", level="warning"),
                    result(rule="N1", level="note"),
                    result(rule="X1", level="none"),
                )
            ]
        )
        self.fp = {f.rule_id: f.fingerprint for f in self.findings}

    def test_default_thresholds_fail_on_any_error(self) -> None:
        gate = evaluate_gate(self.findings, {}, GateThresholds(), TODAY)
        self.assertFalse(gate.passed)
        self.assertEqual(gate.counts, {"error": 1, "warning": 2, "note": 1})
        self.assertEqual(gate.violations, ("error: 1 active > cap 0",))

    def test_passes_when_counts_within_caps(self) -> None:
        gate = evaluate_gate(self.findings, {}, GateThresholds(error=1, warning=2, note=1), TODAY)
        self.assertTrue(gate.passed)
        self.assertEqual(gate.violations, ())

    def test_each_cap_can_fail(self) -> None:
        cases = {
            "warning": GateThresholds(error=None, warning=1),
            "note": GateThresholds(error=None, note=0),
        }
        for level, thresholds in cases.items():
            with self.subTest(level=level):
                gate = evaluate_gate(self.findings, {}, thresholds, TODAY)
                self.assertFalse(gate.passed)
                self.assertEqual(len(gate.violations), 1)
                self.assertTrue(gate.violations[0].startswith(level))

    def test_active_suppression_lets_gate_pass(self) -> None:
        baseline = parse_baseline({"suppressions": [suppression(self.fp["E1"], "2026-07-01")]})
        gate = evaluate_gate(self.findings, baseline, GateThresholds(), TODAY)
        self.assertTrue(gate.passed)
        self.assertEqual(gate.counts["error"], 0)
        self.assertEqual(len(gate.suppressed), 1)

    def test_expired_suppression_fails_gate(self) -> None:
        baseline = parse_baseline({"suppressions": [suppression(self.fp["E1"], "2026-01-01")]})
        gate = evaluate_gate(self.findings, baseline, GateThresholds(), TODAY)
        self.assertFalse(gate.passed)
        self.assertEqual(gate.counts["error"], 1)
        self.assertEqual([f.rule_id for f in gate.expired], ["E1"])

    def test_invalid_thresholds_rejected(self) -> None:
        for kwargs in ({"error": -1}, {"warning": "2"}, {"note": True}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                GateThresholds(**kwargs)


class TestMarkdown(unittest.TestCase):
    def test_render_is_deterministic(self) -> None:
        docs = [
            sarif("b-tool", result(rule="E1", level="error"), result(rule="W1", level="warning")),
            sarif("a-tool", result(rule="E1", level="error")),
        ]
        thresholds = GateThresholds(warning=5)
        first = render_markdown(evaluate_gate(merge_sarif(docs), {}, thresholds, TODAY), thresholds)
        second = render_markdown(
            evaluate_gate(merge_sarif(reversed(docs)), {}, thresholds, TODAY), thresholds
        )
        self.assertEqual(first, second)
        self.assertTrue(first.startswith("## SARIF gate: FAIL\n"))
        self.assertIn("| error | 1 | 0 |", first)
        self.assertIn("| warning | 1 | 5 |", first)
        self.assertIn("| note | 0 | unlimited |", first)
        self.assertIn("- error: 1 active > cap 0", first)
        self.assertIn("`E1` src/app.py:10 — Unsafe call (a-tool, b-tool;", first)
        self.assertLess(first.index("`E1`"), first.index("`W1`"))

    def test_render_lists_expired_suppressions(self) -> None:
        findings = merge_sarif([sarif("lint", result(level="warning"))])
        baseline = parse_baseline(
            {"suppressions": [suppression(findings[0].fingerprint, "2025-01-01")]}
        )
        thresholds = GateThresholds()
        text = render_markdown(evaluate_gate(findings, baseline, thresholds, TODAY), thresholds)
        self.assertTrue(text.startswith("## SARIF gate: PASS\n"))
        self.assertIn("Expired suppressions: 1", text)
        self.assertIn("### Expired suppressions", text)


if __name__ == "__main__":
    unittest.main()
