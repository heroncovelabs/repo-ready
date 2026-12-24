import json
import unittest
from datetime import date

from repo_ready.sarif_gate_l23_a07 import (
    BaselineError,
    GatePolicy,
    evaluate_gate,
    merge_sarif,
    parse_baseline,
    render_markdown,
)
from repo_ready.sarif_normalizer_l23_a07 import (
    SarifError,
    content_fingerprint,
    load_sarif,
    normalize_sarif,
    parse_sarif,
)

TODAY = date(2026, 6, 1)


def result(rule="R1", message="Bad thing", uri="src/app.py", line=10, level="error"):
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


def sarif(*results, tool="toolA", rules=None):
    driver = {"name": tool}
    if rules is not None:
        driver["rules"] = rules
    return {"version": "2.1.0", "runs": [{"tool": {"driver": driver}, "results": list(results)}]}


def suppression(fingerprint, expires="2026-12-31", reason="accepted risk"):
    return {"fingerprint": fingerprint, "reason": reason, "expires": expires}


class TestNormalize(unittest.TestCase):
    def test_extracts_fields(self) -> None:
        [finding] = normalize_sarif(sarif(result()))
        self.assertEqual(finding.rule_id, "R1")
        self.assertEqual(finding.level, "error")
        self.assertEqual(finding.path, "src/app.py")
        self.assertEqual(finding.line, 10)
        self.assertEqual(finding.tools, ("toolA",))
        self.assertRegex(finding.fingerprint, r"^[0-9a-f]{64}$")

    def test_load_from_json_text(self) -> None:
        text = json.dumps(sarif(result()))
        self.assertEqual(load_sarif(text), normalize_sarif(sarif(result())))

    def test_level_defaults_to_rule_configuration_then_warning(self) -> None:
        rules = [{"id": "R1", "defaultConfiguration": {"level": "note"}}]
        doc = sarif(result(level=None), result(rule="R2", level=None), rules=rules)
        levels = {f.rule_id: f.level for f in normalize_sarif(doc)}
        self.assertEqual(levels, {"R1": "note", "R2": "warning"})

    def test_rule_resolved_from_rule_index(self) -> None:
        entry = result()
        del entry["ruleId"]
        entry["ruleIndex"] = 0
        [finding] = normalize_sarif(sarif(entry, rules=[{"id": "IDX"}]))
        self.assertEqual(finding.rule_id, "IDX")

    def test_result_without_locations(self) -> None:
        [finding] = normalize_sarif(sarif({"ruleId": "R1", "message": {"text": "x"}}))
        self.assertEqual((finding.path, finding.line), ("", None))

    def test_output_is_sorted(self) -> None:
        doc = sarif(result(uri="b.py"), result(uri="a.py", line=5), result(uri="a.py", line=2))
        locations = [(f.path, f.line) for f in normalize_sarif(doc)]
        self.assertEqual(locations, [("a.py", 2), ("a.py", 5), ("b.py", 10)])


class TestFingerprint(unittest.TestCase):
    def test_stable_across_line_level_and_tool(self) -> None:
        [a] = normalize_sarif(sarif(result(line=1, level="note"), tool="toolA"))
        [b] = normalize_sarif(sarif(result(line=99, level="error"), tool="toolB"))
        self.assertEqual(a.fingerprint, b.fingerprint)

    def test_normalizes_path_and_whitespace(self) -> None:
        self.assertEqual(
            content_fingerprint("R1", "file://./src\\app.py", "Bad   thing\n"),
            content_fingerprint("R1", "src/app.py", "Bad thing"),
        )

    def test_distinguishes_rule_path_and_message(self) -> None:
        base = content_fingerprint("R1", "a.py", "msg")
        self.assertNotEqual(base, content_fingerprint("R2", "a.py", "msg"))
        self.assertNotEqual(base, content_fingerprint("R1", "b.py", "msg"))
        self.assertNotEqual(base, content_fingerprint("R1", "a.py", "other"))


class TestMalformedSarif(unittest.TestCase):
    def assert_rejected(self, document: object, fragment: str) -> None:
        with self.assertRaises(SarifError) as ctx:
            normalize_sarif(document)
        self.assertIn(fragment, str(ctx.exception))

    def test_invalid_json(self) -> None:
        with self.assertRaises(SarifError):
            parse_sarif("{not json")

    def test_parse_rejects_bad_header(self) -> None:
        with self.assertRaises(SarifError):
            parse_sarif(json.dumps({"version": "2.1.0"}))

    def test_non_object_document(self) -> None:
        self.assert_rejected([], "document must be an object")

    def test_wrong_version(self) -> None:
        doc = sarif(result())
        doc["version"] = "2.0.0"
        self.assert_rejected(doc, "version")

    def test_missing_runs(self) -> None:
        self.assert_rejected({"version": "2.1.0"}, "runs must be an array")

    def test_missing_tool_name(self) -> None:
        doc = sarif(result())
        del doc["runs"][0]["tool"]["driver"]["name"]
        self.assert_rejected(doc, "runs[0].tool.driver.name")

    def test_missing_results(self) -> None:
        doc = sarif()
        del doc["runs"][0]["results"]
        self.assert_rejected(doc, "runs[0].results must be an array")

    def test_missing_rule_id(self) -> None:
        entry = result()
        del entry["ruleId"]
        self.assert_rejected(sarif(entry), "missing required field ruleId")

    def test_rule_index_out_of_range(self) -> None:
        entry = result()
        del entry["ruleId"]
        entry["ruleIndex"] = 3
        self.assert_rejected(sarif(entry), "ruleIndex")

    def test_missing_message_text(self) -> None:
        entry = result()
        entry["message"] = {"id": "default"}
        self.assert_rejected(sarif(entry), "results[0].message.text")

    def test_invalid_level(self) -> None:
        self.assert_rejected(sarif(result(level="critical")), "results[0].level")

    def test_missing_artifact_uri(self) -> None:
        entry = result()
        del entry["locations"][0]["physicalLocation"]["artifactLocation"]["uri"]
        self.assert_rejected(sarif(entry), "artifactLocation.uri")

    def test_invalid_start_line(self) -> None:
        self.assert_rejected(sarif(result(line=0)), "startLine")


class TestDeduplication(unittest.TestCase):
    def test_merges_same_finding_from_multiple_tools(self) -> None:
        docs = [
            sarif(result(level="warning", line=12), tool="toolB"),
            sarif(result(level="error", line=10), tool="toolA"),
        ]
        [finding] = merge_sarif(docs)
        self.assertEqual(finding.tools, ("toolA", "toolB"))
        self.assertEqual(finding.level, "error")
        self.assertEqual(finding.line, 10)

    def test_keeps_distinct_findings(self) -> None:
        docs = [sarif(result(), result(rule="R2")), sarif(result(uri="other.py"))]
        self.assertEqual(len(merge_sarif(docs)), 3)

    def test_merge_order_independent(self) -> None:
        a = sarif(result(), result(rule="R2"), tool="toolA")
        b = sarif(result(level="note"), tool="toolB")
        self.assertEqual(merge_sarif([a, b]), merge_sarif([b, a]))

    def test_gate_counts_duplicates_once(self) -> None:
        findings = merge_sarif([sarif(result(), tool="toolA"), sarif(result(), tool="toolB")])
        outcome = evaluate_gate(findings, {}, GatePolicy(max_errors=1), today=TODAY)
        self.assertTrue(outcome.passed)
        self.assertEqual(outcome.counts["error"], 1)


class TestBaseline(unittest.TestCase):
    def setUp(self) -> None:
        [self.finding] = normalize_sarif(sarif(result()))

    def test_active_suppression_hides_finding(self) -> None:
        baseline = parse_baseline({"suppressions": [suppression(self.finding.fingerprint)]})
        outcome = evaluate_gate([self.finding], baseline, GatePolicy(), today=TODAY)
        self.assertTrue(outcome.passed)
        self.assertEqual(outcome.suppressed, (self.finding,))
        self.assertEqual(outcome.active, ())

    def test_suppression_valid_through_expiry_day(self) -> None:
        baseline = parse_baseline(
            {"suppressions": [suppression(self.finding.fingerprint, expires="2026-06-01")]}
        )
        outcome = evaluate_gate([self.finding], baseline, GatePolicy(), today=TODAY)
        self.assertTrue(outcome.passed)

    def test_expired_suppression_fails_gate(self) -> None:
        baseline = parse_baseline(
            {"suppressions": [suppression(self.finding.fingerprint, expires="2026-05-31")]}
        )
        outcome = evaluate_gate([self.finding], baseline, GatePolicy(), today=TODAY)
        self.assertFalse(outcome.passed)
        self.assertEqual(outcome.active, (self.finding,))
        self.assertEqual(outcome.suppressed, ())
        [(finding, expired)] = outcome.expired
        self.assertEqual(finding, self.finding)
        self.assertEqual(expired.expires, date(2026, 5, 31))

    def test_unused_suppressions_reported(self) -> None:
        stale = "a" * 64
        baseline = parse_baseline({"suppressions": [suppression(stale)]})
        outcome = evaluate_gate([], baseline, GatePolicy(), today=TODAY)
        self.assertEqual(outcome.unused_suppressions, (stale,))

    def test_rejects_malformed_baselines(self) -> None:
        fp = self.finding.fingerprint
        cases = [
            [],
            {},
            {"suppressions": ["x"]},
            {"suppressions": [suppression("not-a-hash")]},
            {"suppressions": [suppression(fp, expires="31/12/2026")]},
            {"suppressions": [suppression(fp, expires=None)]},
            {"suppressions": [suppression(fp, reason=" ")]},
            {"suppressions": [suppression(fp), suppression(fp)]},
        ]
        for case in cases:
            with self.subTest(case=case), self.assertRaises(BaselineError):
                parse_baseline(case)


class TestGatePolicy(unittest.TestCase):
    def setUp(self) -> None:
        self.findings = normalize_sarif(
            sarif(
                result(rule="E1", level="error"),
                result(rule="W1", level="warning"),
                result(rule="W2", level="warning"),
                result(rule="N1", level="note"),
                result(rule="X1", level="none"),
            )
        )

    def gate(self, **caps):
        return evaluate_gate(self.findings, {}, GatePolicy(**caps), today=TODAY)

    def test_counts_per_level(self) -> None:
        self.assertEqual(self.gate().counts, {"error": 1, "warning": 2, "note": 1})

    def test_default_policy_fails_on_any_error(self) -> None:
        outcome = self.gate()
        self.assertFalse(outcome.passed)
        self.assertEqual(outcome.violations, ("error findings: 1 exceeds cap 0",))

    def test_passes_at_exact_caps(self) -> None:
        self.assertTrue(self.gate(max_errors=1, max_warnings=2, max_notes=1).passed)

    def test_warning_cap_exceeded(self) -> None:
        outcome = self.gate(max_errors=None, max_warnings=1)
        self.assertFalse(outcome.passed)
        self.assertEqual(outcome.violations, ("warning findings: 2 exceeds cap 1",))

    def test_note_cap_exceeded(self) -> None:
        outcome = self.gate(max_errors=5, max_warnings=5, max_notes=0)
        self.assertEqual(outcome.violations, ("note findings: 1 exceeds cap 0",))

    def test_unlimited_caps_pass(self) -> None:
        self.assertTrue(self.gate(max_errors=None).passed)

    def test_rejects_invalid_caps(self) -> None:
        for caps in ({"max_errors": -1}, {"max_warnings": 1.5}, {"max_notes": True}):
            with self.subTest(caps=caps), self.assertRaises(ValueError):
                GatePolicy(**caps)


class TestMarkdown(unittest.TestCase):
    def test_renders_summary(self) -> None:
        findings = merge_sarif(
            [
                sarif(result(message="a | b"), tool="toolA"),
                sarif(result(message="a | b"), result(rule="R2", level="note"), tool="toolB"),
            ]
        )
        expired_fp = findings[1].fingerprint
        baseline = parse_baseline({"suppressions": [suppression(expired_fp, "2026-01-01")]})
        markdown = render_markdown(evaluate_gate(findings, baseline, GatePolicy(), today=TODAY))
        self.assertTrue(markdown.startswith("## SARIF gate: FAIL\n"))
        self.assertIn("| error | 1 | 0 |", markdown)
        self.assertIn("| warning | 0 | unlimited |", markdown)
        self.assertIn("Suppressed: 0 · Expired suppressions: 1 · Unused suppressions: 0", markdown)
        self.assertIn("- error findings: 1 exceeds cap 0", markdown)
        self.assertIn("| toolA, toolB | a \\| b |", markdown)
        self.assertIn(f"- `{expired_fp[:12]}` R2 at src/app.py:10: expired 2026-01-01", markdown)

    def test_is_deterministic(self) -> None:
        a = sarif(result(), result(rule="R2", uri="z.py"), tool="toolA")
        b = sarif(result(rule="R3", level="warning"), tool="toolB")

        def render(docs):
            return render_markdown(evaluate_gate(merge_sarif(docs), {}, GatePolicy(), today=TODAY))

        self.assertEqual(render([a, b]), render([b, a]))

    def test_passing_summary_omits_empty_sections(self) -> None:
        markdown = render_markdown(evaluate_gate([], {}, GatePolicy(), today=TODAY))
        self.assertTrue(markdown.startswith("## SARIF gate: PASS\n"))
        self.assertNotIn("###", markdown)


if __name__ == "__main__":
    unittest.main()
