"""Tests for SARIF normalization, merging, baseline suppression and the gate."""

from __future__ import annotations

import copy
import json
import unittest
from datetime import date

from repo_ready.sarif_gate_l23_a07 import (
    GateError,
    Suppression,
    evaluate_gate,
    parse_baseline,
    render_markdown,
    triage_sarif,
)
from repo_ready.sarif_normalizer_l23_a07 import (
    NormalizedFinding,
    SarifError,
    merge_findings,
    normalize_sarif,
    parse_sarif,
)

TODAY = date(2024, 6, 1)


def _result(rule, text, path="src/app.py", line=3, level=None):
    result = {
        "ruleId": rule,
        "message": {"text": text},
        "locations": [
            {
                "physicalLocation": {
                    "artifactLocation": {"uri": path},
                    "region": {"startLine": line},
                }
            }
        ],
    }
    if level is not None:
        result["level"] = level
    return result


def _log(tool, results, rules=None):
    driver = {"name": tool}
    if rules is not None:
        driver["rules"] = rules
    return {"version": "2.1.0", "runs": [{"tool": {"driver": driver}, "results": results}]}


def _finding(tool, rule="R1", level="error", text="bad", path="a.py", line=1):
    return NormalizedFinding(
        tools=(tool,),
        rule_id=rule,
        level=level,
        message=text,
        path=path,
        line=line,
        fingerprint=f"{rule}|{path}|{line}|{text}",
    )


class ParseSarifTests(unittest.TestCase):
    def test_accepts_json_text_and_bytes(self):
        text = json.dumps(_log("t", [_result("R1", "m")]))
        self.assertEqual(parse_sarif(text)["version"], "2.1.0")
        self.assertEqual(parse_sarif(text.encode("utf-8"))["version"], "2.1.0")

    def test_rejects_invalid_json(self):
        with self.assertRaises(SarifError):
            parse_sarif("{not json")

    def test_rejects_invalid_utf8(self):
        with self.assertRaises(SarifError):
            parse_sarif(b"\xff\xfe")

    def test_rejects_non_object(self):
        with self.assertRaises(SarifError):
            parse_sarif("[]")
        with self.assertRaises(SarifError):
            parse_sarif(42)

    def test_rejects_wrong_version(self):
        log = _log("t", [])
        log["version"] = "2.0.0"
        with self.assertRaises(SarifError):
            parse_sarif(log)

    def test_rejects_missing_or_empty_runs(self):
        with self.assertRaises(SarifError):
            parse_sarif({"version": "2.1.0"})
        with self.assertRaises(SarifError):
            parse_sarif({"version": "2.1.0", "runs": []})
        with self.assertRaises(SarifError):
            parse_sarif({"version": "2.1.0", "runs": "nope"})


class NormalizeSarifTests(unittest.TestCase):
    def test_normalizes_fields_and_drops_none_level(self):
        log = _log(
            "lint",
            [
                _result("R1", "unused import", line=7, level="warning"),
                _result("R2", "informational", level="none"),
            ],
        )
        findings = normalize_sarif(log)
        self.assertEqual(len(findings), 1)
        finding = findings[0]
        self.assertEqual(finding.tools, ("lint",))
        self.assertEqual(finding.rule_id, "R1")
        self.assertEqual(finding.level, "warning")
        self.assertEqual(finding.message, "unused import")
        self.assertEqual(finding.path, "src/app.py")
        self.assertEqual(finding.line, 7)
        self.assertEqual(len(finding.fingerprint), 64)

    def test_missing_level_uses_rule_default_then_warning(self):
        rules = [{"id": "R1", "defaultConfiguration": {"level": "error"}}]
        log = _log("t", [_result("R1", "a"), _result("R9", "b")], rules=rules)
        levels = {f.rule_id: f.level for f in normalize_sarif(log)}
        self.assertEqual(levels, {"R1": "error", "R9": "warning"})

    def test_fingerprint_is_stable_and_ignores_tool(self):
        a = normalize_sarif(_log("toolA", [_result("R1", "same")]))[0]
        b = normalize_sarif(_log("toolB", [_result("R1", "same")]))[0]
        self.assertEqual(a.fingerprint, b.fingerprint)
        self.assertNotEqual(a.tools, b.tools)

    def test_fingerprint_changes_with_message_or_line(self):
        base = normalize_sarif(_log("t", [_result("R1", "same", line=1)]))[0]
        other_text = normalize_sarif(_log("t", [_result("R1", "diff", line=1)]))[0]
        other_line = normalize_sarif(_log("t", [_result("R1", "same", line=2)]))[0]
        self.assertNotEqual(base.fingerprint, other_text.fingerprint)
        self.assertNotEqual(base.fingerprint, other_line.fingerprint)

    def test_empty_results_give_no_findings(self):
        self.assertEqual(normalize_sarif(_log("t", [])), ())

    def test_location_is_optional(self):
        result = {"ruleId": "R1", "message": {"text": "no location"}}
        finding = normalize_sarif(_log("t", [result]))[0]
        self.assertEqual((finding.path, finding.line), ("", 0))

    def test_fails_closed_on_missing_tool_name(self):
        log = _log("", [])
        with self.assertRaises(SarifError):
            normalize_sarif(log)

    def test_fails_closed_on_missing_rule_id(self):
        result = _result("R1", "m")
        del result["ruleId"]
        with self.assertRaises(SarifError):
            normalize_sarif(_log("t", [result]))

    def test_fails_closed_on_empty_message(self):
        with self.assertRaises(SarifError):
            normalize_sarif(_log("t", [_result("R1", "   ")]))
        bad = _result("R1", "x")
        bad["message"] = {}
        with self.assertRaises(SarifError):
            normalize_sarif(_log("t", [bad]))

    def test_fails_closed_on_invalid_level(self):
        with self.assertRaises(SarifError):
            normalize_sarif(_log("t", [_result("R1", "m", level="fatal")]))

    def test_fails_closed_on_bad_start_line(self):
        for bad in (0, -1, "3", True):
            with self.subTest(bad=bad):
                with self.assertRaises(SarifError):
                    normalize_sarif(_log("t", [_result("R1", "m", line=bad)]))

    def test_fails_closed_when_results_not_array(self):
        log = _log("t", [])
        log["runs"][0]["results"] = {}
        with self.assertRaises(SarifError):
            normalize_sarif(log)

    def test_output_is_sorted_and_deterministic(self):
        results = [
            _result("R2", "b", path="z.py", line=1),
            _result("R1", "a", path="a.py", line=9),
        ]
        first = normalize_sarif(_log("t", results))
        second = normalize_sarif(_log("t", list(reversed(results))))
        self.assertEqual(first, second)
        self.assertEqual([f.path for f in first], ["a.py", "z.py"])


class MergeFindingsTests(unittest.TestCase):
    def test_deduplicates_across_tools_with_strongest_level(self):
        a = normalize_sarif(_log("toolA", [_result("R1", "same", level="warning")]))
        b = normalize_sarif(_log("toolB", [_result("R1", "same", level="error")]))
        merged = merge_findings(a + b)
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0].tools, ("toolA", "toolB"))
        self.assertEqual(merged[0].level, "error")

    def test_distinct_fingerprints_are_kept(self):
        merged = merge_findings([_finding("t", text="one"), _finding("t", text="two")])
        self.assertEqual(len(merged), 2)

    def test_empty_input_gives_empty_output(self):
        self.assertEqual(merge_findings([]), ())

    def test_rejects_non_finding_items(self):
        with self.assertRaises(SarifError):
            merge_findings([{"rule": "R1"}])


class BaselineParseTests(unittest.TestCase):
    FP = "a" * 64

    def test_parses_mapping_and_list_forms(self):
        entry = {"fingerprint": self.FP, "expires": "2024-12-31", "reason": " legacy "}
        from_mapping = parse_baseline({"suppressions": [entry]})
        from_list = parse_baseline([entry])
        self.assertEqual(from_mapping, from_list)
        self.assertEqual(from_mapping[0].expires, date(2024, 12, 31))
        self.assertEqual(from_mapping[0].reason, "legacy")

    def test_rejects_bad_fingerprint(self):
        for bad in ("A" * 64, "a" * 63, "g" * 64, 5):
            with self.subTest(bad=bad):
                with self.assertRaises(GateError):
                    parse_baseline([{"fingerprint": bad, "expires": "2024-12-31"}])

    def test_rejects_bad_dates(self):
        for bad in ("2024-02-30", "31-12-2024", "2024-1-1", None, 20241231):
            with self.subTest(bad=bad):
                with self.assertRaises(GateError):
                    parse_baseline([{"fingerprint": self.FP, "expires": bad}])

    def test_rejects_duplicate_fingerprints(self):
        entry = {"fingerprint": self.FP, "expires": "2024-12-31"}
        with self.assertRaises(GateError):
            parse_baseline([entry, dict(entry)])

    def test_rejects_malformed_documents(self):
        with self.assertRaises(GateError):
            parse_baseline("{bad")
        with self.assertRaises(GateError):
            parse_baseline({"other": []})
        with self.assertRaises(GateError):
            parse_baseline(["not-an-object"])


class GateTests(unittest.TestCase):
    def test_unsuppressed_error_fails_default_caps(self):
        result = evaluate_gate([_finding("t", level="error")], today=TODAY)
        self.assertFalse(result.passed)
        self.assertEqual(result.counts, {"error": 1, "warning": 0, "note": 0})
        self.assertEqual(len(result.reasons), 1)

    def test_warnings_and_notes_pass_default_caps(self):
        findings = [_finding("t", level="warning", text="w"), _finding("t", level="note", text="n")]
        result = evaluate_gate(findings, today=TODAY)
        self.assertTrue(result.passed)
        self.assertEqual(result.reasons, ())
        self.assertEqual(result.counts, {"error": 0, "warning": 1, "note": 1})

    def test_warning_cap_boundary(self):
        findings = [_finding("t", level="warning", text=str(i)) for i in range(3)]
        self.assertTrue(evaluate_gate(findings, today=TODAY, caps={"warning": 3}).passed)
        failed = evaluate_gate(findings, today=TODAY, caps={"warning": 2})
        self.assertFalse(failed.passed)
        self.assertEqual(failed.caps["error"], 0)

    def test_active_suppression_until_and_including_expiry(self):
        finding = _finding("t", level="error")
        for expires in (date(2024, 6, 1), date(2025, 1, 1)):
            with self.subTest(expires=expires):
                sup = Suppression(finding.fingerprint, expires)
                result = evaluate_gate([finding], [sup], today=TODAY)
                self.assertTrue(result.passed)
                self.assertEqual(result.active, ())
                self.assertEqual(len(result.suppressed), 1)
                self.assertEqual(result.expired, ())

    def test_expired_suppression_fails_gate_as_active(self):
        finding = _finding("t", level="note")
        sup = Suppression(finding.fingerprint, date(2024, 5, 31), "old")
        result = evaluate_gate([finding], [sup], today=TODAY)
        self.assertFalse(result.passed)
        self.assertEqual(len(result.active), 1)
        self.assertEqual(result.suppressed, ())
        self.assertEqual(result.expired, (sup,))
        self.assertEqual(result.counts["note"], 1)

    def test_unmatched_suppression_is_ignored(self):
        result = evaluate_gate([], [Suppression("b" * 64, date(2020, 1, 1))], today=TODAY)
        self.assertTrue(result.passed)
        self.assertEqual(result.expired, ())

    def test_rejects_bad_inputs(self):
        with self.assertRaises(GateError):
            evaluate_gate([], today="2024-06-01")
        with self.assertRaises(GateError):
            evaluate_gate([], today=TODAY, caps={"fatal": 1})
        with self.assertRaises(GateError):
            evaluate_gate([], today=TODAY, caps={"error": -1})
        with self.assertRaises(GateError):
            evaluate_gate([], today=TODAY, caps={"error": True})


class TriageTests(unittest.TestCase):
    def test_multi_tool_dedup_then_gate(self):
        tool_a = _log("A", [_result("R1", "shared", level="warning")])
        tool_b = _log("B", [_result("R1", "shared", level="error"), _result("R2", "only b", level="note")])
        result = triage_sarif([tool_a, json.dumps(tool_b)], today=TODAY)
        self.assertFalse(result.passed)
        self.assertEqual(result.counts, {"error": 1, "warning": 0, "note": 1})
        self.assertEqual(result.active[0].tools, ("A", "B"))

    def test_baseline_suppresses_known_finding(self):
        log = _log("A", [_result("R1", "known", level="error")])
        fingerprint = normalize_sarif(log)[0].fingerprint
        baseline = {"suppressions": [{"fingerprint": fingerprint, "expires": "2030-01-01"}]}
        result = triage_sarif([log], baseline, today=TODAY)
        self.assertTrue(result.passed)
        self.assertEqual(len(result.suppressed), 1)

    def test_does_not_mutate_input(self):
        log = _log("A", [_result("R1", "m")])
        snapshot = copy.deepcopy(log)
        triage_sarif([log], today=TODAY)
        self.assertEqual(log, snapshot)


class MarkdownTests(unittest.TestCase):
    def test_pass_summary_is_exact(self):
        result = evaluate_gate([_finding("t", level="note", text="n", path="b.py", line=2)], today=TODAY)
        expected = (
            "# SARIF gate: PASS\n\n"
            "## Counts\n\n"
            "| Level | Active | Cap |\n"
            "| --- | --- | --- |\n"
            "| error | 0 | 0 |\n"
            "| warning | 0 | none |\n"
            "| note | 1 | none |\n\n"
            "Suppressed: 0\n\n"
            "## Active findings\n\n"
            "- **note** `R1` b.py:2 — n\n\n"
            "## Expired suppressions\n\n"
            "None.\n\n"
            "## Reasons\n\n"
            "None.\n"
        )
        self.assertEqual(render_markdown(result), expected)

    def test_fail_summary_lists_reasons(self):
        result = evaluate_gate([_finding("t", level="error")], today=TODAY)
        text = render_markdown(result)
        self.assertIn("# SARIF gate: FAIL", text)
        self.assertIn("- error: 1 active findings exceed cap 0", text)

    def test_rejects_non_result(self):
        with self.assertRaises(GateError):
            render_markdown({"passed": True})


if __name__ == "__main__":
    unittest.main()
