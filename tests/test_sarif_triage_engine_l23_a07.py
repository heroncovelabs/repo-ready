import datetime as dt
import json
import unittest

from repo_ready.sarif_gate_l23_a07 import (
    Suppression,
    apply_baseline,
    evaluate_gate,
    load_suppressions,
    merge_findings,
    render_markdown,
)
from repo_ready.sarif_normalizer_l23_a07 import (
    Finding,
    SarifError,
    normalize_findings,
    parse_sarif,
)

TODAY = dt.date(2024, 6, 1)


def _log(tool="toolA", results=None, rules=None):
    driver = {"name": tool}
    if rules is not None:
        driver["rules"] = rules
    return {
        "version": "2.1.0",
        "runs": [{"tool": {"driver": driver}, "results": results or []}],
    }


def _result(rule="R1", message="bad thing", level=None, uri=None, line=None):
    result = {"ruleId": rule, "message": {"text": message}}
    if level is not None:
        result["level"] = level
    if uri is not None:
        region = {"startLine": line} if line is not None else {}
        result["locations"] = [
            {"physicalLocation": {"artifactLocation": {"uri": uri}, "region": region}}
        ]
    return result


def _finding(fingerprint="fp1", level="warning", tool="toolA", rule="R1", path="a.py", line=1):
    return Finding(
        tool=tool,
        rule_id=rule,
        level=level,
        message="m",
        path=path,
        line=line,
        fingerprint=fingerprint,
    )


class TestParseSarif(unittest.TestCase):
    def test_valid_json_string(self) -> None:
        log = parse_sarif(json.dumps(_log()))
        self.assertEqual(len(log.runs), 1)

    def test_bytes_and_mapping_accepted(self) -> None:
        self.assertEqual(len(parse_sarif(json.dumps(_log()).encode("utf-8")).runs), 1)
        self.assertEqual(len(parse_sarif(_log()).runs), 1)

    def test_invalid_json_fails_closed(self) -> None:
        with self.assertRaises(SarifError):
            parse_sarif("{not json")

    def test_non_object_document_fails(self) -> None:
        with self.assertRaises(SarifError):
            parse_sarif("[]")

    def test_wrong_version_fails(self) -> None:
        doc = _log()
        doc["version"] = "2.0.0"
        with self.assertRaisesRegex(SarifError, r"\$\.version"):
            parse_sarif(doc)

    def test_missing_runs_fails(self) -> None:
        doc = _log()
        del doc["runs"]
        with self.assertRaisesRegex(SarifError, r"\$\.runs"):
            parse_sarif(doc)

    def test_empty_runs_fails(self) -> None:
        doc = _log()
        doc["runs"] = []
        with self.assertRaisesRegex(SarifError, "at least one run"):
            parse_sarif(doc)

    def test_run_without_driver_name_fails(self) -> None:
        doc = _log()
        doc["runs"][0]["tool"]["driver"] = {"name": "  "}
        with self.assertRaisesRegex(SarifError, "driver.name"):
            parse_sarif(doc)

    def test_run_without_tool_fails(self) -> None:
        doc = _log()
        del doc["runs"][0]["tool"]
        with self.assertRaisesRegex(SarifError, r"runs\[0\]\.tool"):
            parse_sarif(doc)

    def test_unsupported_source_type(self) -> None:
        with self.assertRaises(TypeError):
            parse_sarif(42)


class TestNormalizeFindings(unittest.TestCase):
    def test_fields_extracted(self) -> None:
        doc = _log(results=[_result("R1", "bad", "error", "src/a.py", 7)])
        (finding,) = normalize_findings(parse_sarif(doc))
        self.assertEqual(finding.tool, "toolA")
        self.assertEqual(finding.rule_id, "R1")
        self.assertEqual(finding.level, "error")
        self.assertEqual(finding.message, "bad")
        self.assertEqual(finding.path, "src/a.py")
        self.assertEqual(finding.line, 7)

    def test_level_falls_back_to_rule_default_then_warning(self) -> None:
        rules = [{"id": "R1", "defaultConfiguration": {"level": "note"}}]
        doc = _log(results=[{"ruleIndex": 0, "message": {"text": "x"}}], rules=rules)
        (finding,) = normalize_findings(parse_sarif(doc))
        self.assertEqual(finding.rule_id, "R1")
        self.assertEqual(finding.level, "note")
        doc = _log(results=[_result("R9", "y")])
        (finding,) = normalize_findings(parse_sarif(doc))
        self.assertEqual(finding.level, "warning")
        self.assertEqual(finding.path, "")
        self.assertEqual(finding.line, 0)

    def test_result_without_message_fails_closed(self) -> None:
        doc = _log(results=[{"ruleId": "R1"}])
        with self.assertRaisesRegex(SarifError, r"message"):
            normalize_findings(parse_sarif(doc))

    def test_result_without_rule_fails_closed(self) -> None:
        doc = _log(results=[{"message": {"text": "x"}}])
        with self.assertRaisesRegex(SarifError, r"ruleId"):
            normalize_findings(parse_sarif(doc))

    def test_fingerprint_stable_and_tool_independent(self) -> None:
        a = normalize_findings(parse_sarif(_log("toolA", [_result("R1", "m", "error", "a.py", 3)])))
        b = normalize_findings(parse_sarif(_log("toolB", [_result("R1", "m", "warning", "a.py", 3)])))
        self.assertEqual(a[0].fingerprint, b[0].fingerprint)
        self.assertEqual(len(a[0].fingerprint), 64)

    def test_fingerprint_changes_with_location(self) -> None:
        a = normalize_findings(parse_sarif(_log(results=[_result("R1", "m", None, "a.py", 3)])))
        b = normalize_findings(parse_sarif(_log(results=[_result("R1", "m", None, "a.py", 4)])))
        self.assertNotEqual(a[0].fingerprint, b[0].fingerprint)

    def test_non_sarif_log_rejected(self) -> None:
        with self.assertRaises(TypeError):
            normalize_findings({"runs": []})


class TestLoadSuppressions(unittest.TestCase):
    def test_valid_records(self) -> None:
        (sup,) = load_suppressions([{"fingerprint": "fp1", "expires": "2024-07-01", "reason": "ok"}])
        self.assertEqual(sup, Suppression("fp1", dt.date(2024, 7, 1), "ok"))

    def test_bad_date_rejected(self) -> None:
        for bad in ("2024-13-01", "soon", "", None):
            with self.subTest(bad=bad):
                with self.assertRaises(SarifError):
                    load_suppressions([{"fingerprint": "f", "expires": bad, "reason": "r"}])

    def test_blank_fields_rejected(self) -> None:
        with self.assertRaisesRegex(SarifError, "fingerprint"):
            load_suppressions([{"fingerprint": " ", "expires": "2024-07-01", "reason": "r"}])
        with self.assertRaisesRegex(SarifError, "reason"):
            load_suppressions([{"fingerprint": "f", "expires": "2024-07-01", "reason": ""}])

    def test_non_mapping_rejected(self) -> None:
        with self.assertRaises(SarifError):
            load_suppressions(["fp1"])


class TestMergeFindings(unittest.TestCase):
    def test_duplicates_collapse_keeping_most_severe(self) -> None:
        merged = merge_findings(
            [_finding("same", "note", "toolB"), _finding("same", "error", "toolA")]
        )
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0].level, "error")
        self.assertEqual(merged[0].tool, "toolA")

    def test_output_sorted_by_severity_then_path(self) -> None:
        merged = merge_findings(
            [
                _finding("f1", "note", path="a.py"),
                _finding("f2", "error", path="z.py"),
                _finding("f3", "error", path="b.py"),
            ]
        )
        self.assertEqual([f.fingerprint for f in merged], ["f3", "f2", "f1"])

    def test_empty_input(self) -> None:
        self.assertEqual(merge_findings([]), ())

    def test_non_finding_rejected(self) -> None:
        with self.assertRaises(TypeError):
            merge_findings([{"fingerprint": "x"}])


class TestBaseline(unittest.TestCase):
    def test_live_suppression_hides_finding(self) -> None:
        sup = Suppression("fp1", dt.date(2024, 7, 1), "ok")
        result = apply_baseline([_finding("fp1"), _finding("fp2")], [sup], TODAY)
        self.assertEqual([f.fingerprint for f in result.active], ["fp2"])
        self.assertEqual([f.fingerprint for f in result.suppressed], ["fp1"])
        self.assertEqual(result.expired, ())

    def test_suppression_expiring_today_is_still_live(self) -> None:
        sup = Suppression("fp1", TODAY, "ok")
        result = apply_baseline([_finding("fp1")], [sup], TODAY)
        self.assertEqual(result.active, ())
        self.assertEqual(len(result.suppressed), 1)

    def test_expired_suppression_keeps_finding_active(self) -> None:
        sup = Suppression("fp1", dt.date(2024, 5, 31), "old")
        result = apply_baseline([_finding("fp1")], [sup], TODAY)
        self.assertEqual([f.fingerprint for f in result.active], ["fp1"])
        self.assertEqual(result.suppressed, ())
        self.assertEqual(result.expired, (sup,))

    def test_unmatched_expired_suppression_not_reported(self) -> None:
        sup = Suppression("gone", dt.date(2020, 1, 1), "old")
        result = apply_baseline([_finding("fp1")], [sup], TODAY)
        self.assertEqual(result.expired, ())
        self.assertEqual(len(result.active), 1)

    def test_duplicates_are_merged_before_baseline(self) -> None:
        result = apply_baseline([_finding("fp1"), _finding("fp1", tool="toolB")], [], TODAY)
        self.assertEqual(len(result.active), 1)

    def test_empty_inputs(self) -> None:
        result = apply_baseline([], [], TODAY)
        self.assertEqual((result.active, result.suppressed, result.expired), ((), (), ()))

    def test_non_date_today_rejected(self) -> None:
        with self.assertRaises(TypeError):
            apply_baseline([], [], "2024-06-01")


class TestGate(unittest.TestCase):
    def test_no_findings_passes(self) -> None:
        gate = evaluate_gate([], {"error": 0, "warning": 0})
        self.assertTrue(gate.passed)
        self.assertEqual(gate.violations, ())
        self.assertEqual(gate.counts, {"error": 0, "warning": 0, "note": 0, "none": 0})

    def test_at_cap_passes(self) -> None:
        gate = evaluate_gate([_finding("a", "error"), _finding("b", "error")], {"error": 2})
        self.assertTrue(gate.passed)
        self.assertEqual(gate.counts["error"], 2)

    def test_over_cap_fails(self) -> None:
        gate = evaluate_gate([_finding("a", "error"), _finding("b", "error")], {"error": 1})
        self.assertFalse(gate.passed)
        self.assertEqual(gate.violations, ("error: 2 exceeds cap 1",))

    def test_zero_cap_fails_on_any_finding(self) -> None:
        self.assertFalse(evaluate_gate([_finding("a", "note")], {"note": 0}).passed)

    def test_none_cap_is_uncapped(self) -> None:
        gate = evaluate_gate([_finding("a", "warning")] * 3, {"warning": None})
        self.assertTrue(gate.passed)

    def test_invalid_caps_rejected(self) -> None:
        for caps in ({"fatal": 1}, {"error": -1}, {"error": True}, {"error": 1.5}):
            with self.subTest(caps=caps):
                with self.assertRaises(ValueError):
                    evaluate_gate([], caps)


class TestMarkdown(unittest.TestCase):
    def test_failing_summary_is_deterministic(self) -> None:
        findings = [_finding("abcdef0123456789", "error", path="a.py", line=2)]
        result = apply_baseline(findings, [], TODAY)
        gate = evaluate_gate(result.active, {"error": 0})
        first = render_markdown(result, gate)
        second = render_markdown(result, gate)
        self.assertEqual(first, second)
        self.assertIn("Status: FAIL", first)
        self.assertIn("| error | 1 | 0 |", first)
        self.assertIn("- error: 1 exceeds cap 0", first)
        self.assertIn("a.py:2", first)

    def test_passing_summary(self) -> None:
        result = apply_baseline([], [], TODAY)
        gate = evaluate_gate([], {})
        text = render_markdown(result, gate)
        self.assertIn("Status: PASS", text)
        self.assertIn("| note | 0 | - |", text)
        self.assertNotIn("## Violations", text)


if __name__ == "__main__":
    unittest.main()
