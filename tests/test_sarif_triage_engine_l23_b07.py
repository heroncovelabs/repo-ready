import copy
import dataclasses
import datetime as dt
import json
import unittest

from repo_ready.sarif_gate_l23_b07 import (
    ACTIVE,
    EXPIRED,
    GateConfigError,
    apply_baseline,
    evaluate_gate,
    load_baseline,
    merge_findings,
    render_markdown,
)
from repo_ready.sarif_normalizer_l23_b07 import (
    NormalizedFinding,
    SarifError,
    fingerprint_of,
    parse_sarif,
)

TODAY = dt.date(2024, 6, 15)


def _log(tool="lint", results=None, version="2.1.0", runs=None):
    if runs is None:
        runs = [{"tool": {"driver": {"name": tool}}, "results": results or []}]
    return {"version": version, "runs": runs}


def _result(rule="R1", text="bad thing", level=None, uri="a.py", line=None):
    result = {"ruleId": rule, "message": {"text": text}}
    if level is not None:
        result["level"] = level
    if uri is not None:
        region = {} if line is None else {"startLine": line}
        result["locations"] = [
            {"physicalLocation": {"artifactLocation": {"uri": uri}, "region": region}}
        ]
    return result


def _finding(tool="lint", rule="R1", level="warning", text="bad", uri="a.py", line=3):
    locations = ((uri, line),)
    return NormalizedFinding(
        tool=tool,
        rule_id=rule,
        level=level,
        message=text,
        locations=locations,
        fingerprint=fingerprint_of(rule, text, locations),
    )


class TestParseSarif(unittest.TestCase):
    def test_parses_text_and_bytes_identically(self):
        text = json.dumps(_log(results=[_result(line=7, level="error")]))
        from_text = parse_sarif(text)
        from_bytes = parse_sarif(text.encode("utf-8"))
        self.assertEqual(from_text, from_bytes)
        self.assertEqual(len(from_text), 1)
        finding = from_text[0]
        self.assertEqual(finding.tool, "lint")
        self.assertEqual(finding.rule_id, "R1")
        self.assertEqual(finding.level, "error")
        self.assertEqual(finding.message, "bad thing")
        self.assertEqual(finding.locations, (("a.py", 7),))

    def test_missing_level_defaults_to_warning(self):
        finding = parse_sarif(_log(results=[_result()]))[0]
        self.assertEqual(finding.level, "warning")

    def test_missing_region_gives_line_zero(self):
        finding = parse_sarif(_log(results=[_result(line=None)]))[0]
        self.assertEqual(finding.locations, (("a.py", 0),))

    def test_no_locations_gives_empty_tuple(self):
        finding = parse_sarif(_log(results=[_result(uri=None)]))[0]
        self.assertEqual(finding.locations, ())

    def test_results_keep_log_order_across_runs(self):
        runs = [
            {"tool": {"driver": {"name": "a"}}, "results": [_result(rule="X")]},
            {"tool": {"driver": {"name": "b"}}, "results": [_result(rule="Y")]},
        ]
        findings = parse_sarif(_log(runs=runs))
        self.assertEqual([(f.tool, f.rule_id) for f in findings], [("a", "X"), ("b", "Y")])

    def test_empty_results_is_valid(self):
        self.assertEqual(parse_sarif(_log(results=[])), ())

    def test_fingerprint_ignores_location_order_and_tool_version(self):
        one = _result(line=1)
        one["locations"] = [
            {"physicalLocation": {"artifactLocation": {"uri": "b.py"}, "region": {"startLine": 2}}},
            {"physicalLocation": {"artifactLocation": {"uri": "a.py"}, "region": {"startLine": 1}}},
        ]
        two = copy.deepcopy(one)
        two["locations"].reverse()
        a = parse_sarif(_log(results=[one]))[0]
        b = parse_sarif(_log(results=[two]))[0]
        self.assertEqual(a.fingerprint, b.fingerprint)
        self.assertEqual(a.locations, (("a.py", 1), ("b.py", 2)))

    def test_fingerprint_changes_with_message(self):
        a = parse_sarif(_log(results=[_result(text="one")]))[0]
        b = parse_sarif(_log(results=[_result(text="two")]))[0]
        self.assertNotEqual(a.fingerprint, b.fingerprint)

    def test_to_dict_shape(self):
        finding = parse_sarif(_log(results=[_result(line=4)]))[0]
        self.assertEqual(
            finding.to_dict()["locations"], [{"uri": "a.py", "start_line": 4}]
        )


class TestMalformedSarif(unittest.TestCase):
    def test_invalid_json_fails_closed(self):
        with self.assertRaises(SarifError):
            parse_sarif("{not json")

    def test_non_utf8_bytes_fail_closed(self):
        with self.assertRaises(SarifError):
            parse_sarif(b"\xff\xfe\x00")

    def test_wrong_or_missing_version(self):
        for version in ("2.0.0", None, 2.1):
            with self.subTest(version=version):
                with self.assertRaises(SarifError):
                    parse_sarif(_log(version=version, results=[]))

    def test_runs_must_be_non_empty_list(self):
        for runs in (None, [], {}, "x"):
            with self.subTest(runs=runs):
                with self.assertRaises(SarifError):
                    parse_sarif({"version": "2.1.0", "runs": runs})

    def test_run_without_driver_name(self):
        with self.assertRaises(SarifError):
            parse_sarif({"version": "2.1.0", "runs": [{"tool": {}, "results": []}]})

    def test_results_must_be_list(self):
        with self.assertRaises(SarifError):
            parse_sarif(_log(runs=[{"tool": {"driver": {"name": "t"}}, "results": {}}]))

    def test_result_missing_rule_id(self):
        bad = _result()
        del bad["ruleId"]
        with self.assertRaises(SarifError):
            parse_sarif(_log(results=[bad]))

    def test_result_missing_message_text(self):
        bad = _result()
        bad["message"] = {"text": "   "}
        with self.assertRaises(SarifError):
            parse_sarif(_log(results=[bad]))

    def test_unknown_level_rejected(self):
        with self.assertRaises(SarifError):
            parse_sarif(_log(results=[_result(level="critical")]))

    def test_bad_start_line_rejected(self):
        for line in (-1, True, "3"):
            with self.subTest(line=line):
                with self.assertRaises(SarifError):
                    parse_sarif(_log(results=[_result(line=line)]))

    def test_bad_source_type_raises_type_error(self):
        with self.assertRaises(TypeError):
            parse_sarif(42)


class TestMerge(unittest.TestCase):
    def test_same_defect_from_two_tools_is_merged(self):
        a = _finding(tool="a")
        b = _finding(tool="b")
        merged = merge_findings([a], [b])
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0].tools, ("a", "b"))
        self.assertEqual(merged[0].tool, "a")

    def test_different_message_is_not_merged(self):
        merged = merge_findings([_finding(text="one")], [_finding(text="two")])
        self.assertEqual(len(merged), 2)

    def test_identical_findings_collapse_and_keep_tools(self):
        first = _finding(tool="lint", level="warning")
        second = _finding(tool="lint", level="warning")
        merged = merge_findings([first], [second])
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0].tools, ("lint",))

    def test_duplicate_across_logs_takes_most_severe_level(self):
        warn = _finding(level="warning")
        err = _finding(level="error")
        merged = merge_findings([warn], [err])
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0].level, "error")

    def test_output_is_sorted_by_level_then_rule(self):
        findings = [
            _finding(rule="Z", level="note", text="n"),
            _finding(rule="A", level="error", text="e1"),
            _finding(rule="B", level="warning", text="w"),
            _finding(rule="A", level="error", text="e2"),
        ]
        merged = merge_findings(findings)
        self.assertEqual([m.level for m in merged], ["error", "error", "warning", "note"])
        self.assertEqual([m.rule_id for m in merged], ["A", "A", "B", "Z"])

    def test_merge_is_order_independent(self):
        a = [_finding(rule="A", text="1")]
        b = [_finding(rule="B", text="2")]
        self.assertEqual(merge_findings(a, b), merge_findings(b, a))

    def test_empty_input(self):
        self.assertEqual(merge_findings(), ())
        self.assertEqual(merge_findings([]), ())

    def test_rejects_non_normalized_items(self):
        with self.assertRaises(GateConfigError):
            merge_findings([{"not": "a finding"}])


class TestBaseline(unittest.TestCase):
    def setUp(self):
        self.finding = merge_findings([_finding()])[0]
        self.fp = self.finding.fingerprint

    def test_load_baseline_valid(self):
        entries = load_baseline([{"fingerprint": self.fp, "expires": "2024-12-31", "reason": "legacy"}])
        self.assertEqual(entries[0].expires, "2024-12-31")
        self.assertEqual(entries[0].reason, "legacy")

    def test_load_baseline_rejects_bad_entries(self):
        good = {"fingerprint": self.fp, "expires": "2024-12-31", "reason": "r"}
        bad_cases = [
            "not a list",
            [{"fingerprint": "", "expires": "2024-12-31", "reason": "r"}],
            [{**good, "expires": "2024-02-30"}],
            [{**good, "expires": "31/12/2024"}],
            [{**good, "reason": " "}],
            [good, dict(good)],
            ["x"],
        ]
        for raw in bad_cases:
            with self.subTest(raw=raw):
                with self.assertRaises(GateConfigError):
                    load_baseline(raw)

    def test_live_suppression_on_expiry_day(self):
        entry = load_baseline([{"fingerprint": self.fp, "expires": "2024-06-15", "reason": "r"}])
        result = apply_baseline([self.finding], entry, TODAY)[0]
        self.assertEqual(result.status, "suppressed")
        self.assertEqual(result.suppression_expires, "2024-06-15")

    def test_expired_suppression_is_active_again(self):
        entry = load_baseline([{"fingerprint": self.fp, "expires": "2024-06-14", "reason": "r"}])
        result = apply_baseline([self.finding], entry, TODAY)[0]
        self.assertEqual(result.status, EXPIRED)

    def test_unmatched_finding_is_active(self):
        result = apply_baseline([self.finding], [], TODAY)[0]
        self.assertEqual(result.status, ACTIVE)
        self.assertIsNone(result.suppression_reason)

    def test_apply_baseline_rejects_non_date(self):
        with self.assertRaises(GateConfigError):
            apply_baseline([self.finding], [], "2024-06-15")


class TestGate(unittest.TestCase):
    def _statuses(self, level="warning", status=ACTIVE, text="x"):
        finding = merge_findings([_finding(level=level, text=text)])[0]
        return dataclasses.replace(finding, status=status)

    def test_default_fails_on_any_error(self):
        result = evaluate_gate([self._statuses(level="error")])
        self.assertFalse(result.passed)
        self.assertEqual(result.counts["error"], 1)
        self.assertEqual(len(result.failures), 1)

    def test_default_passes_with_only_warnings(self):
        result = evaluate_gate([self._statuses(level="warning")])
        self.assertTrue(result.passed)
        self.assertEqual(result.failures, ())

    def test_cap_at_limit_passes_above_fails(self):
        findings = [self._statuses(level="warning", text=str(i)) for i in range(3)]
        self.assertTrue(evaluate_gate(findings, {"error": 0, "warning": 3}).passed)
        self.assertFalse(evaluate_gate(findings, {"error": 0, "warning": 2}).passed)

    def test_none_cap_means_unlimited(self):
        findings = [self._statuses(level="note", text=str(i)) for i in range(5)]
        self.assertTrue(evaluate_gate(findings, {"error": 0, "note": None}).passed)

    def test_suppressed_findings_do_not_count(self):
        suppressed = self._statuses(level="error", status="suppressed")
        result = evaluate_gate([suppressed])
        self.assertTrue(result.passed)
        self.assertEqual(len(result.suppressed), 1)
        self.assertEqual(result.active, ())

    def test_expired_suppression_fails_gate(self):
        expired = self._statuses(level="note", status=EXPIRED)
        result = evaluate_gate([expired], {"error": None})
        self.assertFalse(result.passed)
        self.assertEqual(result.counts["note"], 1)
        self.assertIn("expired", result.failures[0])

    def test_empty_findings_pass(self):
        result = evaluate_gate([])
        self.assertTrue(result.passed)
        self.assertEqual(result.counts, {"error": 0, "warning": 0, "note": 0, "none": 0})

    def test_invalid_thresholds(self):
        for thresholds in ({"error": -1}, {"error": True}, {"fatal": 1}, ["error"]):
            with self.subTest(thresholds=thresholds):
                with self.assertRaises(GateConfigError):
                    evaluate_gate([], thresholds)


class TestMarkdown(unittest.TestCase):
    def test_pass_summary(self):
        text = render_markdown(evaluate_gate([]))
        self.assertIn("**Status:** PASS", text)
        self.assertIn("| error | 0 |", text)
        self.assertNotIn("## Failures", text)

    def test_fail_summary_lists_failures_and_rows(self):
        finding = merge_findings([_finding(level="error", text="a|b")])[0]
        result = evaluate_gate(apply_baseline([finding], [], TODAY))
        text = render_markdown(result)
        self.assertIn("**Status:** FAIL", text)
        self.assertIn("## Failures", text)
        self.assertIn("| error | R1 | lint | active | a\\|b |", text)

    def test_rendering_is_deterministic(self):
        finding = merge_findings([_finding(level="note")])[0]
        result = evaluate_gate(apply_baseline([finding], [], TODAY))
        self.assertEqual(render_markdown(result), render_markdown(result))


class TestEndToEnd(unittest.TestCase):
    def test_two_tools_dedup_baseline_gate(self):
        shared = _result(rule="SEC1", text="secret", level="error", uri="cfg.py", line=2)
        log_a = parse_sarif(_log(tool="a", results=[shared, _result(rule="W1", level="warning")]))
        log_b = parse_sarif(_log(tool="b", results=[shared]))
        merged = merge_findings(log_a, log_b)
        self.assertEqual(len(merged), 2)
        sec = next(m for m in merged if m.rule_id == "SEC1")
        self.assertEqual(sec.tool, "a")
        baseline = load_baseline(
            [{"fingerprint": sec.fingerprint, "expires": "2024-06-14", "reason": "known"}]
        )
        result = evaluate_gate(apply_baseline(merged, baseline, TODAY))
        self.assertFalse(result.passed)
        self.assertEqual(result.counts["error"], 1)


if __name__ == "__main__":
    unittest.main()
