import datetime as dt
import json
import unittest

from repo_ready.sarif_gate_l23_b07 import (
    BaselineError,
    Thresholds,
    apply_baseline,
    dedupe,
    evaluate_gate,
    parse_baseline,
    render_markdown,
    run_gate,
)
from repo_ready.sarif_normalizer_l23_b07 import SarifError, fingerprint, parse_sarif

TODAY = dt.date(2026, 6, 1)


def _result(rule_id="R1", message="Bad thing", uri="src/app.py", line=10, level="error"):
    result = {
        "ruleId": rule_id,
        "message": {"text": message},
        "locations": [
            {"physicalLocation": {"artifactLocation": {"uri": uri}, "region": {"startLine": line}}}
        ],
    }
    if level is not None:
        result["level"] = level
    return result


def _log(tool="toolA", results=None, rules=None):
    driver = {"name": tool}
    if rules is not None:
        driver["rules"] = rules
    return {"version": "2.1.0", "runs": [{"tool": {"driver": driver}, "results": results or []}]}


class TestNormalizer(unittest.TestCase):
    def test_parses_json_text_and_normalizes_fields(self):
        log = _log(results=[_result(uri=".\\src\\app.py", message="  Bad \n thing ")])
        [finding] = parse_sarif(json.dumps(log))
        self.assertEqual(finding.rule_id, "R1")
        self.assertEqual(finding.level, "error")
        self.assertEqual(finding.path, "src/app.py")
        self.assertEqual(finding.start_line, 10)
        self.assertEqual(finding.tools, ("toolA",))
        self.assertEqual(finding.fingerprint, fingerprint("R1", "src/app.py", 10, "Bad thing"))

    def test_fingerprint_is_stable_and_content_sensitive(self):
        base = fingerprint("R1", "a.py", 1, "msg")
        self.assertEqual(base, fingerprint("R1", "a.py", 1, " msg "))
        self.assertRegex(base, r"^[0-9a-f]{64}$")
        self.assertNotEqual(base, fingerprint("R2", "a.py", 1, "msg"))
        self.assertNotEqual(base, fingerprint("R1", "b.py", 1, "msg"))
        self.assertNotEqual(base, fingerprint("R1", "a.py", 2, "msg"))

    def test_level_falls_back_to_rule_default_then_warning(self):
        rules = [{"id": "R1", "defaultConfiguration": {"level": "note"}}]
        log = _log(results=[_result("R1", level=None), _result("R2", level=None)], rules=rules)
        levels = {f.rule_id: f.level for f in parse_sarif(log)}
        self.assertEqual(levels, {"R1": "note", "R2": "warning"})

    def test_result_without_location(self):
        result = {"ruleId": "R1", "message": {"text": "m"}}
        [finding] = parse_sarif(_log(results=[result]))
        self.assertEqual((finding.path, finding.start_line), ("", 0))


class TestMalformedSarif(unittest.TestCase):
    def assertRejected(self, document):
        with self.assertRaises(SarifError):
            parse_sarif(document)

    def test_invalid_json_and_top_level(self):
        self.assertRejected("{not json")
        self.assertRejected("[]")
        self.assertRejected({"version": "2.0.0", "runs": []})
        self.assertRejected({"version": "2.1.0"})
        self.assertRejected({"version": "2.1.0", "runs": {}})

    def test_missing_run_fields(self):
        self.assertRejected({"version": "2.1.0", "runs": ["x"]})
        self.assertRejected({"version": "2.1.0", "runs": [{"results": []}]})
        self.assertRejected({"version": "2.1.0", "runs": [{"tool": {}, "results": []}]})
        self.assertRejected({"version": "2.1.0", "runs": [{"tool": {"driver": {}}, "results": []}]})
        self.assertRejected({"version": "2.1.0", "runs": [{"tool": {"driver": {"name": "t"}}}]})
        self.assertRejected(_log(rules=[{"defaultConfiguration": {"level": "error"}}]))

    def test_missing_or_invalid_result_fields(self):
        no_rule = _result()
        del no_rule["ruleId"]
        no_message = _result()
        del no_message["message"]
        bad_locations = [
            {**_result(), "locations": "src/app.py"},
            {**_result(), "locations": [{}]},
            {**_result(), "locations": [{"physicalLocation": {"artifactLocation": {}}}]},
        ]
        for result in [no_rule, no_message, _result(message=""), _result(level="fatal"),
                       _result(line=-1), _result(line="10"), "oops", *bad_locations]:
            with self.subTest(result=result):
                self.assertRejected(_log(results=[result]))

    def test_gate_fails_closed_on_malformed_input(self):
        with self.assertRaises(SarifError):
            run_gate([_log(), {"version": "2.1.0"}], None, Thresholds(), TODAY)


class TestDeduplication(unittest.TestCase):
    def test_merges_same_finding_across_tools(self):
        a = parse_sarif(_log("toolB", [_result(level="warning")]))
        b = parse_sarif(_log("toolA", [_result(level="error"), _result(rule_id="R2")]))
        merged = dedupe(a + b)
        self.assertEqual(len(merged), 2)
        r1 = next(f for f in merged if f.rule_id == "R1")
        self.assertEqual(r1.tools, ("toolA", "toolB"))
        self.assertEqual(r1.level, "error")

    def test_duplicate_within_one_run(self):
        findings = parse_sarif(_log(results=[_result(), _result()]))
        self.assertEqual(len(dedupe(findings)), 1)

    def test_order_independent(self):
        a = parse_sarif(_log("toolA", [_result(), _result(rule_id="R2")]))
        b = parse_sarif(_log("toolB", [_result(rule_id="R3")]))
        self.assertEqual(dedupe(a + b), dedupe(b + a))


class TestBaseline(unittest.TestCase):
    def setUp(self):
        self.findings = dedupe(parse_sarif(_log(results=[_result("R1"), _result("R2")])))
        self.fp1, self.fp2 = (f.fingerprint for f in sorted(self.findings, key=lambda f: f.rule_id))

    def test_active_suppression_hides_finding(self):
        baseline = parse_baseline({"suppressions": [{"fingerprint": self.fp1, "reason": "legacy", "expires": "2026-06-01"}]})
        triage = apply_baseline(self.findings, baseline, TODAY)
        self.assertEqual([f.fingerprint for f in triage.suppressed], [self.fp1])
        self.assertEqual([f.fingerprint for f in triage.active], [self.fp2])
        self.assertEqual(triage.expired, ())

    def test_suppression_without_expiry_never_expires(self):
        baseline = parse_baseline({"suppressions": [{"fingerprint": self.fp1, "reason": "legacy"}]})
        triage = apply_baseline(self.findings, baseline, dt.date(2999, 1, 1))
        self.assertEqual(len(triage.suppressed), 1)

    def test_expired_suppression_counts_as_active_and_fails_gate(self):
        baseline = {"suppressions": [
            {"fingerprint": self.fp1, "reason": "legacy", "expires": "2026-05-31"},
            {"fingerprint": self.fp2, "reason": "legacy", "expires": "2027-01-01"},
        ]}
        result = run_gate([_log(results=[_result("R1"), _result("R2")])], baseline, Thresholds(error=0), TODAY)
        self.assertFalse(result.passed)
        self.assertEqual(result.triage.expired, (self.fp1,))
        self.assertEqual([f.fingerprint for f in result.triage.active], [self.fp1])
        self.assertEqual(result.counts["error"], 1)

    def test_malformed_baseline_rejected(self):
        bad = [
            [],
            {},
            {"suppressions": ["x"]},
            {"suppressions": [{"fingerprint": "abc", "reason": "r"}]},
            {"suppressions": [{"fingerprint": self.fp1, "reason": ""}]},
            {"suppressions": [{"fingerprint": self.fp1, "reason": "r", "expires": "tomorrow"}]},
            {"suppressions": [{"fingerprint": self.fp1, "reason": "r", "expires": 20260101}]},
            {"suppressions": [{"fingerprint": self.fp1, "reason": "r"}] * 2},
        ]
        for document in bad:
            with self.subTest(document=document), self.assertRaises(BaselineError):
                parse_baseline(document)


class TestGate(unittest.TestCase):
    def _triage(self, *levels):
        results = [_result(rule_id=f"R{i}", level=level) for i, level in enumerate(levels)]
        return apply_baseline(dedupe(parse_sarif(_log(results=results))), [], TODAY)

    def test_default_thresholds_fail_on_any_error(self):
        self.assertTrue(evaluate_gate(self._triage("warning", "note"), Thresholds()).passed)
        result = evaluate_gate(self._triage("error"), Thresholds())
        self.assertFalse(result.passed)
        self.assertEqual(result.violations, ("error: 1 active finding(s) exceed cap 0",))

    def test_caps_are_inclusive(self):
        triage = self._triage("warning", "warning", "note", "note", "note")
        self.assertTrue(evaluate_gate(triage, Thresholds(warning=2, note=3)).passed)
        result = evaluate_gate(triage, Thresholds(warning=1, note=2))
        self.assertFalse(result.passed)
        self.assertEqual(len(result.violations), 2)
        self.assertEqual(dict(result.counts), {"error": 0, "warning": 2, "note": 3})

    def test_unlimited_caps_and_none_level_ignored(self):
        triage = self._triage("error", "error", "none")
        self.assertTrue(evaluate_gate(triage, Thresholds(error=None)).passed)

    def test_invalid_thresholds_rejected(self):
        for kwargs in ({"error": -1}, {"warning": 1.5}, {"note": True}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                Thresholds(**kwargs)


class TestMarkdown(unittest.TestCase):
    def test_render_is_deterministic(self):
        logs_a = [_log("toolA", [_result(message="a | b")]), _log("toolB", [_result("R2", level="note")])]
        logs_b = list(reversed(logs_a))
        first = render_markdown(run_gate(logs_a, None, Thresholds(), TODAY))
        second = render_markdown(run_gate(logs_b, None, Thresholds(), TODAY))
        self.assertEqual(first, second)
        self.assertTrue(first.startswith("# SARIF gate: FAIL\n"))
        self.assertIn("| error | 1 | 0 |", first)
        self.assertIn("| note | 1 | unlimited |", first)
        self.assertIn("a \\| b", first)
        self.assertIn("## Violations", first)
        self.assertLess(first.index("| error | R1"), first.index("| note | R2"))

    def test_render_pass_marks_expired_suppressions(self):
        log = _log(results=[_result(level="warning")])
        [finding] = parse_sarif(log)
        baseline = {"suppressions": [{"fingerprint": finding.fingerprint, "reason": "r", "expires": "2020-01-01"}]}
        text = render_markdown(run_gate([log], baseline, Thresholds(), TODAY))
        self.assertTrue(text.startswith("# SARIF gate: PASS\n"))
        self.assertIn("Expired suppressions: 1", text)
        self.assertIn("(suppression expired)", text)
        self.assertNotIn("## Violations", text)


if __name__ == "__main__":
    unittest.main()
