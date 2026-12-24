import copy
import datetime as dt
import json
import unittest

from repo_ready.sarif_gate_l23_c07 import (
    BaselineError,
    GateConfig,
    evaluate_gate,
    merge_findings,
    parse_baseline,
    render_markdown,
)
from repo_ready.sarif_normalizer_l23_c07 import SarifError, fingerprint, parse_sarif

TODAY = dt.date(2026, 6, 1)


def result(rule_id, message, uri="src/app.py", line=10, level=None):
    item = {
        "ruleId": rule_id,
        "message": {"text": message},
        "locations": [
            {"physicalLocation": {"artifactLocation": {"uri": uri}, "region": {"startLine": line}}}
        ],
    }
    if level is not None:
        item["level"] = level
    return item


def sarif(tool, *results):
    return {"version": "2.1.0", "runs": [{"tool": {"driver": {"name": tool}}, "results": list(results)}]}


SQLI = result("PY001", "Possible SQL injection", level="error")
EVAL = result("PY002", "Use of eval", uri="src/util.py", line=3, level="warning")
TODO = result("PY003", "TODO left in code", uri="src/util.py", line=7, level="note")


def fp(item):
    return parse_sarif(sarif("t", item))[0].fingerprint


def baseline(*entries):
    return {
        "suppressions": [
            {"fingerprint": f, "reason": "accepted risk", "expires": expires} for f, expires in entries
        ]
    }


class TestNormalizer(unittest.TestCase):
    def test_parses_json_text_and_normalizes_fields(self):
        findings = parse_sarif(json.dumps(sarif("bandit", result("B1", "  too \n many   spaces "))))
        self.assertEqual(len(findings), 1)
        finding = findings[0]
        self.assertEqual(finding.rule_id, "B1")
        self.assertEqual(finding.message, "too many spaces")
        self.assertEqual(finding.level, "warning")  # SARIF default level
        self.assertEqual((finding.path, finding.start_line), ("src/app.py", 10))
        self.assertEqual(finding.tools, ("bandit",))

    def test_fingerprint_is_stable_and_ignores_tool_level_and_whitespace(self):
        a = parse_sarif(sarif("tool-a", result("R", "msg  text", level="error")))[0]
        b = parse_sarif(sarif("tool-b", result("R", "msg text", level="note")))[0]
        self.assertEqual(a.fingerprint, b.fingerprint)
        self.assertEqual(a.fingerprint, fingerprint("R", "src/app.py", 10, "msg text"))
        self.assertEqual(len(a.fingerprint), 64)

    def test_fingerprint_changes_with_content(self):
        base = fp(result("R", "msg"))
        self.assertNotEqual(base, fp(result("R2", "msg")))
        self.assertNotEqual(base, fp(result("R", "other")))
        self.assertNotEqual(base, fp(result("R", "msg", uri="src/other.py")))
        self.assertNotEqual(base, fp(result("R", "msg", line=11)))

    def test_rule_id_from_rule_reference_and_missing_location(self):
        item = {"rule": {"id": "X9"}, "message": {"text": "no location"}}
        finding = parse_sarif(sarif("t", item))[0]
        self.assertEqual((finding.rule_id, finding.path, finding.start_line), ("X9", "", 0))

    def test_findings_are_sorted_deterministically(self):
        findings = parse_sarif(sarif("t", TODO, SQLI, EVAL))
        self.assertEqual([f.rule_id for f in findings], ["PY001", "PY002", "PY003"])

    def test_empty_results_are_valid(self):
        self.assertEqual(parse_sarif(sarif("t")), [])


class TestMalformedSarif(unittest.TestCase):
    def assert_rejected(self, log):
        with self.assertRaises(SarifError):
            parse_sarif(log)

    def mutated(self, mutate):
        log = copy.deepcopy(sarif("t", SQLI))
        mutate(log)
        return log

    def test_invalid_json_and_non_object(self):
        self.assert_rejected("{not json")
        self.assert_rejected(b"\xff\xfe")
        self.assert_rejected("[]")

    def test_wrong_or_missing_version(self):
        self.assert_rejected(self.mutated(lambda log: log.update(version="2.0.0")))
        self.assert_rejected(self.mutated(lambda log: log.pop("version")))

    def test_missing_runs_or_run_fields(self):
        self.assert_rejected(self.mutated(lambda log: log.pop("runs")))
        self.assert_rejected(self.mutated(lambda log: log.update(runs={})))
        self.assert_rejected(self.mutated(lambda log: log["runs"].append("run")))
        self.assert_rejected(self.mutated(lambda log: log["runs"][0].pop("tool")))
        self.assert_rejected(self.mutated(lambda log: log["runs"][0]["tool"]["driver"].update(name=" ")))
        self.assert_rejected(self.mutated(lambda log: log["runs"][0].pop("results")))

    def test_missing_or_invalid_result_fields(self):
        result_of = lambda log: log["runs"][0]["results"][0]  # noqa: E731
        self.assert_rejected(self.mutated(lambda log: log["runs"][0]["results"].append(None)))
        self.assert_rejected(self.mutated(lambda log: result_of(log).pop("ruleId")))
        self.assert_rejected(self.mutated(lambda log: result_of(log).pop("message")))
        self.assert_rejected(self.mutated(lambda log: result_of(log)["message"].update(text="")))
        self.assert_rejected(self.mutated(lambda log: result_of(log).update(level="critical")))

    def test_malformed_locations(self):
        location_of = lambda log: log["runs"][0]["results"][0]["locations"][0]  # noqa: E731
        self.assert_rejected(self.mutated(lambda log: log["runs"][0]["results"][0].update(locations={})))
        self.assert_rejected(self.mutated(lambda log: location_of(log).pop("physicalLocation")))
        self.assert_rejected(
            self.mutated(lambda log: location_of(log)["physicalLocation"].pop("artifactLocation"))
        )
        for bad_line in (0, -1, "10", True):
            self.assert_rejected(
                self.mutated(
                    lambda log: location_of(log)["physicalLocation"]["region"].update(startLine=bad_line)
                )
            )

    def test_malformed_log_fails_the_whole_gate(self):
        with self.assertRaises(SarifError):
            evaluate_gate([sarif("ok", SQLI), {"version": "2.1.0"}], None, GateConfig(), TODAY)


class TestDeduplication(unittest.TestCase):
    def test_same_finding_from_two_tools_is_merged(self):
        a = parse_sarif(sarif("semgrep", result("R", "msg", level="note")))
        b = parse_sarif(sarif("codeql", result("R", "msg", level="error")))
        merged = merge_findings([a, b])
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0].tools, ("codeql", "semgrep"))
        self.assertEqual(merged[0].level, "error")

    def test_duplicates_within_one_log_collapse(self):
        merged = merge_findings([parse_sarif(sarif("t", SQLI, SQLI, EVAL))])
        self.assertEqual([f.rule_id for f in merged], ["PY001", "PY002"])
        self.assertEqual(merged[0].tools, ("t",))

    def test_merge_is_order_independent(self):
        a = parse_sarif(sarif("a", SQLI, EVAL))
        b = parse_sarif(sarif("b", EVAL, TODO))
        self.assertEqual(merge_findings([a, b]), merge_findings([b, a]))

    def test_gate_counts_deduplicated_findings_once(self):
        gate = evaluate_gate([sarif("a", SQLI), sarif("b", SQLI)], None, GateConfig(max_error=1), TODAY)
        self.assertTrue(gate.passed)
        self.assertEqual(gate.counts["error"], 1)


class TestSuppressions(unittest.TestCase):
    def test_active_suppression_hides_finding(self):
        gate = evaluate_gate([sarif("t", SQLI)], baseline((fp(SQLI), "2026-12-31")), GateConfig(), TODAY)
        self.assertTrue(gate.passed)
        self.assertEqual(len(gate.suppressed), 1)
        self.assertEqual(gate.active, ())

    def test_suppression_is_valid_through_expiry_date(self):
        gate = evaluate_gate([sarif("t", SQLI)], baseline((fp(SQLI), "2026-06-01")), GateConfig(), TODAY)
        self.assertTrue(gate.passed)

    def test_expired_suppression_fails_gate_as_active(self):
        gate = evaluate_gate([sarif("t", SQLI)], baseline((fp(SQLI), "2026-05-31")), GateConfig(), TODAY)
        self.assertFalse(gate.passed)
        self.assertEqual([f.rule_id for f in gate.active], ["PY001"])
        self.assertEqual([f.rule_id for f in gate.expired], ["PY001"])
        self.assertEqual(gate.suppressed, ())
        self.assertEqual(gate.counts["error"], 1)

    def test_mixed_active_and_expired(self):
        entries = baseline((fp(SQLI), "2027-01-01"), (fp(EVAL), "2020-01-01"))
        gate = evaluate_gate([sarif("t", SQLI, EVAL)], entries, GateConfig(max_warning=0), TODAY)
        self.assertEqual([f.rule_id for f in gate.suppressed], ["PY001"])
        self.assertEqual([f.rule_id for f in gate.expired], ["PY002"])
        self.assertFalse(gate.passed)

    def test_unmatched_suppression_is_ignored(self):
        gate = evaluate_gate([sarif("t", EVAL)], baseline(("0" * 64, "2027-01-01")), GateConfig(), TODAY)
        self.assertEqual(gate.suppressed, ())
        self.assertTrue(gate.passed)

    def test_malformed_baseline_fails_closed(self):
        bad = [
            None,
            {},
            {"suppressions": {}},
            {"suppressions": ["x"]},
            {"suppressions": [{"fingerprint": "a", "reason": "r"}]},
            {"suppressions": [{"fingerprint": "a", "reason": "", "expires": "2027-01-01"}]},
            {"suppressions": [{"fingerprint": "a", "reason": "r", "expires": "2027-13-01"}]},
            {"suppressions": [{"fingerprint": "a", "reason": "r", "expires": "soon"}]},
            baseline(("a", "2027-01-01"), ("a", "2028-01-01")),
        ]
        for document in bad:
            with self.subTest(document=document), self.assertRaises(BaselineError):
                parse_baseline(document)

    def test_parse_baseline_returns_dates(self):
        parsed = parse_baseline(baseline(("abc", "2027-01-02")))
        self.assertEqual(parsed["abc"].expires, dt.date(2027, 1, 2))
        self.assertEqual(parsed["abc"].reason, "accepted risk")


class TestGateThresholds(unittest.TestCase):
    logs = [sarif("t", SQLI, EVAL, TODO)]

    def test_default_config_fails_on_any_error(self):
        gate = evaluate_gate(self.logs, None, GateConfig(), TODAY)
        self.assertFalse(gate.passed)
        self.assertEqual(gate.counts, {"error": 1, "warning": 1, "note": 1})
        self.assertEqual(gate.violations, ("1 active error finding(s) exceed cap 0",))

    def test_passes_at_cap(self):
        config = GateConfig(max_error=1, max_warning=1, max_note=1)
        self.assertTrue(evaluate_gate(self.logs, None, config, TODAY).passed)

    def test_each_level_cap_can_fail(self):
        for level in ("error", "warning", "note"):
            caps = {"max_error": 5, "max_warning": 5, "max_note": 5, f"max_{level}": 0}
            gate = evaluate_gate(self.logs, None, GateConfig(**caps), TODAY)
            with self.subTest(level=level):
                self.assertFalse(gate.passed)
                self.assertEqual(len(gate.violations), 1)
                self.assertIn(level, gate.violations[0])

    def test_unlimited_caps_pass(self):
        config = GateConfig(max_error=None, max_warning=None, max_note=None)
        self.assertTrue(evaluate_gate(self.logs, None, config, TODAY).passed)

    def test_level_none_is_never_gated(self):
        logs = [sarif("t", result("INFO", "fyi", level="none"))]
        gate = evaluate_gate(logs, None, GateConfig(max_error=0, max_warning=0, max_note=0), TODAY)
        self.assertTrue(gate.passed)

    def test_invalid_caps_rejected(self):
        for bad in (-1, 1.5, "1", True):
            with self.subTest(cap=bad), self.assertRaises(ValueError):
                GateConfig(max_warning=bad)


class TestMarkdown(unittest.TestCase):
    def test_render_is_deterministic_and_complete(self):
        config = GateConfig(max_error=0, max_warning=None, max_note=3)
        entries = baseline((fp(EVAL), "2020-01-01"), (fp(TODO), "2027-01-01"))
        logs = [sarif("b", SQLI, EVAL, TODO), sarif("a", SQLI)]
        reordered = [sarif("a", SQLI), sarif("b", TODO, EVAL, SQLI)]
        first = render_markdown(evaluate_gate(logs, entries, config, TODAY), config)
        second = render_markdown(evaluate_gate(reordered, entries, config, TODAY), config)
        self.assertEqual(first, second)
        self.assertTrue(first.startswith("# SARIF gate: FAIL\n"))
        self.assertIn("| error | 1 | 0 |", first)
        self.assertIn("| warning | 1 | unlimited |", first)
        self.assertIn("| note | 0 | 3 |", first)
        self.assertIn("Suppressed: 1, expired suppressions: 1", first)
        self.assertIn("- 1 active error finding(s) exceed cap 0", first)
        self.assertIn("`PY001` src/app.py:10 - Possible SQL injection [a, b]", first)
        self.assertIn("`PY002` src/util.py:3 - Use of eval [b]", first)
        self.assertIn("(suppression expired)", first)
        self.assertNotIn("PY003", first)

    def test_render_pass_without_findings(self):
        config = GateConfig()
        text = render_markdown(evaluate_gate([sarif("t")], None, config, TODAY), config)
        self.assertTrue(text.startswith("# SARIF gate: PASS\n"))
        self.assertNotIn("## Violations", text)
        self.assertNotIn("## Active findings", text)


if __name__ == "__main__":
    unittest.main()
