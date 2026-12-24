import copy
import datetime as dt
import json
import unittest

from repo_ready.sarif_gate_l23_d07 import (
    GateThresholds,
    apply_baseline,
    evaluate_gate,
    load_baseline,
    merge_findings,
    render_markdown,
)
from repo_ready.sarif_normalizer_l23_d07 import SarifError, fingerprint, parse_sarif

TODAY = dt.date(2026, 6, 1)


def _result(rule, message, uri="src/app.py", line=10, level=None):
    result = {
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
        result["level"] = level
    return result


def _log(tool, results):
    return {
        "version": "2.1.0",
        "runs": [{"tool": {"driver": {"name": tool}}, "results": results}],
    }


def _triage(findings, baseline=None, today=TODAY):
    suppressions = load_baseline(baseline or {"version": 1, "suppressions": []})
    return apply_baseline(merge_findings(findings), suppressions, today)


class TestParseSarif(unittest.TestCase):
    def test_normalizes_result_fields(self):
        doc = _log("bandit", [_result("B101", "  assert   used\n", uri="./src\\app.py", level="error")])
        (finding,) = parse_sarif(json.dumps(doc))
        self.assertEqual(finding.tool, "bandit")
        self.assertEqual(finding.rule_id, "B101")
        self.assertEqual(finding.level, "error")
        self.assertEqual(finding.message, "assert used")
        self.assertEqual(finding.path, "src/app.py")
        self.assertEqual(finding.start_line, 10)
        self.assertEqual(finding.fingerprint, fingerprint("B101", "src/app.py", "assert used"))

    def test_level_defaults_to_warning_and_location_is_optional(self):
        doc = _log("t", [{"ruleId": "R1", "message": {"text": "m"}}])
        (finding,) = parse_sarif(doc)
        self.assertEqual(finding.level, "warning")
        self.assertEqual(finding.path, "")
        self.assertIsNone(finding.start_line)

    def test_rule_id_from_rule_reference(self):
        doc = _log("t", [{"rule": {"id": "R9"}, "message": {"text": "m"}}])
        self.assertEqual(parse_sarif(doc)[0].rule_id, "R9")

    def test_fingerprint_ignores_line_level_and_tool(self):
        a = parse_sarif(_log("a", [_result("R1", "msg", line=1, level="error")]))[0]
        b = parse_sarif(_log("b", [_result("R1", "msg", line=99, level="note")]))[0]
        self.assertEqual(a.fingerprint, b.fingerprint)
        self.assertRegex(a.fingerprint, r"^[0-9a-f]{64}$")

    def test_fingerprint_changes_with_content(self):
        base = fingerprint("R1", "a.py", "msg")
        self.assertNotEqual(base, fingerprint("R2", "a.py", "msg"))
        self.assertNotEqual(base, fingerprint("R1", "b.py", "msg"))
        self.assertNotEqual(base, fingerprint("R1", "a.py", "other"))

    def test_empty_runs_and_results_are_valid(self):
        self.assertEqual(parse_sarif({"version": "2.1.0", "runs": []}), [])
        self.assertEqual(parse_sarif(_log("t", [])), [])


class TestMalformedSarif(unittest.TestCase):
    def assert_rejected(self, doc):
        with self.assertRaises(SarifError):
            parse_sarif(doc)

    def test_invalid_json(self):
        self.assert_rejected("{not json")
        self.assert_rejected(b"\xff\xfe")

    def test_top_level_structure(self):
        self.assert_rejected([])
        self.assert_rejected({"runs": []})
        self.assert_rejected({"version": "2.0.0", "runs": []})
        self.assert_rejected({"version": "2.1.0"})
        self.assert_rejected({"version": "2.1.0", "runs": {}})

    def test_missing_run_fields(self):
        good = _log("t", [_result("R1", "m")])
        mutations = [
            lambda run: run.pop("tool"),
            lambda run: run["tool"].pop("driver"),
            lambda run: run["tool"]["driver"].pop("name"),
            lambda run: run["tool"]["driver"].update(name="  "),
            lambda run: run.pop("results"),
            lambda run: run.update(results="nope"),
        ]
        for mutate in mutations:
            doc = copy.deepcopy(good)
            mutate(doc["runs"][0])
            with self.subTest(doc=doc):
                self.assert_rejected(doc)
        self.assert_rejected({"version": "2.1.0", "runs": ["run"]})

    def test_missing_result_fields(self):
        mutations = [
            lambda r: r.pop("ruleId"),
            lambda r: r.pop("message"),
            lambda r: r["message"].pop("text"),
            lambda r: r.update(message="text"),
            lambda r: r.update(level="critical"),
            lambda r: r.update(locations={}),
            lambda r: r["locations"][0]["physicalLocation"].pop("artifactLocation"),
            lambda r: r["locations"][0]["physicalLocation"]["artifactLocation"].pop("uri"),
            lambda r: r["locations"][0]["physicalLocation"]["region"].update(startLine=0),
            lambda r: r["locations"][0]["physicalLocation"]["region"].update(startLine="3"),
        ]
        for mutate in mutations:
            result = _result("R1", "m")
            mutate(result)
            with self.subTest(result=result):
                self.assert_rejected(_log("t", [result]))
        self.assert_rejected(_log("t", [None]))


class TestDeduplication(unittest.TestCase):
    def test_merges_same_finding_across_tools(self):
        findings = parse_sarif(_log("semgrep", [_result("R1", "msg", line=4, level="warning")]))
        findings += parse_sarif(_log("codeql", [_result("R1", "msg", line=5, level="error")]))
        (merged,) = merge_findings(findings)
        self.assertEqual(merged.tools, ("codeql", "semgrep"))
        self.assertEqual(merged.level, "error")
        self.assertEqual(merged.start_line, 5)
        self.assertEqual(merged.occurrences, 2)

    def test_distinct_findings_are_kept_and_sorted(self):
        findings = parse_sarif(
            _log(
                "t",
                [
                    _result("R2", "b", uri="z.py", level="note"),
                    _result("R1", "a", uri="b.py", level="error"),
                    _result("R3", "c", uri="a.py", level="error"),
                ],
            )
        )
        merged = merge_findings(findings)
        self.assertEqual([m.rule_id for m in merged], ["R3", "R1", "R2"])

    def test_merge_is_order_independent(self):
        findings = parse_sarif(
            _log("a", [_result("R1", "x", level="note"), _result("R2", "y")])
        ) + parse_sarif(_log("b", [_result("R1", "x", level="error")]))
        self.assertEqual(merge_findings(findings), merge_findings(list(reversed(findings))))


class TestBaseline(unittest.TestCase):
    def setUp(self):
        self.findings = parse_sarif(
            _log("t", [_result("R1", "first", level="error"), _result("R2", "second", level="error")])
        )
        self.fp1 = self.findings[0].fingerprint

    def _baseline(self, expires, fp=None):
        return {
            "version": 1,
            "suppressions": [{"fingerprint": fp or self.fp1, "reason": "legacy", "expires": expires}],
        }

    def test_active_suppression_hides_finding(self):
        triage = _triage(self.findings, self._baseline("2026-12-31"))
        self.assertEqual([f.rule_id for f in triage.suppressed], ["R1"])
        self.assertEqual([f.rule_id for f in triage.active], ["R2"])
        self.assertEqual(triage.expired, ())

    def test_suppression_valid_through_expiry_date(self):
        triage = _triage(self.findings, self._baseline(TODAY.isoformat()))
        self.assertEqual(len(triage.suppressed), 1)
        self.assertEqual(triage.expired, ())

    def test_expired_suppression_becomes_active(self):
        triage = _triage(self.findings, self._baseline("2026-05-31"))
        self.assertEqual(triage.suppressed, ())
        self.assertEqual(sorted(f.rule_id for f in triage.active), ["R1", "R2"])
        self.assertEqual([f.rule_id for f in triage.expired], ["R1"])

    def test_unmatched_suppression_is_ignored(self):
        triage = _triage(self.findings, self._baseline("2026-12-31", fp="0" * 64))
        self.assertEqual(len(triage.active), 2)

    def test_invalid_baselines_fail_closed(self):
        entry = {"fingerprint": self.fp1, "reason": "legacy", "expires": "2026-12-31"}
        bad = [
            None,
            {"version": 2, "suppressions": []},
            {"version": 1},
            {"version": 1, "suppressions": ["x"]},
            {"version": 1, "suppressions": [dict(entry, fingerprint="abc")]},
            {"version": 1, "suppressions": [dict(entry, reason="")]},
            {"version": 1, "suppressions": [{k: v for k, v in entry.items() if k != "expires"}]},
            {"version": 1, "suppressions": [dict(entry, expires="2026-13-01")]},
            {"version": 1, "suppressions": [dict(entry, expires="20261231")]},
            {"version": 1, "suppressions": [entry, entry]},
        ]
        for baseline in bad:
            with self.subTest(baseline=baseline), self.assertRaises(SarifError):
                load_baseline(baseline)


class TestGate(unittest.TestCase):
    def setUp(self):
        self.findings = parse_sarif(
            _log(
                "t",
                [
                    _result("E1", "e", level="error"),
                    _result("W1", "w1", level="warning"),
                    _result("W2", "w2", level="warning"),
                    _result("N1", "n", level="note"),
                    _result("X1", "x", level="none"),
                ],
            )
        )

    def test_counts_by_level(self):
        result = evaluate_gate(_triage(self.findings), GateThresholds(error=None))
        self.assertEqual(dict(result.counts), {"error": 1, "warning": 2, "note": 1})
        self.assertTrue(result.passed)

    def test_default_thresholds_fail_on_any_error(self):
        result = evaluate_gate(_triage(self.findings), GateThresholds())
        self.assertFalse(result.passed)
        self.assertEqual(result.violations, ("1 active error finding(s) exceed cap of 0",))

    def test_caps_at_boundary_pass(self):
        result = evaluate_gate(_triage(self.findings), GateThresholds(error=1, warning=2, note=1))
        self.assertTrue(result.passed)

    def test_each_cap_can_fail(self):
        for thresholds, level in [
            (GateThresholds(error=0, warning=None, note=None), "error"),
            (GateThresholds(error=1, warning=1, note=None), "warning"),
            (GateThresholds(error=1, warning=2, note=0), "note"),
        ]:
            with self.subTest(level=level):
                result = evaluate_gate(_triage(self.findings), thresholds)
                self.assertFalse(result.passed)
                self.assertEqual(len(result.violations), 1)
                self.assertIn(level, result.violations[0])

    def test_suppressed_findings_do_not_count(self):
        baseline = {
            "version": 1,
            "suppressions": [
                {"fingerprint": self.findings[0].fingerprint, "reason": "ok", "expires": "2027-01-01"}
            ],
        }
        result = evaluate_gate(_triage(self.findings, baseline), GateThresholds())
        self.assertTrue(result.passed)
        self.assertEqual(result.counts["error"], 0)

    def test_expired_suppression_fails_gate(self):
        warning_fp = self.findings[1].fingerprint
        baseline = {
            "version": 1,
            "suppressions": [{"fingerprint": warning_fp, "reason": "ok", "expires": "2026-01-01"}],
        }
        result = evaluate_gate(_triage(self.findings, baseline), GateThresholds(error=None))
        self.assertFalse(result.passed)
        self.assertEqual(result.counts["warning"], 2)
        self.assertEqual(result.violations, ("1 suppression(s) expired",))

    def test_invalid_thresholds_rejected(self):
        for kwargs in ({"error": -1}, {"warning": 1.5}, {"note": True}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                GateThresholds(**kwargs)


class TestMarkdown(unittest.TestCase):
    def test_render_is_deterministic(self):
        first = parse_sarif(_log("a", [_result("R1", "pipe | here", level="error")]))
        second = parse_sarif(_log("b", [_result("R2", "warn", uri="lib.py", line=3)]))
        thresholds = GateThresholds(warning=5)
        one = render_markdown(evaluate_gate(_triage(first + second), thresholds))
        two = render_markdown(evaluate_gate(_triage(second + first), thresholds))
        self.assertEqual(one, two)
        self.assertEqual(
            one,
            "# SARIF Gate Summary\n"
            "\n"
            "**Status:** FAIL\n"
            "\n"
            "| Level | Active | Cap |\n"
            "| --- | ---: | ---: |\n"
            "| error | 1 | 0 |\n"
            "| warning | 1 | 5 |\n"
            "| note | 0 | unlimited |\n"
            "\n"
            "Suppressed: 0, Expired suppressions: 0\n"
            "\n"
            "## Violations\n"
            "\n"
            "- 1 active error finding(s) exceed cap of 0\n"
            "\n"
            "## Active Findings\n"
            "\n"
            "| Level | Rule | Location | Tools | Message | Note |\n"
            "| --- | --- | --- | --- | --- | --- |\n"
            "| error | R1 | src/app.py:10 | a | pipe \\| here |  |\n"
            "| warning | R2 | lib.py:3 | b | warn |  |\n",
        )

    def test_render_marks_expired_and_passing(self):
        findings = parse_sarif(_log("a", [_result("R1", "m", level="note")]))
        baseline = {
            "version": 1,
            "suppressions": [{"fingerprint": findings[0].fingerprint, "reason": "x", "expires": "2020-01-01"}],
        }
        text = render_markdown(evaluate_gate(_triage(findings, baseline), GateThresholds()))
        self.assertIn("**Status:** FAIL", text)
        self.assertIn("suppression expired |", text)
        clean = render_markdown(evaluate_gate(_triage([]), GateThresholds()))
        self.assertIn("**Status:** PASS", clean)
        self.assertNotIn("## Active Findings", clean)


if __name__ == "__main__":
    unittest.main()
