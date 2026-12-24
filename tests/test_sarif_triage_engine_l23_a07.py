import copy
import json
import unittest
from datetime import date

from repo_ready.sarif_gate_l23_a07 import (
    BaselineError,
    GateThresholds,
    deduplicate,
    evaluate_gate,
    parse_baseline,
    render_markdown,
)
from repo_ready.sarif_normalizer_l23_a07 import SarifError, fingerprint, parse_sarif

TODAY = date(2026, 6, 15)


def result(rule="R1", message="bad thing", uri="src/app.py", line=3, level="error"):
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


def sarif(*runs):
    return {
        "version": "2.1.0",
        "runs": [
            {"tool": {"driver": {"name": tool}}, "results": list(results)}
            for tool, results in runs
        ],
    }


def baseline(*entries):
    return {
        "version": 1,
        "suppressions": [
            {"fingerprint": fp, "reason": "accepted risk", "expires": expires}
            for fp, expires in entries
        ],
    }


class TestParseSarif(unittest.TestCase):
    def test_normalizes_result_fields(self) -> None:
        log = sarif(("semgrep", [result(uri="./src\\app.py", message="  bad\n thing ")]))
        (finding,) = parse_sarif(json.dumps(log))
        self.assertEqual(finding.tool, "semgrep")
        self.assertEqual(finding.rule_id, "R1")
        self.assertEqual(finding.level, "error")
        self.assertEqual(finding.message, "bad thing")
        self.assertEqual(finding.path, "src/app.py")
        self.assertEqual(finding.start_line, 3)
        self.assertEqual(finding.fingerprint, fingerprint("R1", "src/app.py", "bad thing"))

    def test_level_defaults_to_rule_configuration_then_warning(self) -> None:
        log = sarif(("t", [result(rule="R1", level=None), result(rule="R2", level=None)]))
        log["runs"][0]["tool"]["driver"]["rules"] = [
            {"id": "R1", "defaultConfiguration": {"level": "note"}}
        ]
        levels = {finding.rule_id: finding.level for finding in parse_sarif(log)}
        self.assertEqual(levels, {"R1": "note", "R2": "warning"})

    def test_result_without_location(self) -> None:
        entry = result()
        del entry["locations"]
        (finding,) = parse_sarif(sarif(("t", [entry])))
        self.assertEqual((finding.path, finding.start_line), ("", None))

    def test_fingerprint_is_stable_and_ignores_tool_line_and_level(self) -> None:
        first = parse_sarif(sarif(("a", [result(line=3, level="error")])))[0]
        second = parse_sarif(sarif(("b", [result(line=90, level="note")])))[0]
        self.assertRegex(first.fingerprint, r"^[0-9a-f]{64}$")
        self.assertEqual(first.fingerprint, second.fingerprint)

    def test_fingerprint_distinguishes_rule_path_and_message(self) -> None:
        base = fingerprint("R1", "a.py", "m")
        self.assertNotEqual(base, fingerprint("R2", "a.py", "m"))
        self.assertNotEqual(base, fingerprint("R1", "b.py", "m"))
        self.assertNotEqual(base, fingerprint("R1", "a.py", "n"))

    def test_output_order_is_independent_of_input_order(self) -> None:
        results = [result(rule=f"R{i}", uri=f"f{i}.py") for i in range(5)]
        forward = parse_sarif(sarif(("t", results)))
        backward = parse_sarif(sarif(("t", list(reversed(results)))))
        self.assertEqual(forward, backward)


class TestMalformedSarif(unittest.TestCase):
    def assert_rejected(self, log) -> None:
        with self.assertRaises(SarifError):
            parse_sarif(log)

    def test_invalid_json(self) -> None:
        self.assert_rejected("{not json")

    def test_non_object_root(self) -> None:
        self.assert_rejected("[]")

    def test_wrong_or_missing_version(self) -> None:
        log = sarif(("t", [result()]))
        for version in ("2.0.0", None):
            bad = dict(log, version=version)
            self.assert_rejected(bad)

    def test_missing_runs(self) -> None:
        self.assert_rejected({"version": "2.1.0"})

    def test_missing_required_run_fields(self) -> None:
        mutations = [
            lambda run: run.pop("tool"),
            lambda run: run["tool"].pop("driver"),
            lambda run: run["tool"]["driver"].pop("name"),
            lambda run: run["tool"]["driver"].update(name="  "),
            lambda run: run.pop("results"),
            lambda run: run.update(results={}),
            lambda run: run["tool"]["driver"].update(rules=[{"name": "no id"}]),
        ]
        for mutate in mutations:
            log = sarif(("t", [result()]))
            mutate(log["runs"][0])
            with self.subTest(log=log):
                self.assert_rejected(log)

    def test_missing_required_result_fields(self) -> None:
        mutations = [
            lambda res: res.pop("ruleId"),
            lambda res: res.pop("message"),
            lambda res: res["message"].pop("text"),
            lambda res: res.update(level="critical"),
            lambda res: res.update(locations={}),
            lambda res: res.update(locations=["src/app.py"]),
            lambda res: res["locations"][0]["physicalLocation"]["region"].update(startLine=0),
            lambda res: res["locations"][0]["physicalLocation"]["artifactLocation"].update(uri=5),
        ]
        for mutate in mutations:
            log = sarif(("t", [result()]))
            mutate(log["runs"][0]["results"][0])
            with self.subTest(log=log):
                self.assert_rejected(log)

    def test_non_object_result(self) -> None:
        self.assert_rejected(sarif(("t", ["oops"])))


class TestDeduplicate(unittest.TestCase):
    def test_merges_same_finding_across_tools(self) -> None:
        findings = parse_sarif(
            sarif(
                ("semgrep", [result(level="warning", line=7)]),
                ("codeql", [result(level="error", line=3)]),
            )
        )
        (merged,) = deduplicate(findings)
        self.assertEqual(merged.tools, ("codeql", "semgrep"))
        self.assertEqual(merged.level, "error")
        self.assertEqual(merged.start_line, 3)

    def test_keeps_distinct_findings_sorted_by_severity(self) -> None:
        findings = parse_sarif(
            sarif(
                ("t", [result(rule="N", level="note"), result(rule="E", level="error")]),
                ("u", [result(rule="W", level="warning"), result(rule="E", level="error")]),
            )
        )
        merged = deduplicate(findings)
        self.assertEqual([item.rule_id for item in merged], ["E", "W", "N"])

    def test_is_deterministic(self) -> None:
        log = sarif(("b", [result(), result(rule="X")]), ("a", [result()]))
        reordered = copy.deepcopy(log)
        reordered["runs"].reverse()
        self.assertEqual(deduplicate(parse_sarif(log)), deduplicate(parse_sarif(reordered)))


class TestBaseline(unittest.TestCase):
    def test_parses_valid_baseline(self) -> None:
        fp = fingerprint("R1", "src/app.py", "bad thing")
        suppressions = parse_baseline(baseline((fp, "2026-12-31")))
        self.assertEqual(suppressions[fp].expires, date(2026, 12, 31))
        self.assertEqual(suppressions[fp].reason, "accepted risk")

    def test_rejects_malformed_baselines(self) -> None:
        fp = "a" * 64
        cases = [
            [],
            {"version": 2, "suppressions": []},
            {"version": 1},
            baseline(("not-a-fingerprint", "2026-12-31")),
            baseline((fp, "2026-02-30")),
            baseline((fp, "31/12/2026")),
            baseline((fp, None)),
            baseline((fp, "2026-12-31"), (fp, "2027-01-01")),
            {"version": 1, "suppressions": [{"fingerprint": fp, "expires": "2026-12-31"}]},
        ]
        for case in cases:
            with self.subTest(case=case), self.assertRaises(BaselineError):
                parse_baseline(case)


class TestEvaluateGate(unittest.TestCase):
    def setUp(self) -> None:
        self.findings = parse_sarif(
            sarif(("t", [result(rule="E", level="error"), result(rule="W", level="warning")]))
        )
        self.error_fp = fingerprint("E", "src/app.py", "bad thing")

    def test_fails_on_error_with_default_thresholds(self) -> None:
        outcome = evaluate_gate(self.findings, None, GateThresholds(), TODAY)
        self.assertFalse(outcome.passed)
        self.assertEqual(outcome.counts["error"], 1)
        self.assertEqual(outcome.violations, ("1 active error finding(s) exceed the cap of 0",))

    def test_active_suppression_hides_finding(self) -> None:
        outcome = evaluate_gate(
            self.findings, baseline((self.error_fp, "2026-06-15")), GateThresholds(), TODAY
        )
        self.assertTrue(outcome.passed)
        self.assertEqual([item.rule_id for item in outcome.suppressed], ["E"])
        self.assertEqual(outcome.expired, ())
        self.assertEqual(outcome.counts["error"], 0)

    def test_expired_suppression_fails_gate_as_active(self) -> None:
        outcome = evaluate_gate(
            self.findings, baseline((self.error_fp, "2026-06-14")), GateThresholds(), TODAY
        )
        self.assertFalse(outcome.passed)
        self.assertEqual(outcome.suppressed, ())
        self.assertEqual([item.rule_id for item in outcome.expired], ["E"])
        self.assertIn("E", [item.rule_id for item in outcome.active])
        self.assertEqual(outcome.counts["error"], 1)

    def test_unmatched_suppression_is_ignored(self) -> None:
        outcome = evaluate_gate(
            self.findings, baseline(("b" * 64, "2027-01-01")), GateThresholds(), TODAY
        )
        self.assertEqual(len(outcome.active), 2)

    def test_threshold_boundaries(self) -> None:
        findings = parse_sarif(
            sarif(("t", [result(rule=f"W{i}", level="warning") for i in range(3)]))
        )
        at_cap = evaluate_gate(findings, None, GateThresholds(max_warning=3), TODAY)
        over_cap = evaluate_gate(findings, None, GateThresholds(max_warning=2), TODAY)
        unlimited = evaluate_gate(findings, None, GateThresholds(), TODAY)
        self.assertTrue(at_cap.passed)
        self.assertFalse(over_cap.passed)
        self.assertTrue(unlimited.passed)

    def test_note_cap_and_none_level_not_gated(self) -> None:
        findings = parse_sarif(
            sarif(("t", [result(rule="N", level="note"), result(rule="X", level="none")]))
        )
        self.assertFalse(evaluate_gate(findings, None, GateThresholds(max_note=0), TODAY).passed)
        self.assertTrue(evaluate_gate(findings, None, GateThresholds(max_note=1), TODAY).passed)

    def test_rejects_invalid_thresholds(self) -> None:
        for kwargs in ({"max_error": -1}, {"max_warning": 1.5}, {"max_note": True}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                GateThresholds(**kwargs)

    def test_malformed_baseline_fails_closed(self) -> None:
        with self.assertRaises(BaselineError):
            evaluate_gate(self.findings, {"version": 1}, GateThresholds(), TODAY)


class TestRenderMarkdown(unittest.TestCase):
    def test_renders_failed_summary(self) -> None:
        findings = parse_sarif(
            sarif(
                ("semgrep", [result(rule="E", level="error"), result(rule="W", level="warning")]),
                ("codeql", [result(rule="E", level="error")]),
            )
        )
        expired_fp = fingerprint("E", "src/app.py", "bad thing")
        outcome = evaluate_gate(
            findings,
            baseline((expired_fp, "2026-01-01")),
            GateThresholds(max_error=0, max_warning=5),
            TODAY,
        )
        self.assertEqual(
            render_markdown(outcome),
            "# SARIF gate: FAILED\n"
            "\n"
            "| Level | Active | Cap |\n"
            "| --- | --- | --- |\n"
            "| error | 1 | 0 |\n"
            "| warning | 1 | 5 |\n"
            "| note | 0 | unlimited |\n"
            "\n"
            "Suppressed: 0. Expired suppressions: 1.\n"
            "\n"
            "## Violations\n"
            "\n"
            "- 1 active error finding(s) exceed the cap of 0\n"
            "\n"
            "## Active findings\n"
            "\n"
            "- **error** `E` src/app.py:3 - bad thing [codeql, semgrep] (suppression expired)\n"
            "- **warning** `W` src/app.py:3 - bad thing [semgrep]\n",
        )

    def test_renders_passing_summary_deterministically(self) -> None:
        outcome = evaluate_gate([], None, GateThresholds(), TODAY)
        text = render_markdown(outcome)
        self.assertTrue(text.startswith("# SARIF gate: PASSED\n"))
        self.assertNotIn("## Violations", text)
        self.assertEqual(text, render_markdown(evaluate_gate([], None, GateThresholds(), TODAY)))


if __name__ == "__main__":
    unittest.main()
