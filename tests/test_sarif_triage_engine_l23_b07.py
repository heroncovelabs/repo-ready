import datetime as dt
import json
import unittest

from repo_ready.sarif_gate_l23_b07 import (
    GateConfig,
    apply_baseline,
    deduplicate,
    evaluate_gate,
    load_baseline,
    render_markdown,
)
from repo_ready.sarif_normalizer_l23_b07 import SarifError, fingerprint, parse_sarif

TODAY = dt.date(2026, 6, 15)


def result(rule_id="R1", text="bad thing", uri="src/a.py", line=3, level=None):
    item = {
        "ruleId": rule_id,
        "message": {"text": text},
        "locations": [
            {"physicalLocation": {"artifactLocation": {"uri": uri}, "region": {"startLine": line}}}
        ],
    }
    if level is not None:
        item["level"] = level
    return item


def log(tool, *results, rules=None):
    driver = {"name": tool}
    if rules is not None:
        driver["rules"] = rules
    return {"version": "2.1.0", "runs": [{"tool": {"driver": driver}, "results": list(results)}]}


class ParseSarifTests(unittest.TestCase):
    def test_normalizes_result_fields(self) -> None:
        (finding,) = parse_sarif(json.dumps(log("lint", result(uri=".\\src\\a.py", text="  bad\n thing "))))
        self.assertEqual(finding.rule_id, "R1")
        self.assertEqual(finding.uri, "src/a.py")
        self.assertEqual(finding.start_line, 3)
        self.assertEqual(finding.message, "bad thing")
        self.assertEqual(finding.level, "warning")
        self.assertEqual(finding.tools, ("lint",))

    def test_fingerprint_is_stable_and_content_based(self) -> None:
        a = parse_sarif(log("lint", result()))[0]
        b = parse_sarif(log("other", result(uri="./src/a.py", text="bad   thing")))[0]
        self.assertEqual(a.fingerprint, b.fingerprint)
        self.assertEqual(a.fingerprint, fingerprint("R1", "src/a.py", 3, "bad thing"))
        self.assertEqual(len(a.fingerprint), 64)
        self.assertNotEqual(a.fingerprint, fingerprint("R1", "src/a.py", 4, "bad thing"))
        self.assertNotEqual(a.fingerprint, fingerprint("R2", "src/a.py", 3, "bad thing"))

    def test_level_falls_back_to_rule_default_configuration(self) -> None:
        rules = [{"id": "R1", "defaultConfiguration": {"level": "error"}}]
        findings = parse_sarif(log("lint", result(), result(rule_id="R1", line=9, level="note"), rules=rules))
        self.assertEqual([f.level for f in findings], ["error", "note"])

    def test_result_without_location_and_rule_object_id(self) -> None:
        item = {"rule": {"id": "R9"}, "message": {"text": "global"}}
        (finding,) = parse_sarif(log("lint", item))
        self.assertEqual((finding.rule_id, finding.uri, finding.start_line), ("R9", "", 0))

    def test_findings_sorted_deterministically(self) -> None:
        sarif = log("lint", result(uri="b.py"), result(uri="a.py", line=9), result(uri="a.py", line=2))
        self.assertEqual(
            [(f.uri, f.start_line) for f in parse_sarif(sarif)], [("a.py", 2), ("a.py", 9), ("b.py", 3)]
        )

    def test_empty_results_is_valid(self) -> None:
        self.assertEqual(parse_sarif(log("lint")), ())


class MalformedSarifTests(unittest.TestCase):
    def assert_rejected(self, source) -> None:
        with self.assertRaises(SarifError):
            parse_sarif(source)

    def test_invalid_json(self) -> None:
        self.assert_rejected("{not json")

    def test_non_object_document(self) -> None:
        self.assert_rejected("[]")

    def test_wrong_or_missing_version(self) -> None:
        sarif = log("lint", result())
        sarif["version"] = "2.0.0"
        self.assert_rejected(sarif)
        del sarif["version"]
        self.assert_rejected(sarif)

    def test_missing_or_empty_runs(self) -> None:
        self.assert_rejected({"version": "2.1.0"})
        self.assert_rejected({"version": "2.1.0", "runs": []})
        self.assert_rejected({"version": "2.1.0", "runs": ["x"]})

    def test_missing_tool_driver_name(self) -> None:
        self.assert_rejected({"version": "2.1.0", "runs": [{"results": []}]})
        self.assert_rejected({"version": "2.1.0", "runs": [{"tool": {"driver": {}}, "results": []}]})

    def test_missing_results(self) -> None:
        self.assert_rejected({"version": "2.1.0", "runs": [{"tool": {"driver": {"name": "lint"}}}]})

    def test_missing_result_fields(self) -> None:
        no_rule = result()
        del no_rule["ruleId"]
        no_message = result()
        del no_message["message"]
        empty_text = result(text="   ")
        for bad in (no_rule, no_message, empty_text, "not-a-result"):
            with self.subTest(bad=bad):
                self.assert_rejected(log("lint", bad))

    def test_invalid_level_and_location(self) -> None:
        self.assert_rejected(log("lint", result(level="critical")))
        self.assert_rejected(log("lint", result(line=-1)))
        self.assert_rejected(log("lint", result(line="3")))
        missing_uri = result()
        missing_uri["locations"][0]["physicalLocation"]["artifactLocation"] = {}
        self.assert_rejected(log("lint", missing_uri))

    def test_gate_fails_closed_on_malformed_log(self) -> None:
        with self.assertRaises(SarifError):
            evaluate_gate([log("lint", result()), {"version": "2.1.0"}], today=TODAY)


class DeduplicationTests(unittest.TestCase):
    def test_merges_same_finding_across_tools(self) -> None:
        findings = parse_sarif(log("zeta", result(level="note"))) + parse_sarif(log("alpha", result(level="error")))
        (merged,) = deduplicate(findings)
        self.assertEqual(merged.tools, ("alpha", "zeta"))
        self.assertEqual(merged.level, "error")

    def test_keeps_distinct_findings(self) -> None:
        findings = parse_sarif(log("lint", result(), result(line=4), result(rule_id="R2")))
        self.assertEqual(len(deduplicate(findings)), 3)

    def test_gate_counts_duplicates_once(self) -> None:
        gate = evaluate_gate([log("a", result(level="error")), log("b", result(level="error"))], today=TODAY)
        self.assertEqual(gate.counts["error"], 1)
        self.assertEqual(gate.active[0].tools, ("a", "b"))


class BaselineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.finding = parse_sarif(log("lint", result(level="error")))[0]

    def baseline(self, expires):
        return {"suppressions": [{"fingerprint": self.finding.fingerprint, "reason": "tracked", "expires": expires}]}

    def test_active_suppression_hides_finding(self) -> None:
        gate = evaluate_gate([log("lint", result(level="error"))], today=TODAY, baseline=self.baseline("2026-06-15"))
        self.assertTrue(gate.passed)
        self.assertEqual(gate.active, ())
        self.assertEqual(gate.suppressed, (self.finding,))
        self.assertEqual(gate.counts["error"], 0)

    def test_expired_suppression_fails_gate_as_active_finding(self) -> None:
        gate = evaluate_gate([log("lint", result(level="error"))], today=TODAY, baseline=self.baseline("2026-06-14"))
        self.assertFalse(gate.passed)
        self.assertEqual(gate.active, (self.finding,))
        self.assertEqual(gate.suppressed, ())
        self.assertEqual(gate.counts["error"], 1)
        self.assertEqual(len(gate.expired), 1)
        self.assertIn("expired on 2026-06-14", " ".join(gate.violations))

    def test_expired_suppression_fails_even_when_level_is_uncapped(self) -> None:
        note = parse_sarif(log("lint", result(level="note")))[0]
        baseline = {"suppressions": [{"fingerprint": note.fingerprint, "reason": "x", "expires": "2020-01-01"}]}
        gate = evaluate_gate([log("lint", result(level="note"))], today=TODAY, baseline=baseline)
        self.assertFalse(gate.passed)

    def test_apply_baseline_ignores_unmatched_suppressions(self) -> None:
        suppressions = load_baseline({"suppressions": [{"fingerprint": "f" * 64, "reason": "x", "expires": "2020-01-01"}]})
        active, suppressed, expired = apply_baseline([self.finding], suppressions, TODAY)
        self.assertEqual((active, suppressed, expired), ((self.finding,), (), ()))

    def test_malformed_baselines_rejected(self) -> None:
        entry = {"fingerprint": "abc", "reason": "x", "expires": "2027-01-01"}
        bad_baselines = [
            [],
            {},
            {"suppressions": {}},
            {"suppressions": ["abc"]},
            {"suppressions": [dict(entry, expires="next week")]},
            {"suppressions": [dict(entry, reason="")]},
            {"suppressions": [{"reason": "x", "expires": "2027-01-01"}]},
            {"suppressions": [entry, entry]},
        ]
        for bad in bad_baselines:
            with self.subTest(bad=bad), self.assertRaises(SarifError):
                load_baseline(bad)


class GateThresholdTests(unittest.TestCase):
    def setUp(self) -> None:
        self.logs = [
            log(
                "lint",
                result(rule_id="E", level="error"),
                result(rule_id="W1", level="warning"),
                result(rule_id="W2", level="warning"),
                result(rule_id="N", level="note"),
                result(rule_id="X", level="none"),
            )
        ]

    def test_default_config_fails_on_any_error(self) -> None:
        gate = evaluate_gate(self.logs, today=TODAY)
        self.assertFalse(gate.passed)
        self.assertEqual(gate.counts, {"error": 1, "warning": 2, "note": 1})
        self.assertEqual(gate.violations, ("1 active error finding(s) exceed cap of 0",))

    def test_passes_when_within_caps(self) -> None:
        gate = evaluate_gate(self.logs, today=TODAY, config=GateConfig(max_errors=1, max_warnings=2, max_notes=1))
        self.assertTrue(gate.passed)
        self.assertEqual(gate.violations, ())

    def test_fails_when_each_cap_exceeded(self) -> None:
        cases = {
            "warning": GateConfig(max_errors=None, max_warnings=1),
            "note": GateConfig(max_errors=None, max_notes=0),
            "error": GateConfig(max_errors=0, max_warnings=None),
        }
        for level, config in cases.items():
            with self.subTest(level=level):
                gate = evaluate_gate(self.logs, today=TODAY, config=config)
                self.assertFalse(gate.passed)
                self.assertEqual(len(gate.violations), 1)
                self.assertIn(f"active {level} finding", gate.violations[0])

    def test_unlimited_caps_pass(self) -> None:
        gate = evaluate_gate(self.logs, today=TODAY, config=GateConfig(max_errors=None))
        self.assertTrue(gate.passed)

    def test_invalid_caps_rejected(self) -> None:
        for bad in (-1, True, 1.5, "2"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                GateConfig(max_warnings=bad)


class MarkdownTests(unittest.TestCase):
    def test_render_is_deterministic(self) -> None:
        logs = [log("b", result(text="a | b", level="error")), log("a", result(text="a | b", level="warning"))]
        first = render_markdown(evaluate_gate(logs, today=TODAY))
        second = render_markdown(evaluate_gate(list(reversed(logs)), today=TODAY))
        self.assertEqual(first, second)
        self.assertEqual(
            first,
            "# SARIF gate: FAIL\n"
            "\n"
            "| Level | Active |\n"
            "| --- | --- |\n"
            "| error | 1 |\n"
            "| warning | 0 |\n"
            "| note | 0 |\n"
            "\n"
            "Suppressed: 0\n"
            "Expired suppressions: 0\n"
            "\n"
            "## Violations\n"
            "\n"
            "- 1 active error finding(s) exceed cap of 0\n"
            "\n"
            "## Active findings\n"
            "\n"
            "| Level | Rule | Location | Tools | Message |\n"
            "| --- | --- | --- | --- | --- |\n"
            "| error | R1 | src/a.py:3 | a, b | a \\| b |\n",
        )

    def test_render_pass_without_findings(self) -> None:
        text = render_markdown(evaluate_gate([log("lint")], today=TODAY))
        self.assertTrue(text.startswith("# SARIF gate: PASS\n"))
        self.assertNotIn("## Active findings", text)


if __name__ == "__main__":
    unittest.main()
