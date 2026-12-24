import json
import unittest
from datetime import date

from repo_ready.sarif_gate_l23_b07 import (
    GatePolicy,
    Suppression,
    deduplicate,
    evaluate_gate,
    parse_baseline,
    render_markdown,
)
from repo_ready.sarif_normalizer_l23_b07 import SarifError, fingerprint, parse_sarif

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


def sarif(*runs):
    return {
        "version": "2.1.0",
        "runs": [{"tool": {"driver": {"name": name}}, "results": list(results)} for name, results in runs],
    }


def suppression(finding, expires=date(2026, 12, 31)):
    return Suppression(finding.fingerprint, "accepted risk", expires)


class TestParseSarif(unittest.TestCase):
    def test_normalizes_result_fields(self) -> None:
        (finding,) = parse_sarif(sarif(("lint", [result(uri="./src\\app.py", message=" Bad   thing ")])))
        self.assertEqual(finding.rule_id, "R1")
        self.assertEqual(finding.level, "error")
        self.assertEqual(finding.message, "Bad thing")
        self.assertEqual(finding.path, "src/app.py")
        self.assertEqual(finding.start_line, 10)
        self.assertEqual(finding.tools, ("lint",))
        self.assertRegex(finding.fingerprint, r"^[0-9a-f]{64}$")

    def test_accepts_json_text_and_bytes(self) -> None:
        log = sarif(("lint", [result()]))
        self.assertEqual(parse_sarif(json.dumps(log)), parse_sarif(log))
        self.assertEqual(parse_sarif(json.dumps(log).encode()), parse_sarif(log))

    def test_level_defaults_to_rule_configuration_then_warning(self) -> None:
        log = sarif(("lint", [result(rule="R1", level=None), result(rule="R2", level=None)]))
        log["runs"][0]["tool"]["driver"]["rules"] = [
            {"id": "R1", "defaultConfiguration": {"level": "note"}}
        ]
        levels = {item.rule_id: item.level for item in parse_sarif(log)}
        self.assertEqual(levels, {"R1": "note", "R2": "warning"})

    def test_result_without_location_is_allowed(self) -> None:
        entry = {"ruleId": "R1", "message": {"text": "global"}}
        (finding,) = parse_sarif(sarif(("lint", [entry])))
        self.assertEqual((finding.path, finding.start_line), ("", None))

    def test_output_is_sorted_deterministically(self) -> None:
        log = sarif(("lint", [result(uri="b.py"), result(uri="a.py", line=5), result(uri="a.py", line=2)]))
        order = [(item.path, item.start_line) for item in parse_sarif(log)]
        self.assertEqual(order, [("a.py", 2), ("a.py", 5), ("b.py", 10)])


class TestFingerprint(unittest.TestCase):
    def test_stable_across_tool_line_and_level(self) -> None:
        log = sarif(("a", [result(line=1, level="note")]), ("b", [result(line=99, level="error")]))
        first, second = parse_sarif(log)
        self.assertEqual(first.fingerprint, second.fingerprint)
        self.assertEqual(first.fingerprint, fingerprint("R1", "src/app.py", "Bad   thing"))

    def test_distinguishes_rule_path_and_message(self) -> None:
        base = fingerprint("R1", "a.py", "msg")
        self.assertNotEqual(base, fingerprint("R2", "a.py", "msg"))
        self.assertNotEqual(base, fingerprint("R1", "b.py", "msg"))
        self.assertNotEqual(base, fingerprint("R1", "a.py", "other"))


class TestMalformedSarif(unittest.TestCase):
    def assert_rejected(self, log) -> None:
        with self.assertRaises(SarifError):
            parse_sarif(log)

    def test_invalid_json(self) -> None:
        self.assert_rejected("{not json")

    def test_non_object_root(self) -> None:
        self.assert_rejected("[]")

    def test_wrong_version(self) -> None:
        log = sarif(("lint", []))
        log["version"] = "2.0.0"
        self.assert_rejected(log)

    def test_missing_runs(self) -> None:
        self.assert_rejected({"version": "2.1.0"})

    def test_run_not_object(self) -> None:
        self.assert_rejected({"version": "2.1.0", "runs": ["x"]})

    def test_missing_tool_driver_name(self) -> None:
        self.assert_rejected({"version": "2.1.0", "runs": [{"tool": {"driver": {}}, "results": []}]})
        self.assert_rejected({"version": "2.1.0", "runs": [{"results": []}]})

    def test_missing_results(self) -> None:
        self.assert_rejected({"version": "2.1.0", "runs": [{"tool": {"driver": {"name": "x"}}}]})

    def test_result_missing_rule_id(self) -> None:
        entry = result()
        del entry["ruleId"]
        self.assert_rejected(sarif(("lint", [entry])))

    def test_result_missing_message_text(self) -> None:
        entry = result()
        entry["message"] = {"markdown": "only markdown"}
        self.assert_rejected(sarif(("lint", [entry])))

    def test_invalid_level(self) -> None:
        self.assert_rejected(sarif(("lint", [result(level="critical")])))

    def test_missing_artifact_uri(self) -> None:
        entry = result()
        entry["locations"][0]["physicalLocation"]["artifactLocation"] = {}
        self.assert_rejected(sarif(("lint", [entry])))

    def test_invalid_start_line(self) -> None:
        self.assert_rejected(sarif(("lint", [result(line=0)])))
        self.assert_rejected(sarif(("lint", [result(line="10")])))

    def test_invalid_rules(self) -> None:
        log = sarif(("lint", [result()]))
        log["runs"][0]["tool"]["driver"]["rules"] = [{"name": "no id"}]
        self.assert_rejected(log)


class TestDeduplicate(unittest.TestCase):
    def test_merges_tools_and_keeps_most_severe(self) -> None:
        findings = parse_sarif(
            sarif(("beta", [result(level="note", line=3)]), ("alpha", [result(level="error", line=7)]))
        )
        (merged,) = deduplicate(findings)
        self.assertEqual(merged.tools, ("alpha", "beta"))
        self.assertEqual(merged.level, "error")
        self.assertEqual(merged.start_line, 7)

    def test_independent_of_input_order(self) -> None:
        findings = parse_sarif(
            sarif(("a", [result(), result(rule="R2")]), ("b", [result(level="warning"), result(uri="x.py")]))
        )
        self.assertEqual(deduplicate(findings), deduplicate(reversed(findings)))
        self.assertEqual(len(deduplicate(findings)), 3)


class TestParseBaseline(unittest.TestCase):
    def test_parses_entries(self) -> None:
        digest = "a" * 64
        (entry,) = parse_baseline(
            {"suppressions": [{"fingerprint": digest, "reason": " legacy ", "expires": "2026-07-01"}]}
        )
        self.assertEqual(entry, Suppression(digest, "legacy", date(2026, 7, 1)))

    def test_rejects_invalid_entries(self) -> None:
        good = {"fingerprint": "a" * 64, "reason": "legacy", "expires": "2026-07-01"}
        bad_entries = [
            {**good, "fingerprint": "nothex"},
            {**good, "reason": ""},
            {**good, "expires": "next week"},
            {**good, "expires": None},
            "not an object",
        ]
        for entry in bad_entries:
            with self.subTest(entry=entry), self.assertRaises(SarifError):
                parse_baseline({"suppressions": [entry]})
        with self.assertRaises(SarifError):
            parse_baseline({"suppressions": [good, good]})
        with self.assertRaises(SarifError):
            parse_baseline({})


class TestEvaluateGate(unittest.TestCase):
    def setUp(self) -> None:
        self.findings = parse_sarif(
            sarif(
                ("lint", [result(rule="E1", level="error"), result(rule="W1", level="warning")]),
                ("scan", [result(rule="N1", level="note"), result(rule="E1", level="error")]),
            )
        )
        self.error = next(item for item in self.findings if item.rule_id == "E1")

    def test_default_policy_fails_on_any_error(self) -> None:
        outcome = evaluate_gate(self.findings, [], GatePolicy(), TODAY)
        self.assertFalse(outcome.passed)
        self.assertEqual(outcome.counts, {"error": 1, "warning": 1, "note": 1})
        self.assertEqual(outcome.violations, ("1 active error finding(s) exceed cap of 0",))

    def test_active_suppression_hides_finding(self) -> None:
        outcome = evaluate_gate(self.findings, [suppression(self.error)], GatePolicy(), TODAY)
        self.assertTrue(outcome.passed)
        self.assertEqual([item.rule_id for item in outcome.suppressed], ["E1"])
        self.assertEqual(outcome.counts["error"], 0)

    def test_suppression_valid_through_expiry_day(self) -> None:
        outcome = evaluate_gate(self.findings, [suppression(self.error, TODAY)], GatePolicy(), TODAY)
        self.assertTrue(outcome.passed)
        self.assertEqual(outcome.expired, ())

    def test_expired_suppression_fails_gate_as_active(self) -> None:
        stale = suppression(self.error, date(2026, 5, 31))
        outcome = evaluate_gate(self.findings, [stale], GatePolicy(), TODAY)
        self.assertFalse(outcome.passed)
        self.assertEqual(outcome.suppressed, ())
        self.assertEqual(outcome.counts["error"], 1)
        self.assertEqual([(item.rule_id, entry) for item, entry in outcome.expired], [("E1", stale)])

    def test_caps_at_threshold_pass_and_above_fail(self) -> None:
        at_cap = GatePolicy(max_error=1, max_warning=1, max_note=1)
        self.assertTrue(evaluate_gate(self.findings, [], at_cap, TODAY).passed)
        for policy, level in [
            (GatePolicy(max_error=1, max_warning=0), "warning"),
            (GatePolicy(max_error=1, max_note=0), "note"),
        ]:
            with self.subTest(level=level):
                outcome = evaluate_gate(self.findings, [], policy, TODAY)
                self.assertFalse(outcome.passed)
                self.assertEqual(outcome.violations, (f"1 active {level} finding(s) exceed cap of 0",))

    def test_unlimited_caps_always_pass(self) -> None:
        policy = GatePolicy(max_error=None, max_warning=None, max_note=None)
        self.assertTrue(evaluate_gate(self.findings, [], policy, TODAY).passed)

    def test_rejects_invalid_caps(self) -> None:
        for cap in (-1, True, 1.5):
            with self.subTest(cap=cap), self.assertRaises(ValueError):
                GatePolicy(max_warning=cap)


class TestRenderMarkdown(unittest.TestCase):
    def test_renders_deterministic_summary(self) -> None:
        findings = parse_sarif(
            sarif(
                ("lint", [result(rule="E1", message="a | b"), result(rule="W1", level="warning", line=12)]),
                ("scan", [result(rule="E1", message="a | b")]),
            )
        )
        error = next(item for item in findings if item.rule_id == "E1")
        stale = Suppression(error.fingerprint, "legacy", date(2026, 1, 1))
        outcome = evaluate_gate(findings, [stale], GatePolicy(max_warning=5), TODAY)
        expected = "\n".join(
            [
                "## SARIF gate: FAIL",
                "",
                "| Level | Active | Cap |",
                "| --- | ---: | ---: |",
                "| error | 1 | 0 |",
                "| warning | 1 | 5 |",
                "| note | 0 | unlimited |",
                "",
                "Suppressed: 0, Expired suppressions: 1",
                "",
                "### Violations",
                "",
                "- 1 active error finding(s) exceed cap of 0",
                "",
                "### Expired suppressions",
                "",
                "- `E1` `src/app.py:10` expired 2026-01-01 (legacy)",
                "",
                "### Active findings",
                "",
                "| Level | Rule | Location | Tools | Message |",
                "| --- | --- | --- | --- | --- |",
                "| error | `E1` | `src/app.py:10` | lint, scan | a \\| b |",
                "| warning | `W1` | `src/app.py:12` | lint | Bad thing |",
                "",
            ]
        )
        self.assertEqual(render_markdown(outcome), expected)
        again = evaluate_gate(list(reversed(findings)), [stale], GatePolicy(max_warning=5), TODAY)
        self.assertEqual(render_markdown(again), expected)

    def test_passing_summary_omits_empty_sections(self) -> None:
        outcome = evaluate_gate([], [], GatePolicy(), TODAY)
        text = render_markdown(outcome)
        self.assertTrue(text.startswith("## SARIF gate: PASS\n"))
        self.assertNotIn("###", text)


if __name__ == "__main__":
    unittest.main()
