import json
import unittest
from datetime import date

from repo_ready.sarif_gate_l23_a07 import (
    GateConfig,
    GateError,
    Suppression,
    evaluate_gate,
    merge_findings,
    parse_baseline,
    render_markdown,
)
from repo_ready.sarif_normalizer_l23_a07 import (
    SarifError,
    fingerprint,
    normalize_sarif,
    parse_sarif,
)

TODAY = date(2026, 12, 24)


def result(rule_id, message, uri="src/app.py", line=10, level=None):
    item = {
        "ruleId": rule_id,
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
        item["level"] = level
    return item


def sarif(*runs):
    return {"version": "2.1.0", "runs": list(runs)}


def run(tool, results, rules=None):
    driver = {"name": tool}
    if rules is not None:
        driver["rules"] = rules
    return {"tool": {"driver": driver}, "results": list(results)}


class TestNormalize(unittest.TestCase):
    def test_parses_json_text_and_normalizes_fields(self) -> None:
        text = json.dumps(sarif(run("bandit", [result("B101", "assert  used\n", uri="./src\\app.py", level="note")])))
        [finding] = normalize_sarif(text)
        self.assertEqual(finding.rule_id, "B101")
        self.assertEqual(finding.level, "note")
        self.assertEqual(finding.message, "assert used")
        self.assertEqual(finding.uri, "src/app.py")
        self.assertEqual(finding.start_line, 10)
        self.assertEqual(finding.tools, ("bandit",))

    def test_level_defaults_to_rule_configuration_then_warning(self) -> None:
        rules = [{"id": "R1", "defaultConfiguration": {"level": "error"}}]
        findings = normalize_sarif(sarif(run("t", [result("R1", "a"), result("R2", "b")], rules=rules)))
        levels = {item.rule_id: item.level for item in findings}
        self.assertEqual(levels, {"R1": "error", "R2": "warning"})

    def test_fingerprint_is_stable_and_content_based(self) -> None:
        one = normalize_sarif(sarif(run("a", [result("R1", "msg  here", uri="./x.py")])))[0]
        two = normalize_sarif(sarif(run("b", [result("R1", "msg here", uri="x.py", level="error")])))[0]
        self.assertEqual(one.fingerprint, two.fingerprint)
        self.assertEqual(one.fingerprint, fingerprint("R1", "x.py", 10, "msg here"))
        self.assertRegex(one.fingerprint, r"^[0-9a-f]{64}$")
        self.assertNotEqual(one.fingerprint, fingerprint("R1", "x.py", 11, "msg here"))
        self.assertNotEqual(one.fingerprint, fingerprint("R2", "x.py", 10, "msg here"))

    def test_result_without_location_is_accepted(self) -> None:
        doc = sarif(run("t", [{"ruleId": "R1", "message": {"text": "global"}}]))
        [finding] = normalize_sarif(doc)
        self.assertEqual((finding.uri, finding.start_line), ("", None))

    def test_findings_are_sorted_deterministically(self) -> None:
        results = [result("R2", "b", level="note"), result("R1", "a", level="error"), result("R3", "c", uri="a.py")]
        findings = normalize_sarif(sarif(run("t", results)))
        self.assertEqual([item.rule_id for item in findings], ["R1", "R3", "R2"])
        self.assertEqual(findings, normalize_sarif(sarif(run("t", list(reversed(results))))))


class TestMalformedSarif(unittest.TestCase):
    def assert_rejected(self, source) -> None:
        with self.assertRaises(SarifError):
            normalize_sarif(source)

    def test_invalid_json(self) -> None:
        self.assert_rejected("{not json")

    def test_top_level_structure(self) -> None:
        self.assert_rejected("[]")
        self.assert_rejected({"runs": []})
        self.assert_rejected({"version": "2.0.0", "runs": []})
        self.assert_rejected({"version": "2.1.0"})
        self.assert_rejected({"version": "2.1.0", "runs": {}})

    def test_missing_run_fields(self) -> None:
        self.assert_rejected(sarif("run"))
        self.assert_rejected(sarif({"results": []}))
        self.assert_rejected(sarif({"tool": {"driver": {}}, "results": []}))
        self.assert_rejected(sarif({"tool": {"driver": {"name": "t"}}}))
        self.assert_rejected(sarif({"tool": {"driver": {"name": "t"}}, "results": None}))

    def test_missing_result_fields(self) -> None:
        self.assert_rejected(sarif(run("t", ["oops"])))
        self.assert_rejected(sarif(run("t", [{"message": {"text": "m"}}])))
        self.assert_rejected(sarif(run("t", [{"ruleId": "R1"}])))
        self.assert_rejected(sarif(run("t", [{"ruleId": "R1", "message": {"text": " "}}])))
        self.assert_rejected(sarif(run("t", [{"ruleId": "", "message": {"text": "m"}}])))

    def test_invalid_result_values(self) -> None:
        self.assert_rejected(sarif(run("t", [result("R1", "m", level="critical")])))
        self.assert_rejected(sarif(run("t", [result("R1", "m", line=0)])))
        self.assert_rejected(sarif(run("t", [result("R1", "m", line="7")])))
        bad_location = {"ruleId": "R1", "message": {"text": "m"}, "locations": [{"physicalLocation": {}}]}
        self.assert_rejected(sarif(run("t", [bad_location])))

    def test_invalid_rules(self) -> None:
        self.assert_rejected(sarif(run("t", [], rules={})))
        self.assert_rejected(sarif(run("t", [], rules=[{"defaultConfiguration": {}}])))
        self.assert_rejected(sarif(run("t", [], rules=[{"id": "R1", "defaultConfiguration": {"level": "x"}}])))

    def test_parse_sarif_returns_document(self) -> None:
        doc = sarif()
        self.assertEqual(parse_sarif(json.dumps(doc)), doc)


class TestDeduplication(unittest.TestCase):
    def test_merges_across_tools_keeping_most_severe_level(self) -> None:
        semgrep = normalize_sarif(sarif(run("semgrep", [result("R1", "m", level="note")])))
        codeql = normalize_sarif(sarif(run("codeql", [result("R1", "m", level="error")])))
        [merged] = merge_findings(semgrep, codeql)
        self.assertEqual(merged.level, "error")
        self.assertEqual(merged.tools, ("codeql", "semgrep"))

    def test_duplicates_within_one_log_collapse(self) -> None:
        doc = sarif(run("a", [result("R1", "m")]), run("a", [result("R1", "m")]))
        [merged] = merge_findings(normalize_sarif(doc))
        self.assertEqual(merged.tools, ("a",))

    def test_distinct_findings_are_kept(self) -> None:
        findings = normalize_sarif(sarif(run("a", [result("R1", "m"), result("R1", "m", line=11)])))
        self.assertEqual(len(merge_findings(findings)), 2)

    def test_gate_counts_deduplicated_findings(self) -> None:
        findings = normalize_sarif(
            sarif(run("a", [result("R1", "m", level="error")]), run("b", [result("R1", "m", level="error")]))
        )
        gate = evaluate_gate(findings, [], GateConfig(max_error=1), TODAY)
        self.assertTrue(gate.passed)
        self.assertEqual(gate.counts["error"], 1)


class TestBaseline(unittest.TestCase):
    def test_parses_valid_baseline(self) -> None:
        fp = "a" * 64
        [entry] = parse_baseline({"suppressions": [{"fingerprint": fp, "reason": " legacy ", "expires": "2027-01-31"}]})
        self.assertEqual(entry, Suppression(fp, "legacy", date(2027, 1, 31)))

    def test_rejects_malformed_baselines(self) -> None:
        good = {"fingerprint": "a" * 64, "reason": "r", "expires": "2027-01-31"}
        bad_docs = [
            [],
            {},
            {"suppressions": ["x"]},
            {"suppressions": [dict(good, fingerprint="ABC")]},
            {"suppressions": [dict(good, reason="")]},
            {"suppressions": [{"fingerprint": "a" * 64, "reason": "r"}]},
            {"suppressions": [dict(good, expires="next week")]},
            {"suppressions": [dict(good, expires=20270131)]},
            {"suppressions": [good, good]},
        ]
        for doc in bad_docs:
            with self.subTest(doc=doc), self.assertRaises(GateError):
                parse_baseline(doc)


class TestSuppressionAndGate(unittest.TestCase):
    def setUp(self) -> None:
        self.findings = normalize_sarif(
            sarif(
                run(
                    "scanner",
                    [
                        result("E1", "sql injection", level="error"),
                        result("W1", "weak hash", level="warning"),
                        result("N1", "style", level="note"),
                    ],
                )
            )
        )
        self.error = self.findings[0]

    def suppress(self, expires):
        return [Suppression(self.error.fingerprint, "accepted risk", expires)]

    def test_active_suppression_hides_finding(self) -> None:
        gate = evaluate_gate(self.findings, self.suppress(date(2027, 1, 1)), GateConfig(), TODAY)
        self.assertTrue(gate.passed)
        self.assertEqual(gate.suppressed, (self.error,))
        self.assertEqual(gate.expired, ())
        self.assertEqual(gate.counts, {"error": 0, "warning": 1, "note": 1})

    def test_suppression_is_active_on_expiry_date(self) -> None:
        gate = evaluate_gate(self.findings, self.suppress(TODAY), GateConfig(), TODAY)
        self.assertTrue(gate.passed)

    def test_expired_suppression_fails_gate_as_active_finding(self) -> None:
        gate = evaluate_gate(self.findings, self.suppress(date(2026, 12, 23)), GateConfig(), TODAY)
        self.assertFalse(gate.passed)
        self.assertEqual(gate.expired, (self.error,))
        self.assertIn(self.error, gate.active)
        self.assertEqual(gate.suppressed, ())
        self.assertEqual(gate.counts["error"], 1)

    def test_unmatched_suppression_is_ignored(self) -> None:
        gate = evaluate_gate(self.findings, [Suppression("b" * 64, "r", TODAY)], GateConfig(), TODAY)
        self.assertEqual(len(gate.active), 3)

    def test_default_config_fails_on_any_error(self) -> None:
        gate = evaluate_gate(self.findings, [], GateConfig(), TODAY)
        self.assertFalse(gate.passed)
        self.assertEqual(gate.violations, ("1 active error finding(s) exceed the cap of 0",))

    def test_thresholds_at_cap_pass_and_above_cap_fail(self) -> None:
        at_cap = GateConfig(max_error=1, max_warning=1, max_note=1)
        self.assertTrue(evaluate_gate(self.findings, [], at_cap, TODAY).passed)
        for config in (
            GateConfig(max_error=1, max_warning=0),
            GateConfig(max_error=1, max_note=0),
            GateConfig(max_error=0, max_warning=5, max_note=5),
        ):
            with self.subTest(config=config):
                self.assertFalse(evaluate_gate(self.findings, [], config, TODAY).passed)

    def test_unlimited_caps(self) -> None:
        config = GateConfig(max_error=None, max_warning=None, max_note=None)
        self.assertTrue(evaluate_gate(self.findings, [], config, TODAY).passed)

    def test_level_none_is_never_gated(self) -> None:
        findings = normalize_sarif(sarif(run("t", [result("I1", "info", level="none")])))
        gate = evaluate_gate(findings, [], GateConfig(max_error=0, max_warning=0, max_note=0), TODAY)
        self.assertTrue(gate.passed)

    def test_invalid_config_is_rejected(self) -> None:
        for kwargs in ({"max_error": -1}, {"max_warning": 1.5}, {"max_note": True}, {"max_error": "0"}):
            with self.subTest(kwargs=kwargs), self.assertRaises(GateError):
                GateConfig(**kwargs)


class TestMarkdown(unittest.TestCase):
    def test_renders_deterministic_summary(self) -> None:
        findings = normalize_sarif(
            sarif(
                run("b", [result("E1", "bad | pipe", level="error"), {"ruleId": "W1", "level": "warning", "message": {"text": "warn"}}]),
                run("a", [result("E1", "bad | pipe", level="error")]),
            )
        )
        error = findings[0]
        suppressions = [Suppression(error.fingerprint, "old", date(2026, 1, 1))]
        gate = evaluate_gate(findings, suppressions, GateConfig(max_error=0, max_warning=2), TODAY)
        expected = "\n".join(
            [
                "## SARIF gate: FAILED",
                "",
                "Evaluated on 2026-12-24.",
                "",
                "| Level | Active | Cap |",
                "| --- | ---: | ---: |",
                "| error | 1 | 0 |",
                "| warning | 1 | 2 |",
                "| note | 0 | unlimited |",
                "",
                "Suppressed: 0; expired suppressions: 1.",
                "",
                "### Violations",
                "",
                "- 1 active error finding(s) exceed the cap of 0",
                "",
                "### Active findings",
                "",
                "| Level | Rule | Location | Tools | Message |",
                "| --- | --- | --- | --- | --- |",
                "| error | E1 | src/app.py:10 | a, b | bad \\| pipe (suppression expired) |",
                "| warning | W1 | - | b | warn |",
                "",
            ]
        )
        self.assertEqual(render_markdown(gate), expected)
        reordered = evaluate_gate(list(reversed(findings)), suppressions, GateConfig(max_error=0, max_warning=2), TODAY)
        self.assertEqual(render_markdown(reordered), expected)

    def test_passing_summary_has_no_violation_section(self) -> None:
        gate = evaluate_gate([], [], GateConfig(), TODAY)
        text = render_markdown(gate)
        self.assertTrue(text.startswith("## SARIF gate: PASSED\n"))
        self.assertNotIn("### Violations", text)
        self.assertNotIn("### Active findings", text)


if __name__ == "__main__":
    unittest.main()
