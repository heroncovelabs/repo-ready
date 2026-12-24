import datetime as dt
import json
import unittest

from repo_ready.sarif_gate_l23_b07 import (
    GateConfig,
    evaluate_gate,
    merge_findings,
    merge_sarif,
    parse_baseline,
    render_markdown,
)
from repo_ready.sarif_normalizer_l23_b07 import (
    SarifError,
    content_fingerprint,
    parse_sarif,
)

TODAY = dt.date(2026, 6, 1)


def result(rule="R1", level="warning", text="Bad thing", uri="src/app.py", line=10):
    entry = {"ruleId": rule, "message": {"text": text}, "level": level}
    if uri is not None:
        entry["locations"] = [
            {
                "physicalLocation": {
                    "artifactLocation": {"uri": uri},
                    "region": {"startLine": line},
                }
            }
        ]
    return entry


def sarif(tool="toolA", results=()):
    return {
        "version": "2.1.0",
        "runs": [{"tool": {"driver": {"name": tool}}, "results": list(results)}],
    }


class TestParseSarif(unittest.TestCase):
    def test_parses_json_text_and_normalizes_fields(self) -> None:
        doc = sarif(results=[result(uri="./src\\app.py", text="Bad   thing\n")])
        (finding,) = parse_sarif(json.dumps(doc))
        self.assertEqual(finding.path, "src/app.py")
        self.assertEqual(finding.start_line, 10)
        self.assertEqual(finding.rule_id, "R1")
        self.assertEqual(finding.level, "warning")
        self.assertEqual(finding.tool, "toolA")
        self.assertEqual(finding.fingerprint, content_fingerprint("R1", "src/app.py", 10, "Bad thing"))

    def test_level_defaults_to_warning_and_location_is_optional(self) -> None:
        entry = result(uri=None)
        del entry["level"]
        (finding,) = parse_sarif(sarif(results=[entry]))
        self.assertEqual((finding.level, finding.path, finding.start_line), ("warning", "", 0))

    def test_rule_id_may_come_from_rule_reference(self) -> None:
        entry = result()
        del entry["ruleId"]
        entry["rule"] = {"id": "R9"}
        (finding,) = parse_sarif(sarif(results=[entry]))
        self.assertEqual(finding.rule_id, "R9")

    def test_fingerprint_is_stable_and_ignores_tool(self) -> None:
        first = parse_sarif(sarif("toolA", [result()]))[0]
        second = parse_sarif(sarif("toolB", [result()]))[0]
        self.assertEqual(first.fingerprint, second.fingerprint)
        self.assertRegex(first.fingerprint, r"^[0-9a-f]{64}$")
        other = parse_sarif(sarif("toolA", [result(line=11)]))[0]
        self.assertNotEqual(first.fingerprint, other.fingerprint)

    def test_findings_are_sorted_deterministically(self) -> None:
        doc = sarif(results=[result(uri="b.py"), result(uri="a.py", line=5), result(uri="a.py", line=2)])
        paths = [(f.path, f.start_line) for f in parse_sarif(doc)]
        self.assertEqual(paths, [("a.py", 2), ("a.py", 5), ("b.py", 10)])


class TestMalformedSarif(unittest.TestCase):
    def assert_rejected(self, document) -> None:
        with self.assertRaises(SarifError):
            parse_sarif(document)

    def test_invalid_json(self) -> None:
        self.assert_rejected("{not json")

    def test_top_level_not_object(self) -> None:
        self.assert_rejected("[]")

    def test_wrong_or_missing_version(self) -> None:
        doc = sarif()
        doc["version"] = "2.0.0"
        self.assert_rejected(doc)
        del doc["version"]
        self.assert_rejected(doc)

    def test_missing_runs(self) -> None:
        self.assert_rejected({"version": "2.1.0"})

    def test_run_missing_tool_driver_name(self) -> None:
        for run in ({"results": []}, {"tool": {}, "results": []}, {"tool": {"driver": {}}, "results": []}):
            self.assert_rejected({"version": "2.1.0", "runs": [run]})

    def test_run_missing_results(self) -> None:
        self.assert_rejected({"version": "2.1.0", "runs": [{"tool": {"driver": {"name": "t"}}}]})

    def test_result_missing_rule_id(self) -> None:
        entry = result()
        del entry["ruleId"]
        self.assert_rejected(sarif(results=[entry]))

    def test_result_missing_message_text(self) -> None:
        entry = result()
        entry["message"] = {}
        self.assert_rejected(sarif(results=[entry]))
        del entry["message"]
        self.assert_rejected(sarif(results=[entry]))

    def test_result_invalid_level(self) -> None:
        self.assert_rejected(sarif(results=[result(level="critical")]))

    def test_result_not_object(self) -> None:
        self.assert_rejected(sarif(results=["oops"]))

    def test_invalid_location(self) -> None:
        self.assert_rejected(sarif(results=[result(line=-1)]))
        entry = result()
        del entry["locations"][0]["physicalLocation"]["artifactLocation"]
        self.assert_rejected(sarif(results=[entry]))


class TestMerge(unittest.TestCase):
    def test_deduplicates_across_tools_keeping_worst_level(self) -> None:
        merged = merge_sarif(
            [
                sarif("toolB", [result(level="note")]),
                sarif("toolA", [result(level="error"), result(rule="R2")]),
            ]
        )
        self.assertEqual(len(merged), 2)
        first = merged[0]
        self.assertEqual(first.rule_id, "R1")
        self.assertEqual(first.level, "error")
        self.assertEqual(first.tools, ("toolA", "toolB"))
        self.assertEqual(merged[1].tools, ("toolA",))

    def test_merge_is_order_independent(self) -> None:
        a = parse_sarif(sarif("toolA", [result(), result(rule="R2", level="error")]))
        b = parse_sarif(sarif("toolB", [result(), result(rule="R3", uri="z.py")]))
        self.assertEqual(merge_findings(a + b), merge_findings(b + a))

    def test_malformed_document_fails_whole_merge(self) -> None:
        with self.assertRaises(SarifError):
            merge_sarif([sarif(results=[result()]), {"version": "2.1.0"}])


class TestBaseline(unittest.TestCase):
    def test_valid_baseline(self) -> None:
        fp = "a" * 64
        baseline = parse_baseline([{"fingerprint": fp, "expires": "2026-12-31", "reason": "legacy"}])
        self.assertEqual(baseline[fp].expires, dt.date(2026, 12, 31))

    def test_rejects_malformed_entries(self) -> None:
        good = {"fingerprint": "a" * 64, "expires": "2026-12-31", "reason": "legacy"}
        bad_entries = [
            {},
            "not-an-entry",
            {**good, "fingerprint": "xyz"},
            {**good, "expires": "31/12/2026"},
            {**good, "expires": None},
            {**good, "reason": " "},
        ]
        for entry in bad_entries:
            with self.subTest(entry=entry), self.assertRaises(SarifError):
                parse_baseline([entry])
        with self.assertRaises(SarifError):
            parse_baseline([good, good])
        with self.assertRaises(SarifError):
            parse_baseline({"fingerprint": "a" * 64})


class TestGate(unittest.TestCase):
    def setUp(self) -> None:
        self.findings = merge_sarif(
            [
                sarif(
                    "toolA",
                    [
                        result(rule="E1", level="error"),
                        result(rule="W1", level="warning"),
                        result(rule="W2", level="warning", line=20),
                        result(rule="N1", level="note"),
                    ],
                )
            ]
        )
        self.by_rule = {f.rule_id: f for f in self.findings}

    def baseline(self, rule, expires):
        return parse_baseline(
            [{"fingerprint": self.by_rule[rule].fingerprint, "expires": expires, "reason": "tracked"}]
        )

    def test_default_config_fails_on_any_error(self) -> None:
        outcome = evaluate_gate(self.findings, {}, GateConfig(), TODAY)
        self.assertFalse(outcome.passed)
        self.assertEqual(outcome.counts, {"error": 1, "warning": 2, "note": 1})
        self.assertEqual(outcome.violations, ("1 active error finding(s) exceed cap of 0",))

    def test_active_suppression_removes_finding(self) -> None:
        outcome = evaluate_gate(self.findings, self.baseline("E1", "2026-06-30"), GateConfig(), TODAY)
        self.assertTrue(outcome.passed)
        self.assertEqual([f.rule_id for f in outcome.suppressed], ["E1"])
        self.assertEqual(outcome.expired, ())
        self.assertEqual(outcome.counts["error"], 0)

    def test_suppression_valid_through_expiry_day(self) -> None:
        outcome = evaluate_gate(self.findings, self.baseline("E1", "2026-06-01"), GateConfig(), TODAY)
        self.assertTrue(outcome.passed)

    def test_expired_suppression_fails_gate_as_active(self) -> None:
        outcome = evaluate_gate(self.findings, self.baseline("E1", "2026-05-31"), GateConfig(), TODAY)
        self.assertFalse(outcome.passed)
        self.assertEqual([f.rule_id for f in outcome.expired], ["E1"])
        self.assertIn(self.by_rule["E1"], outcome.active)
        self.assertEqual(outcome.suppressed, ())

    def test_warning_and_note_caps(self) -> None:
        config = GateConfig(max_error=1, max_warning=2, max_note=1)
        self.assertTrue(evaluate_gate(self.findings, {}, config, TODAY).passed)
        config = GateConfig(max_error=1, max_warning=1, max_note=0)
        outcome = evaluate_gate(self.findings, {}, config, TODAY)
        self.assertFalse(outcome.passed)
        self.assertEqual(
            outcome.violations,
            (
                "2 active warning finding(s) exceed cap of 1",
                "1 active note finding(s) exceed cap of 0",
            ),
        )

    def test_unlimited_caps_pass(self) -> None:
        config = GateConfig(max_error=None, max_warning=None, max_note=None)
        self.assertTrue(evaluate_gate(self.findings, {}, config, TODAY).passed)

    def test_invalid_caps_rejected(self) -> None:
        for kwargs in ({"max_error": -1}, {"max_warning": "3"}, {"max_note": True}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                GateConfig(**kwargs)


class TestMarkdown(unittest.TestCase):
    def test_rendering_is_deterministic(self) -> None:
        findings = merge_sarif(
            [
                sarif("toolB", [result(rule="E1", level="error")]),
                sarif("toolA", [result(rule="E1", level="error"), result(rule="W1", uri="lib/x.py", line=3)]),
            ]
        )
        e1 = next(f for f in findings if f.rule_id == "E1")
        baseline = parse_baseline([{"fingerprint": e1.fingerprint, "expires": "2026-01-01", "reason": "old"}])
        config = GateConfig()
        outcome = evaluate_gate(findings, baseline, config, TODAY)
        markdown = render_markdown(outcome, config)
        self.assertEqual(markdown, render_markdown(evaluate_gate(reversed(findings), baseline, config, TODAY), config))
        self.assertEqual(
            markdown,
            "# SARIF gate: FAILED\n"
            "\n"
            "| Level | Active | Cap |\n"
            "| --- | ---: | ---: |\n"
            "| error | 1 | 0 |\n"
            "| warning | 1 | unlimited |\n"
            "| note | 0 | unlimited |\n"
            "\n"
            "Suppressed: 0; expired suppressions: 1\n"
            "\n"
            "## Violations\n"
            "\n"
            "- 1 active error finding(s) exceed cap of 0\n"
            "\n"
            "## Active findings\n"
            "\n"
            "- **error** `E1` src/app.py:10 — Bad thing [toolA, toolB] (suppression expired)\n"
            "- **warning** `W1` lib/x.py:3 — Bad thing [toolA]\n",
        )

    def test_passing_summary_has_no_findings_section(self) -> None:
        outcome = evaluate_gate((), {}, GateConfig(), TODAY)
        markdown = render_markdown(outcome, GateConfig())
        self.assertTrue(markdown.startswith("# SARIF gate: PASSED\n"))
        self.assertNotIn("## Active findings", markdown)


if __name__ == "__main__":
    unittest.main()
