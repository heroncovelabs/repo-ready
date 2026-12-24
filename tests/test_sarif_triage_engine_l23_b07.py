import json
import unittest
from datetime import date

from repo_ready.sarif_gate_l23_b07 import (
    GateThresholds,
    deduplicate,
    evaluate_gate,
    parse_baseline,
    render_markdown,
)
from repo_ready.sarif_normalizer_l23_b07 import SarifError, fingerprint, parse_sarif

TODAY = date(2026, 6, 1)


def result(rule="py.sql-injection", level="error", text="Unsafe query", uri="src/app.py", line=10):
    entry = {"ruleId": rule, "message": {"text": text}}
    if level is not None:
        entry["level"] = level
    if uri is not None:
        entry["locations"] = [
            {"physicalLocation": {"artifactLocation": {"uri": uri}, "region": {"startLine": line}}}
        ]
    return entry


def sarif(*runs):
    return {
        "version": "2.1.0",
        "runs": [{"tool": {"driver": {"name": name}}, "results": list(results)} for name, results in runs],
    }


def baseline(*entries):
    return parse_baseline(
        {"suppressions": [{"fingerprint": fp, "reason": "accepted risk", "expires": exp} for fp, exp in entries]}
    )


class TestParseSarif(unittest.TestCase):
    def test_normalizes_results(self) -> None:
        (finding,) = parse_sarif(sarif(("semgrep", [result(uri="./src\\app.py")])))
        self.assertEqual(finding.rule_id, "py.sql-injection")
        self.assertEqual(finding.level, "error")
        self.assertEqual(finding.message, "Unsafe query")
        self.assertEqual(finding.path, "src/app.py")
        self.assertEqual(finding.start_line, 10)
        self.assertEqual(finding.tools, ("semgrep",))

    def test_accepts_json_text_and_defaults(self) -> None:
        log = sarif(("tool", [result(level=None, uri=None)]))
        (finding,) = parse_sarif(json.dumps(log))
        self.assertEqual(finding.level, "warning")
        self.assertEqual((finding.path, finding.start_line), ("", 0))

    def test_rule_id_from_rule_reference(self) -> None:
        entry = {"rule": {"id": "R1"}, "message": {"text": "m"}}
        (finding,) = parse_sarif(sarif(("tool", [entry])))
        self.assertEqual(finding.rule_id, "R1")

    def test_output_is_sorted_and_deterministic(self) -> None:
        log = sarif(("a", [result(uri="z.py"), result(uri="b.py", line=3), result(uri="b.py", line=1)]))
        findings = parse_sarif(log)
        self.assertEqual([(f.path, f.start_line) for f in findings], [("b.py", 1), ("b.py", 3), ("z.py", 10)])
        self.assertEqual(findings, parse_sarif(json.dumps(log)))

    def test_fingerprint_is_stable_and_content_based(self) -> None:
        fp = fingerprint("R1", "src/a.py", 3, "bad  thing\n")
        self.assertEqual(fp, fingerprint("R1", "./src/a.py", 3, "bad thing"))
        self.assertRegex(fp, r"^[0-9a-f]{64}$")
        self.assertNotEqual(fp, fingerprint("R2", "src/a.py", 3, "bad thing"))
        self.assertNotEqual(fp, fingerprint("R1", "src/a.py", 4, "bad thing"))
        self.assertNotEqual(fp, fingerprint("R1", "src/b.py", 3, "bad thing"))

    def test_fingerprint_ignores_tool_and_level(self) -> None:
        (a,) = parse_sarif(sarif(("semgrep", [result(level="error")])))
        (b,) = parse_sarif(sarif(("codeql", [result(level="note")])))
        self.assertEqual(a.fingerprint, b.fingerprint)


class TestMalformedSarif(unittest.TestCase):
    def assert_rejected(self, log) -> None:
        with self.assertRaises(SarifError):
            parse_sarif(log)

    def test_invalid_json(self) -> None:
        self.assert_rejected("{not json")

    def test_non_object_root(self) -> None:
        self.assert_rejected([])

    def test_wrong_or_missing_version(self) -> None:
        self.assert_rejected({"version": "2.0.0", "runs": []})
        self.assert_rejected({"runs": []})

    def test_missing_runs(self) -> None:
        self.assert_rejected({"version": "2.1.0"})
        self.assert_rejected({"version": "2.1.0", "runs": {}})

    def test_missing_tool_driver_name(self) -> None:
        self.assert_rejected({"version": "2.1.0", "runs": [{"results": []}]})
        self.assert_rejected({"version": "2.1.0", "runs": [{"tool": {"driver": {}}, "results": []}]})
        self.assert_rejected({"version": "2.1.0", "runs": ["run"]})

    def test_missing_results(self) -> None:
        self.assert_rejected({"version": "2.1.0", "runs": [{"tool": {"driver": {"name": "t"}}}]})

    def test_result_missing_rule_id(self) -> None:
        self.assert_rejected(sarif(("t", [{"message": {"text": "m"}}])))

    def test_result_missing_message_text(self) -> None:
        self.assert_rejected(sarif(("t", [{"ruleId": "R1"}])))
        self.assert_rejected(sarif(("t", [{"ruleId": "R1", "message": {"text": " "}}])))

    def test_result_not_object(self) -> None:
        self.assert_rejected(sarif(("t", ["oops"])))

    def test_invalid_level(self) -> None:
        self.assert_rejected(sarif(("t", [result(level="critical")])))

    def test_malformed_locations(self) -> None:
        self.assert_rejected(sarif(("t", [dict(result(uri=None), locations={})])))
        self.assert_rejected(sarif(("t", [dict(result(uri=None), locations=["src/app.py"])])))
        self.assert_rejected(sarif(("t", [result(uri="")])))
        self.assert_rejected(sarif(("t", [result(line=0)])))
        self.assert_rejected(sarif(("t", [result(line="7")])))


class TestDeduplicate(unittest.TestCase):
    def test_merges_tools_and_keeps_most_severe_level(self) -> None:
        log = sarif(
            ("semgrep", [result(level="note")]),
            ("codeql", [result(level="error"), result(rule="other", line=2)]),
            ("bandit", [result(level="warning")]),
        )
        merged = deduplicate(parse_sarif(log))
        self.assertEqual(len(merged), 2)
        main = next(f for f in merged if f.rule_id == "py.sql-injection")
        self.assertEqual(main.tools, ("bandit", "codeql", "semgrep"))
        self.assertEqual(main.level, "error")

    def test_distinct_findings_are_kept(self) -> None:
        findings = parse_sarif(sarif(("t", [result(line=1), result(line=2), result(text="Other")])))
        self.assertEqual(len(deduplicate(findings)), 3)

    def test_order_independent(self) -> None:
        findings = parse_sarif(sarif(("a", [result(level="note")]), ("b", [result()])))
        self.assertEqual(deduplicate(findings), deduplicate(reversed(findings)))


class TestBaseline(unittest.TestCase):
    def setUp(self) -> None:
        log = sarif(("semgrep", [result(), result(rule="js.xss", level="warning", uri="web/a.js", line=4)]))
        self.findings = parse_sarif(log)
        self.sql = next(f for f in self.findings if f.rule_id == "py.sql-injection")
        self.xss = next(f for f in self.findings if f.rule_id == "js.xss")

    def test_active_suppression_hides_finding(self) -> None:
        gate = evaluate_gate(self.findings, baseline((self.sql.fingerprint, "2026-12-31")), GateThresholds(), today=TODAY)
        self.assertTrue(gate.passed)
        self.assertEqual(gate.suppressed, (self.sql,))
        self.assertEqual(gate.active, (self.xss,))
        self.assertEqual(gate.expired, ())

    def test_suppression_valid_through_expiry_day(self) -> None:
        gate = evaluate_gate(self.findings, baseline((self.sql.fingerprint, "2026-06-01")), GateThresholds(), today=TODAY)
        self.assertTrue(gate.passed)

    def test_expired_suppression_fails_gate_as_active(self) -> None:
        gate = evaluate_gate(self.findings, baseline((self.sql.fingerprint, "2026-05-31")), GateThresholds(), today=TODAY)
        self.assertFalse(gate.passed)
        self.assertIn(self.sql, gate.active)
        self.assertEqual(gate.expired, (self.sql,))
        self.assertEqual(gate.suppressed, ())
        self.assertEqual(gate.counts["error"], 1)

    def test_rejects_malformed_baseline(self) -> None:
        fp = self.sql.fingerprint
        bad = [
            [],
            {},
            {"suppressions": ["x"]},
            {"suppressions": [{"fingerprint": "abc", "reason": "r", "expires": "2027-01-01"}]},
            {"suppressions": [{"fingerprint": fp, "reason": "", "expires": "2027-01-01"}]},
            {"suppressions": [{"fingerprint": fp, "reason": "r"}]},
            {"suppressions": [{"fingerprint": fp, "reason": "r", "expires": "next year"}]},
            {"suppressions": [{"fingerprint": fp, "reason": "r", "expires": 20270101}]},
            {"suppressions": [{"fingerprint": fp, "reason": "r", "expires": "2027-01-01"}] * 2},
        ]
        for data in bad:
            with self.subTest(data=data), self.assertRaises(SarifError):
                parse_baseline(data)


class TestGateThresholds(unittest.TestCase):
    def setUp(self) -> None:
        self.findings = parse_sarif(
            sarif(
                (
                    "t",
                    [
                        result(rule="E1", level="error"),
                        result(rule="W1", level="warning"),
                        result(rule="W2", level="warning"),
                        result(rule="N1", level="note"),
                        result(rule="X1", level="none"),
                    ],
                )
            )
        )

    def gate(self, **caps):
        return evaluate_gate(self.findings, {}, GateThresholds(**caps), today=TODAY)

    def test_default_fails_on_any_error(self) -> None:
        gate = self.gate()
        self.assertFalse(gate.passed)
        self.assertEqual(gate.violations, ("1 active error finding(s) exceed the cap of 0",))

    def test_passes_when_counts_at_caps(self) -> None:
        gate = self.gate(max_error=1, max_warning=2, max_note=1)
        self.assertTrue(gate.passed)
        self.assertEqual(dict(gate.counts), {"error": 1, "warning": 2, "note": 1, "none": 1})

    def test_fails_on_warning_and_note_caps(self) -> None:
        gate = self.gate(max_error=None, max_warning=1, max_note=0)
        self.assertFalse(gate.passed)
        self.assertEqual(
            gate.violations,
            (
                "2 active warning finding(s) exceed the cap of 1",
                "1 active note finding(s) exceed the cap of 0",
            ),
        )

    def test_unlimited_caps_pass(self) -> None:
        self.assertTrue(self.gate(max_error=None).passed)

    def test_empty_input_passes(self) -> None:
        self.assertTrue(evaluate_gate([], {}, GateThresholds(), today=TODAY).passed)

    def test_rejects_invalid_caps(self) -> None:
        for caps in ({"max_error": -1}, {"max_warning": "3"}, {"max_note": True}):
            with self.subTest(caps=caps), self.assertRaises(SarifError):
                GateThresholds(**caps)


class TestRenderMarkdown(unittest.TestCase):
    def test_renders_failing_summary(self) -> None:
        log = sarif(
            ("semgrep", [result(text="Unsafe `query` | *now*")]),
            ("codeql", [result(text="Unsafe `query` | *now*"), result(rule="W1", level="warning", uri=None)]),
        )
        findings = parse_sarif(log)
        expired_fp = next(f.fingerprint for f in findings if f.rule_id == "py.sql-injection")
        gate = evaluate_gate(findings, baseline((expired_fp, "2026-01-01")), GateThresholds(), today=TODAY)
        expected = (
            "## SARIF gate: FAIL\n"
            "\n"
            "| Level | Active | Cap |\n"
            "| --- | ---: | ---: |\n"
            "| error | 1 | 0 |\n"
            "| warning | 1 | unlimited |\n"
            "| note | 0 | unlimited |\n"
            "\n"
            "Suppressed: 0; expired suppressions: 1\n"
            "\n"
            "### Violations\n"
            "\n"
            "- 1 active error finding(s) exceed the cap of 0\n"
            "\n"
            "### Active findings\n"
            "\n"
            "- **warning** W1 at (no location) (codeql): Unsafe query\n"
            "- **error** py.sql-injection at src/app.py:10 (codeql, semgrep):"
            " Unsafe \\`query\\` \\| \\*now\\* (suppression expired)\n"
        )
        self.assertEqual(render_markdown(gate), expected)

    def test_renders_passing_summary_deterministically(self) -> None:
        findings = parse_sarif(sarif(("t", [result(level="note")])))
        first = render_markdown(evaluate_gate(findings, {}, GateThresholds(), today=TODAY))
        second = render_markdown(evaluate_gate(list(reversed(findings)), {}, GateThresholds(), today=TODAY))
        self.assertEqual(first, second)
        self.assertTrue(first.startswith("## SARIF gate: PASS\n"))
        self.assertNotIn("### Violations", first)


if __name__ == "__main__":
    unittest.main()
