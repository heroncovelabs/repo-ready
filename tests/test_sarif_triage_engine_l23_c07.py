import datetime as dt
import json
import unittest

from repo_ready.sarif_gate_l23_c07 import (
    BaselineError,
    GateThresholds,
    Suppression,
    deduplicate,
    evaluate_gate,
    load_baseline,
    merge_sarif,
    render_markdown,
)
from repo_ready.sarif_normalizer_l23_c07 import (
    SarifError,
    content_fingerprint,
    parse_sarif,
)

TODAY = dt.date(2026, 6, 1)


def result(rule="py.sql-injection", level="error", text="Unsafe query", uri="src/app.py", line=10):
    entry = {"ruleId": rule, "message": {"text": text}}
    if level is not None:
        entry["level"] = level
    if uri is not None:
        location = {"artifactLocation": {"uri": uri}}
        if line is not None:
            location["region"] = {"startLine": line}
        entry["locations"] = [{"physicalLocation": location}]
    return entry


def log(*results, tool="semgrep"):
    return {
        "version": "2.1.0",
        "runs": [{"tool": {"driver": {"name": tool}}, "results": list(results)}],
    }


def baseline(*entries):
    return {"suppressions": list(entries)}


class TestParsing(unittest.TestCase):
    def test_parses_json_text_and_normalizes_fields(self) -> None:
        findings = parse_sarif(json.dumps(log(result(text="Unsafe   query\n", uri="./src//app.py"))))
        self.assertEqual(len(findings), 1)
        finding = findings[0]
        self.assertEqual(finding.rule_id, "py.sql-injection")
        self.assertEqual(finding.level, "error")
        self.assertEqual(finding.message, "Unsafe query")
        self.assertEqual(finding.uri, "src/app.py")
        self.assertEqual(finding.start_line, 10)
        self.assertEqual(finding.tools, ("semgrep",))

    def test_level_defaults_to_warning(self) -> None:
        [finding] = parse_sarif(log(result(level=None)))
        self.assertEqual(finding.level, "warning")

    def test_result_without_location(self) -> None:
        [finding] = parse_sarif(log(result(uri=None)))
        self.assertEqual((finding.uri, finding.start_line), ("", 0))

    def test_rule_id_from_rule_reference(self) -> None:
        entry = result()
        del entry["ruleId"]
        entry["rule"] = {"id": "py.ref"}
        [finding] = parse_sarif(log(entry))
        self.assertEqual(finding.rule_id, "py.ref")

    def test_output_is_sorted_and_deterministic(self) -> None:
        a = log(result(rule="b"), result(rule="a"))
        b = log(result(rule="a"), result(rule="b"))
        self.assertEqual(parse_sarif(a), parse_sarif(b))


class TestFingerprint(unittest.TestCase):
    def test_stable_across_line_shift_and_tool(self) -> None:
        [first] = parse_sarif(log(result(line=10), tool="semgrep"))
        [second] = parse_sarif(log(result(line=42), tool="codeql"))
        self.assertEqual(first.fingerprint, second.fingerprint)

    def test_known_value_is_stable(self) -> None:
        expected = content_fingerprint("py.sql-injection", "src/app.py", "Unsafe query")
        self.assertEqual(content_fingerprint("py.sql-injection", "file://src/app.py", " Unsafe  query "), expected)
        self.assertRegex(expected, r"^[0-9a-f]{64}$")

    def test_content_changes_fingerprint(self) -> None:
        base = content_fingerprint("r", "a.py", "m")
        self.assertNotEqual(base, content_fingerprint("r2", "a.py", "m"))
        self.assertNotEqual(base, content_fingerprint("r", "b.py", "m"))
        self.assertNotEqual(base, content_fingerprint("r", "a.py", "m2"))


class TestMalformedSarif(unittest.TestCase):
    def assert_rejected(self, source) -> None:
        with self.assertRaises(SarifError):
            parse_sarif(source)

    def test_invalid_json(self) -> None:
        self.assert_rejected("{not json")

    def test_top_level_not_object(self) -> None:
        self.assert_rejected("[]")

    def test_wrong_or_missing_version(self) -> None:
        bad = log(result())
        bad["version"] = "2.0.0"
        self.assert_rejected(bad)
        del bad["version"]
        self.assert_rejected(bad)

    def test_missing_runs(self) -> None:
        self.assert_rejected({"version": "2.1.0"})
        self.assert_rejected({"version": "2.1.0", "runs": {}})

    def test_missing_tool_driver_name(self) -> None:
        bad = log(result())
        del bad["runs"][0]["tool"]["driver"]["name"]
        self.assert_rejected(bad)
        bad["runs"][0]["tool"] = "semgrep"
        self.assert_rejected(bad)

    def test_missing_results(self) -> None:
        bad = log(result())
        del bad["runs"][0]["results"]
        self.assert_rejected(bad)

    def test_run_or_result_not_object(self) -> None:
        self.assert_rejected({"version": "2.1.0", "runs": ["x"]})
        self.assert_rejected(log("x"))

    def test_missing_rule_id(self) -> None:
        entry = result()
        del entry["ruleId"]
        self.assert_rejected(log(entry))
        self.assert_rejected(log(result(rule="  ")))

    def test_missing_message_text(self) -> None:
        entry = result()
        entry["message"] = {"id": "msg1"}
        self.assert_rejected(log(entry))
        del entry["message"]
        self.assert_rejected(log(entry))

    def test_unknown_level(self) -> None:
        self.assert_rejected(log(result(level="critical")))

    def test_malformed_locations(self) -> None:
        entry = result()
        entry["locations"] = {"uri": "a.py"}
        self.assert_rejected(log(entry))
        entry["locations"] = [{"physicalLocation": {"artifactLocation": {}}}]
        self.assert_rejected(log(entry))
        self.assert_rejected(log(result(line=0)))
        self.assert_rejected(log(result(line="10")))

    def test_merge_fails_closed_if_any_log_is_bad(self) -> None:
        with self.assertRaises(SarifError):
            merge_sarif([log(result()), {"version": "2.1.0"}])


class TestDeduplication(unittest.TestCase):
    def test_same_issue_from_two_tools_merges(self) -> None:
        findings = merge_sarif(
            [
                log(result(level="warning", line=12), tool="semgrep"),
                log(result(level="error", line=10), tool="codeql"),
            ]
        )
        self.assertEqual(len(findings), 1)
        merged = findings[0]
        self.assertEqual(merged.level, "error")
        self.assertEqual(merged.start_line, 10)
        self.assertEqual(merged.tools, ("codeql", "semgrep"))

    def test_distinct_issues_are_kept(self) -> None:
        findings = merge_sarif([log(result(rule="a"), result(rule="b")), log(result(rule="a"), tool="codeql")])
        self.assertEqual([item.rule_id for item in findings], ["a", "b"])

    def test_merge_order_does_not_matter(self) -> None:
        first = log(result(level="note"), result(rule="x"), tool="t1")
        second = log(result(level="error", line=3), tool="t2")
        self.assertEqual(merge_sarif([first, second]), merge_sarif([second, first]))

    def test_missing_line_does_not_win(self) -> None:
        findings = parse_sarif(log(result(line=None))) + parse_sarif(log(result(line=7), tool="b"))
        [merged] = deduplicate(findings)
        self.assertEqual(merged.start_line, 7)


class TestBaseline(unittest.TestCase):
    def setUp(self) -> None:
        self.fingerprint = parse_sarif(log(result()))[0].fingerprint

    def test_loads_valid_baseline(self) -> None:
        text = json.dumps(baseline({"fingerprint": self.fingerprint, "reason": "legacy", "expires": "2026-12-31"}))
        self.assertEqual(
            load_baseline(text),
            [Suppression(self.fingerprint, "legacy", dt.date(2026, 12, 31))],
        )

    def test_rejects_malformed_baselines(self) -> None:
        good = {"fingerprint": self.fingerprint, "reason": "legacy", "expires": "2026-12-31"}
        bad_inputs = [
            "{nope",
            [],
            {},
            {"suppressions": {}},
            baseline("x"),
            baseline({**good, "fingerprint": "abc"}),
            baseline({**good, "fingerprint": self.fingerprint.upper()}),
            baseline({**good, "reason": " "}),
            baseline({k: v for k, v in good.items() if k != "expires"}),
            baseline({**good, "expires": "31/12/2026"}),
            baseline({**good, "expires": 20261231}),
            baseline(good, good),
        ]
        for source in bad_inputs:
            with self.subTest(source=source), self.assertRaises(BaselineError):
                load_baseline(json.dumps(source) if not isinstance(source, str) else source)


class TestSuppression(unittest.TestCase):
    def setUp(self) -> None:
        self.findings = merge_sarif([log(result(), result(rule="other", level="warning"))])
        self.target = next(item for item in self.findings if item.rule_id == "py.sql-injection")

    def suppress(self, expires: str) -> list:
        return load_baseline(baseline({"fingerprint": self.target.fingerprint, "reason": "triaged", "expires": expires}))

    def test_active_suppression_hides_finding(self) -> None:
        outcome = evaluate_gate(self.findings, self.suppress("2026-07-01"), GateThresholds(), TODAY)
        self.assertTrue(outcome.passed)
        self.assertEqual(outcome.suppressed, (self.target,))
        self.assertEqual(outcome.expired, ())
        self.assertNotIn(self.target, outcome.active)

    def test_suppression_valid_through_expiry_day(self) -> None:
        outcome = evaluate_gate(self.findings, self.suppress("2026-06-01"), GateThresholds(), TODAY)
        self.assertTrue(outcome.passed)
        self.assertEqual(outcome.suppressed, (self.target,))

    def test_expired_suppression_fails_gate(self) -> None:
        outcome = evaluate_gate(self.findings, self.suppress("2026-05-31"), GateThresholds(), TODAY)
        self.assertFalse(outcome.passed)
        self.assertEqual(outcome.expired, (self.target,))
        self.assertIn(self.target, outcome.active)
        self.assertEqual(outcome.suppressed, ())
        self.assertEqual(outcome.counts["error"], 1)

    def test_unmatched_suppression_is_ignored(self) -> None:
        stale = Suppression("0" * 64, "gone", dt.date(2027, 1, 1))
        outcome = evaluate_gate(self.findings, [stale], GateThresholds(error=None), TODAY)
        self.assertEqual(len(outcome.active), 2)
        self.assertEqual(outcome.suppressed, ())


class TestThresholds(unittest.TestCase):
    def setUp(self) -> None:
        self.findings = merge_sarif(
            [
                log(
                    result(rule="e1", level="error"),
                    result(rule="w1", level="warning"),
                    result(rule="w2", level="warning"),
                    result(rule="n1", level="note"),
                    result(rule="x1", level="none"),
                )
            ]
        )

    def test_default_caps_fail_on_any_error(self) -> None:
        outcome = evaluate_gate(self.findings, [], GateThresholds(), TODAY)
        self.assertFalse(outcome.passed)
        self.assertEqual(dict(outcome.counts), {"error": 1, "warning": 2, "note": 1})
        self.assertEqual(outcome.violations, ("error: 1 active finding(s) exceed cap of 0",))

    def test_counts_at_cap_pass(self) -> None:
        outcome = evaluate_gate(self.findings, [], GateThresholds(error=1, warning=2, note=1), TODAY)
        self.assertTrue(outcome.passed)
        self.assertEqual(outcome.violations, ())

    def test_each_level_cap_enforced(self) -> None:
        cases = {
            "error": GateThresholds(error=0, warning=None, note=None),
            "warning": GateThresholds(error=None, warning=1, note=None),
            "note": GateThresholds(error=None, warning=None, note=0),
        }
        for level, thresholds in cases.items():
            with self.subTest(level=level):
                outcome = evaluate_gate(self.findings, [], thresholds, TODAY)
                self.assertFalse(outcome.passed)
                self.assertEqual(len(outcome.violations), 1)
                self.assertTrue(outcome.violations[0].startswith(f"{level}:"))

    def test_unlimited_caps_pass(self) -> None:
        outcome = evaluate_gate(self.findings, [], GateThresholds(error=None), TODAY)
        self.assertTrue(outcome.passed)

    def test_empty_input_passes(self) -> None:
        self.assertTrue(evaluate_gate(merge_sarif([log()]), [], GateThresholds(), TODAY).passed)

    def test_invalid_caps_rejected(self) -> None:
        for cap in (-1, True, 1.5, "2"):
            with self.subTest(cap=cap), self.assertRaises(ValueError):
                GateThresholds(warning=cap)


class TestMarkdown(unittest.TestCase):
    def test_render_is_deterministic(self) -> None:
        findings = merge_sarif(
            [
                log(result(rule="w1", level="warning", uri="b.py", line=3)),
                log(result(rule="e1", level="error", uri="a.py", line=None), tool="codeql"),
            ]
        )
        outcome = evaluate_gate(findings, [], GateThresholds(), TODAY)
        expected = (
            "## SARIF gate: FAIL\n"
            "\n"
            "| Level | Active |\n"
            "| --- | ---: |\n"
            "| error | 1 |\n"
            "| warning | 1 |\n"
            "| note | 0 |\n"
            "\n"
            "Suppressed: 0; expired suppressions: 0\n"
            "\n"
            "### Violations\n"
            "\n"
            "- error: 1 active finding(s) exceed cap of 0\n"
            "\n"
            "### Active findings\n"
            "\n"
            "| Level | Rule | Location | Tools | Note |\n"
            "| --- | --- | --- | --- | --- |\n"
            "| error | e1 | a.py | codeql |  |\n"
            "| warning | w1 | b.py:3 | semgrep |  |\n"
        )
        self.assertEqual(render_markdown(outcome), expected)
        reordered = evaluate_gate(list(reversed(findings)), [], GateThresholds(), TODAY)
        self.assertEqual(render_markdown(reordered), expected)

    def test_render_marks_expired_and_escapes_pipes(self) -> None:
        findings = merge_sarif([log(result(rule="a|b"))])
        expired = [Suppression(findings[0].fingerprint, "old", dt.date(2026, 1, 1))]
        text = render_markdown(evaluate_gate(findings, expired, GateThresholds(), TODAY))
        self.assertIn("| error | a\\|b | src/app.py:10 | semgrep | suppression expired |", text)
        self.assertIn("expired suppressions: 1", text)

    def test_passing_render_has_no_finding_sections(self) -> None:
        text = render_markdown(evaluate_gate([], [], GateThresholds(), TODAY))
        self.assertTrue(text.startswith("## SARIF gate: PASS\n"))
        self.assertNotIn("### Violations", text)
        self.assertNotIn("### Active findings", text)


if __name__ == "__main__":
    unittest.main()
