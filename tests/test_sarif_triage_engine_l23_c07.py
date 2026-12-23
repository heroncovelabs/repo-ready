import json
import unittest
from datetime import date

from repo_ready.sarif_gate_l23_c07 import (
    GateThresholds,
    evaluate_gate,
    merge_findings,
    merge_sarif,
    parse_baseline,
    render_markdown,
)
from repo_ready.sarif_normalizer_l23_c07 import (
    SarifError,
    fingerprint,
    load_findings,
    parse_sarif,
)

TODAY = date(2026, 6, 15)


def result(rule_id="py.eval", level="error", message="Use of eval", uri="src/app.py", line=10):
    item = {"ruleId": rule_id, "message": {"text": message}}
    if level is not None:
        item["level"] = level
    if uri is not None:
        item["locations"] = [
            {
                "physicalLocation": {
                    "artifactLocation": {"uri": uri},
                    "region": {"startLine": line},
                }
            }
        ]
    return item


def log(*runs):
    return {"version": "2.1.0", "runs": list(runs)}


def run(tool, *results):
    return {"tool": {"driver": {"name": tool}}, "results": list(results)}


def baseline(*entries):
    return {"suppressions": list(entries)}


def entry(finding, expires="2026-12-31", reason="accepted risk"):
    return {"fingerprint": finding.fingerprint, "reason": reason, "expires": expires}


class TestNormalization(unittest.TestCase):
    def test_parses_json_text_and_normalizes(self) -> None:
        text = json.dumps(log(run("semgrep", result())))
        [finding] = load_findings(text)
        self.assertEqual(finding.rule_id, "py.eval")
        self.assertEqual(finding.level, "error")
        self.assertEqual(finding.uri, "src/app.py")
        self.assertEqual(finding.start_line, 10)
        self.assertEqual(finding.tools, ("semgrep",))

    def test_level_defaults_to_warning(self) -> None:
        [finding] = load_findings(log(run("t", result(level=None))))
        self.assertEqual(finding.level, "warning")

    def test_rule_object_id_and_missing_location(self) -> None:
        item = {"rule": {"id": "R1"}, "message": {"text": "m"}}
        [finding] = load_findings(log(run("t", item)))
        self.assertEqual((finding.rule_id, finding.uri, finding.start_line), ("R1", "", None))

    def test_null_artifact_location_and_region(self) -> None:
        item = {**result(), "locations": [{"physicalLocation": {"artifactLocation": None, "region": None}}]}
        [finding] = load_findings(log(run("t", item)))
        self.assertEqual((finding.uri, finding.start_line), ("", None))

    def test_fingerprint_is_stable_across_tools_lines_and_whitespace(self) -> None:
        [a] = load_findings(log(run("semgrep", result(line=10))))
        [b] = load_findings(log(run("bandit", result(line=99, message="Use  of\neval"))))
        self.assertEqual(a.fingerprint, b.fingerprint)
        self.assertEqual(a.fingerprint, fingerprint("py.eval", "src/app.py", "Use of eval"))
        self.assertEqual(len(a.fingerprint), 64)

    def test_fingerprint_differs_on_content(self) -> None:
        base = fingerprint("r", "a.py", "m")
        self.assertNotEqual(base, fingerprint("r2", "a.py", "m"))
        self.assertNotEqual(base, fingerprint("r", "b.py", "m"))
        self.assertNotEqual(base, fingerprint("r", "a.py", "other"))

    def test_output_order_is_deterministic(self) -> None:
        results = [
            result("b", "note", uri="z.py"),
            result("a", "warning", uri="a.py"),
            result("c", "error", uri="m.py"),
        ]
        forward = load_findings(log(run("t", *results)))
        backward = load_findings(log(run("t", *reversed(results))))
        self.assertEqual(forward, backward)
        self.assertEqual([f.level for f in forward], ["error", "warning", "note"])


class TestMalformedSarif(unittest.TestCase):
    def assertRejected(self, source) -> None:
        with self.assertRaises(SarifError):
            parse_sarif(source)

    def test_invalid_json(self) -> None:
        self.assertRejected("{not json")
        self.assertRejected(b"")

    def test_top_level_must_be_object(self) -> None:
        self.assertRejected("[]")

    def test_version_must_be_2_1_0(self) -> None:
        self.assertRejected({"version": "2.0.0", "runs": []})
        self.assertRejected({"runs": []})

    def test_runs_must_be_array_of_objects(self) -> None:
        self.assertRejected({"version": "2.1.0"})
        self.assertRejected({"version": "2.1.0", "runs": {}})
        self.assertRejected(log("run"))

    def test_run_requires_tool_name_and_results(self) -> None:
        self.assertRejected(log({"results": []}))
        self.assertRejected(log({"tool": {"driver": {"name": " "}}, "results": []}))
        self.assertRejected(log({"tool": {"driver": {"name": "t"}}}))
        self.assertRejected(log({"tool": {"driver": {"name": "t"}}, "results": {}}))

    def test_result_requires_rule_id_and_message(self) -> None:
        self.assertRejected(log(run("t", "result")))
        self.assertRejected(log(run("t", {"message": {"text": "m"}})))
        self.assertRejected(log(run("t", {"ruleId": "r"})))
        self.assertRejected(log(run("t", {"ruleId": "r", "message": {"text": ""}})))

    def test_result_level_and_locations_validated(self) -> None:
        self.assertRejected(log(run("t", result(level="fatal"))))
        self.assertRejected(log(run("t", result(line=0))))
        self.assertRejected(log(run("t", result(line="3"))))
        self.assertRejected(log(run("t", {**result(), "locations": {}})))
        bad_uri = {**result(), "locations": [{"physicalLocation": {"artifactLocation": {"uri": 5}}}]}
        self.assertRejected(log(run("t", bad_uri)))

    def test_merge_fails_closed_on_any_bad_log(self) -> None:
        with self.assertRaises(SarifError):
            merge_sarif([log(run("t", result())), {"version": "2.1.0"}])


class TestDeduplication(unittest.TestCase):
    def test_same_finding_from_two_tools_merges(self) -> None:
        merged = merge_sarif(
            [
                log(run("semgrep", result(level="warning", line=12))),
                log(run("bandit", result(level="error", line=10))),
            ]
        )
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0].tools, ("bandit", "semgrep"))
        self.assertEqual(merged[0].level, "error")
        self.assertEqual(merged[0].start_line, 10)

    def test_duplicates_within_one_run_merge(self) -> None:
        merged = merge_sarif([log(run("t", result(), result()))])
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0].tools, ("t",))

    def test_distinct_findings_are_kept(self) -> None:
        merged = merge_sarif([log(run("t", result(uri="a.py"), result(uri="b.py")))])
        self.assertEqual([f.uri for f in merged], ["a.py", "b.py"])

    def test_merge_is_order_independent(self) -> None:
        findings = load_findings(
            log(run("a", result(level="note")), run("b", result()), run("c", result(rule_id="x")))
        )
        self.assertEqual(merge_findings(findings), merge_findings(reversed(findings)))


class TestBaseline(unittest.TestCase):
    def setUp(self) -> None:
        [self.finding] = load_findings(log(run("t", result())))

    def test_valid_baseline(self) -> None:
        [suppression] = parse_baseline(baseline(entry(self.finding)))
        self.assertEqual(suppression.expires, date(2026, 12, 31))
        self.assertEqual(suppression.reason, "accepted risk")

    def test_malformed_baselines_rejected(self) -> None:
        good = entry(self.finding)
        for bad in (
            [],
            {},
            {"suppressions": {}},
            baseline("x"),
            baseline({**good, "fingerprint": "abc"}),
            baseline({**good, "reason": " "}),
            baseline({**good, "expires": "31/12/2026"}),
            baseline({**good, "expires": None}),
            baseline(good, good),
        ):
            with self.subTest(bad=bad), self.assertRaises(SarifError):
                parse_baseline(bad)


class TestGate(unittest.TestCase):
    def setUp(self) -> None:
        self.findings = merge_sarif(
            [
                log(
                    run(
                        "t",
                        result("e1", "error"),
                        result("w1", "warning"),
                        result("w2", "warning"),
                        result("n1", "note"),
                        result("x1", "none"),
                    )
                )
            ]
        )
        self.error = self.findings[0]

    def test_default_thresholds_fail_on_any_error(self) -> None:
        outcome = evaluate_gate(self.findings, (), GateThresholds(), today=TODAY)
        self.assertFalse(outcome.passed)
        self.assertEqual(outcome.counts, {"error": 1, "warning": 2, "note": 1})
        self.assertEqual(len(outcome.violations), 1)

    def test_caps_at_boundary_pass(self) -> None:
        caps = GateThresholds(max_error=1, max_warning=2, max_note=1)
        self.assertTrue(evaluate_gate(self.findings, (), caps, today=TODAY).passed)

    def test_each_cap_can_fail(self) -> None:
        for caps in (
            GateThresholds(max_error=0, max_warning=None, max_note=None),
            GateThresholds(max_error=None, max_warning=1, max_note=None),
            GateThresholds(max_error=None, max_warning=None, max_note=0),
        ):
            with self.subTest(caps=caps):
                outcome = evaluate_gate(self.findings, (), caps, today=TODAY)
                self.assertFalse(outcome.passed)
                self.assertEqual(len(outcome.violations), 1)

    def test_unlimited_caps_pass(self) -> None:
        caps = GateThresholds(max_error=None)
        self.assertTrue(evaluate_gate(self.findings, (), caps, today=TODAY).passed)

    def test_invalid_thresholds_rejected(self) -> None:
        for kwargs in ({"max_error": -1}, {"max_warning": 1.5}, {"max_note": True}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                GateThresholds(**kwargs)

    def test_active_suppression_hides_finding(self) -> None:
        suppressions = parse_baseline(baseline(entry(self.error, expires="2026-06-15")))
        outcome = evaluate_gate(self.findings, suppressions, GateThresholds(), today=TODAY)
        self.assertTrue(outcome.passed)
        self.assertEqual(outcome.suppressed, (self.error,))
        self.assertEqual(outcome.expired, ())
        self.assertNotIn(self.error, outcome.active)

    def test_expired_suppression_fails_gate_as_active(self) -> None:
        suppressions = parse_baseline(baseline(entry(self.error, expires="2026-06-14")))
        outcome = evaluate_gate(self.findings, suppressions, GateThresholds(), today=TODAY)
        self.assertFalse(outcome.passed)
        self.assertEqual(outcome.expired, (self.error,))
        self.assertIn(self.error, outcome.active)
        self.assertEqual(outcome.suppressed, ())
        self.assertEqual(outcome.counts["error"], 1)

    def test_suppression_applies_to_merged_multi_tool_finding(self) -> None:
        findings = merge_sarif([log(run("a", result())), log(run("b", result(line=40)))])
        suppressions = parse_baseline(baseline(entry(findings[0])))
        outcome = evaluate_gate(findings, suppressions, GateThresholds(), today=TODAY)
        self.assertTrue(outcome.passed)
        self.assertEqual(len(outcome.suppressed), 1)


class TestMarkdown(unittest.TestCase):
    def test_render_is_deterministic_and_complete(self) -> None:
        findings = merge_sarif(
            [
                log(run("semgrep", result("e1", "error", message="bad `code` <b>"))),
                log(run("bandit", result("w1", "warning", uri=None))),
            ]
        )
        suppressions = parse_baseline(baseline(entry(findings[0], expires="2026-01-01")))
        caps = GateThresholds(max_error=0, max_warning=5)
        outcome = evaluate_gate(findings, suppressions, caps, today=TODAY)
        text = render_markdown(outcome, caps)
        self.assertEqual(text, render_markdown(outcome, caps))
        self.assertEqual(
            text,
            "# SARIF gate: FAIL\n"
            "\n"
            "| Level | Active | Cap |\n"
            "| --- | ---: | ---: |\n"
            "| error | 1 | 0 |\n"
            "| warning | 1 | 5 |\n"
            "| note | 0 | - |\n"
            "\n"
            "Suppressed: 0; expired suppressions: 1\n"
            "\n"
            "## Violations\n"
            "\n"
            "- 1 active error finding(s) exceed the cap of 0\n"
            "\n"
            "## Active findings\n"
            "\n"
            "- **error** `e1` src/app.py:10: bad \\`code\\` \\<b\\> [semgrep] (suppression expired)\n"
            "- **warning** `w1` (no location): Use of eval [bandit]\n",
        )

    def test_render_pass_without_findings(self) -> None:
        caps = GateThresholds()
        text = render_markdown(evaluate_gate([], (), caps, today=TODAY), caps)
        self.assertTrue(text.startswith("# SARIF gate: PASS\n"))
        self.assertNotIn("## Active findings", text)


if __name__ == "__main__":
    unittest.main()
