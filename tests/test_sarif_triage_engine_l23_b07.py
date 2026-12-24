import copy
import datetime as dt
import json
import unittest

from repo_ready.sarif_gate_l23_b07 import (
    GateThresholds,
    deduplicate,
    evaluate_gate,
    parse_baseline,
    render_markdown,
)
from repo_ready.sarif_normalizer_l23_b07 import SarifError, fingerprint, parse_sarif

TODAY = dt.date(2026, 6, 1)


def _result(rule="R1", text="Bad thing", level="error", uri="src/app.py", line=10):
    result = {
        "ruleId": rule,
        "message": {"text": text},
        "locations": [
            {"physicalLocation": {"artifactLocation": {"uri": uri}, "region": {"startLine": line}}}
        ],
    }
    if level is not None:
        result["level"] = level
    return result


def _sarif(tool="toolA", results=None):
    return {
        "version": "2.1.0",
        "runs": [{"tool": {"driver": {"name": tool}}, "results": results or []}],
    }


def _baseline(*entries):
    return {"suppressions": list(entries)}


class TestParseSarif(unittest.TestCase):
    def test_normalizes_result_fields(self):
        doc = _sarif(results=[_result(uri="./src\\app.py", text="  Bad   thing ")])
        [finding] = parse_sarif(json.dumps(doc))
        self.assertEqual(finding.rule_id, "R1")
        self.assertEqual(finding.level, "error")
        self.assertEqual(finding.path, "src/app.py")
        self.assertEqual(finding.start_line, 10)
        self.assertEqual(finding.message, "Bad   thing")
        self.assertEqual(finding.tools, ("toolA",))

    def test_level_defaults_to_warning(self):
        [finding] = parse_sarif(_sarif(results=[_result(level=None)]))
        self.assertEqual(finding.level, "warning")

    def test_rule_id_from_rule_reference(self):
        result = _result()
        del result["ruleId"]
        result["rule"] = {"id": "R9"}
        [finding] = parse_sarif(_sarif(results=[result]))
        self.assertEqual(finding.rule_id, "R9")

    def test_result_without_locations(self):
        result = _result()
        del result["locations"]
        [finding] = parse_sarif(_sarif(results=[result]))
        self.assertEqual((finding.path, finding.start_line), ("", None))

    def test_fingerprint_is_stable_and_content_based(self):
        a = parse_sarif(_sarif(tool="toolA", results=[_result(text="Bad  thing")]))[0]
        b = parse_sarif(_sarif(tool="toolB", results=[_result(text="Bad thing")]))[0]
        self.assertEqual(a.fingerprint, b.fingerprint)
        self.assertEqual(a.fingerprint, fingerprint("R1", "src/app.py", 10, "Bad thing"))
        self.assertRegex(a.fingerprint, r"^[0-9a-f]{64}$")
        other = parse_sarif(_sarif(results=[_result(line=11)]))[0]
        self.assertNotEqual(a.fingerprint, other.fingerprint)

    def test_empty_results_are_valid(self):
        self.assertEqual(parse_sarif(_sarif()), [])


class TestMalformedSarif(unittest.TestCase):
    def assertRejected(self, document):
        with self.assertRaises(SarifError):
            parse_sarif(document)

    def test_invalid_json(self):
        self.assertRejected("{not json")

    def test_non_object_root(self):
        self.assertRejected("[]")

    def test_wrong_or_missing_version(self):
        doc = _sarif()
        doc["version"] = "2.0.0"
        self.assertRejected(doc)
        del doc["version"]
        self.assertRejected(doc)

    def test_missing_runs(self):
        self.assertRejected({"version": "2.1.0"})
        self.assertRejected({"version": "2.1.0", "runs": {}})

    def test_missing_tool_driver_name(self):
        for tool in (None, {}, {"driver": {}}, {"driver": {"name": " "}}):
            doc = _sarif(results=[_result()])
            doc["runs"][0]["tool"] = tool
            with self.subTest(tool=tool):
                self.assertRejected(doc)

    def test_missing_results(self):
        doc = _sarif()
        del doc["runs"][0]["results"]
        self.assertRejected(doc)

    def test_missing_rule_id(self):
        result = _result()
        del result["ruleId"]
        self.assertRejected(_sarif(results=[result]))

    def test_missing_message_text(self):
        for message in (None, {}, {"text": ""}, "plain"):
            result = _result()
            result["message"] = message
            with self.subTest(message=message):
                self.assertRejected(_sarif(results=[result]))

    def test_unknown_level(self):
        self.assertRejected(_sarif(results=[_result(level="critical")]))

    def test_bad_location(self):
        for line in (0, "10", True):
            with self.subTest(line=line):
                self.assertRejected(_sarif(results=[_result(line=line)]))
        result = _result()
        result["locations"] = ["src/app.py"]
        self.assertRejected(_sarif(results=[result]))

    def test_non_object_result(self):
        doc = _sarif()
        doc["runs"][0]["results"] = ["oops"]
        self.assertRejected(doc)


class TestDeduplicate(unittest.TestCase):
    def test_merges_across_tools_keeping_highest_level(self):
        findings = parse_sarif(_sarif(tool="toolB", results=[_result(level="warning")]))
        findings += parse_sarif(_sarif(tool="toolA", results=[_result(level="error")]))
        [merged] = deduplicate(findings)
        self.assertEqual(merged.level, "error")
        self.assertEqual(merged.tools, ("toolA", "toolB"))

    def test_distinct_findings_kept_in_stable_order(self):
        results = [
            _result(rule="R2", level="note", uri="b.py"),
            _result(rule="R1", level="error", uri="z.py"),
            _result(rule="R3", level="error", uri="a.py"),
        ]
        merged = deduplicate(parse_sarif(_sarif(results=results)))
        self.assertEqual([f.rule_id for f in merged], ["R3", "R1", "R2"])
        self.assertEqual(merged, deduplicate(reversed(parse_sarif(_sarif(results=results)))))

    def test_duplicate_within_one_run(self):
        merged = deduplicate(parse_sarif(_sarif(results=[_result(), _result()])))
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0].tools, ("toolA",))


class TestBaseline(unittest.TestCase):
    def setUp(self):
        self.fp = fingerprint("R1", "src/app.py", 10, "Bad thing")

    def test_parses_valid_baseline(self):
        suppressions = parse_baseline(
            _baseline({"fingerprint": self.fp, "reason": "accepted", "expires": "2026-12-31"})
        )
        self.assertEqual(suppressions[self.fp].expires, dt.date(2026, 12, 31))

    def test_rejects_malformed_baselines(self):
        good = {"fingerprint": self.fp, "reason": "accepted", "expires": "2026-12-31"}
        bad_entries = [
            {**good, "fingerprint": "abc"},
            {**good, "reason": ""},
            {**good, "expires": "31/12/2026"},
            {**good, "expires": None},
            "not-an-object",
        ]
        for entry in bad_entries:
            with self.subTest(entry=entry), self.assertRaises(SarifError):
                parse_baseline(_baseline(entry))
        with self.assertRaises(SarifError):
            parse_baseline(_baseline(good, copy.deepcopy(good)))
        with self.assertRaises(SarifError):
            parse_baseline({})


class TestGate(unittest.TestCase):
    def setUp(self):
        self.findings = parse_sarif(
            _sarif(
                results=[
                    _result(rule="E1", level="error"),
                    _result(rule="W1", level="warning"),
                    _result(rule="W2", level="warning", line=20),
                    _result(rule="N1", level="note"),
                ]
            )
        )
        self.error_fp = self.findings[0].fingerprint

    def _suppress(self, expires):
        return parse_baseline(
            _baseline({"fingerprint": self.error_fp, "reason": "legacy", "expires": expires})
        )

    def test_default_thresholds_fail_on_any_error(self):
        result = evaluate_gate(self.findings, {}, GateThresholds(), TODAY)
        self.assertFalse(result.passed)
        self.assertEqual(result.counts["error"], 1)
        self.assertEqual(len(result.violations), 1)

    def test_active_suppression_passes_gate(self):
        result = evaluate_gate(self.findings, self._suppress("2026-06-30"), GateThresholds(), TODAY)
        self.assertTrue(result.passed)
        self.assertEqual([f.rule_id for f in result.suppressed], ["E1"])
        self.assertEqual(result.expired, ())
        self.assertEqual(result.counts["error"], 0)

    def test_suppression_valid_through_expiry_day(self):
        result = evaluate_gate(self.findings, self._suppress("2026-06-01"), GateThresholds(), TODAY)
        self.assertTrue(result.passed)

    def test_expired_suppression_fails_gate_as_active(self):
        result = evaluate_gate(self.findings, self._suppress("2026-05-31"), GateThresholds(), TODAY)
        self.assertFalse(result.passed)
        self.assertEqual([f.rule_id for f in result.expired], ["E1"])
        self.assertIn("E1", [f.rule_id for f in result.active])
        self.assertEqual(result.suppressed, ())

    def test_warning_and_note_caps(self):
        at_cap = GateThresholds(error=1, warning=2, note=1)
        self.assertTrue(evaluate_gate(self.findings, {}, at_cap, TODAY).passed)
        over_cap = GateThresholds(error=1, warning=1, note=0)
        result = evaluate_gate(self.findings, {}, over_cap, TODAY)
        self.assertFalse(result.passed)
        self.assertEqual(
            result.violations,
            (
                "warning: 2 active finding(s) exceed cap of 1",
                "note: 1 active finding(s) exceed cap of 0",
            ),
        )

    def test_unlimited_caps(self):
        thresholds = GateThresholds(error=None, warning=None, note=None)
        self.assertTrue(evaluate_gate(self.findings, {}, thresholds, TODAY).passed)

    def test_invalid_thresholds_rejected(self):
        for kwargs in ({"error": -1}, {"warning": "3"}, {"note": True}):
            with self.subTest(kwargs=kwargs), self.assertRaises(SarifError):
                GateThresholds(**kwargs)

    def test_gate_deduplicates_multi_tool_findings(self):
        duplicate = parse_sarif(_sarif(tool="toolB", results=[_result(rule="E1", level="error")]))
        result = evaluate_gate(self.findings + duplicate, {}, GateThresholds(error=1), TODAY)
        self.assertTrue(result.passed)
        self.assertEqual(result.counts["error"], 1)


class TestRenderMarkdown(unittest.TestCase):
    def test_deterministic_summary(self):
        findings = parse_sarif(_sarif(results=[_result(text="a | b"), _result(rule="N1", level="note")]))
        result = evaluate_gate(findings, {}, GateThresholds(), TODAY)
        expected = (
            "# SARIF gate: FAIL\n"
            "\n"
            "| Level | Active |\n"
            "| --- | ---: |\n"
            "| error | 1 |\n"
            "| warning | 0 |\n"
            "| note | 1 |\n"
            "| none | 0 |\n"
            "\n"
            "Suppressed: 0\n"
            "Expired suppressions: 0\n"
            "\n"
            "## Violations\n"
            "\n"
            "- error: 1 active finding(s) exceed cap of 0\n"
            "\n"
            "## Active findings\n"
            "\n"
            "| Level | Rule | Location | Tools | Message |\n"
            "| --- | --- | --- | --- | --- |\n"
            "| error | R1 | src/app.py:10 | toolA | a \\| b |\n"
            "| note | N1 | src/app.py:10 | toolA | Bad thing |\n"
        )
        self.assertEqual(render_markdown(result), expected)
        reordered = evaluate_gate(list(reversed(findings)), {}, GateThresholds(), TODAY)
        self.assertEqual(render_markdown(reordered), expected)

    def test_passing_summary_omits_sections(self):
        result = evaluate_gate([], {}, GateThresholds(), TODAY)
        markdown = render_markdown(result)
        self.assertTrue(markdown.startswith("# SARIF gate: PASS\n"))
        self.assertNotIn("## Violations", markdown)
        self.assertNotIn("## Active findings", markdown)


if __name__ == "__main__":
    unittest.main()
