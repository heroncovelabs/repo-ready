import json
import unittest
from datetime import date

from repo_ready.sarif_gate_l23_d07 import (
    ACTIVE,
    EXPIRED,
    SUPPRESSED,
    BaselineError,
    GateConfig,
    deduplicate,
    evaluate_gate,
    parse_baseline,
    render_markdown,
)
from repo_ready.sarif_normalizer_l23_d07 import SarifError, parse_sarif

TODAY = date(2026, 6, 15)


def result(rule="R1", message="Bad thing", uri="src/app.py", line=10, level="error", **extra):
    item = {
        "ruleId": rule,
        "message": {"text": message},
        "locations": [
            {"physicalLocation": {"artifactLocation": {"uri": uri}, "region": {"startLine": line}}}
        ],
    }
    if level is not None:
        item["level"] = level
    item.update(extra)
    return item


def sarif(*results, tool="toolA", rules=None):
    driver = {"name": tool}
    if rules is not None:
        driver["rules"] = rules
    return {"version": "2.1.0", "runs": [{"tool": {"driver": driver}, "results": list(results)}]}


def suppression(fingerprint, expires="2026-12-31", reason="accepted risk"):
    return {"fingerprint": fingerprint, "reason": reason, "expires": expires}


class TestParseSarif(unittest.TestCase):
    def test_normalizes_result_fields(self) -> None:
        [finding] = parse_sarif(sarif(result(uri="file://./src/app.py")))
        self.assertEqual(finding.tool, "toolA")
        self.assertEqual(finding.rule_id, "R1")
        self.assertEqual(finding.level, "error")
        self.assertEqual(finding.uri, "src/app.py")
        self.assertEqual(finding.start_line, 10)
        self.assertRegex(finding.fingerprint, r"^[0-9a-f]{64}$")

    def test_accepts_json_text(self) -> None:
        self.assertEqual(parse_sarif(json.dumps(sarif(result()))), parse_sarif(sarif(result())))

    def test_level_defaults_to_rule_configuration_then_warning(self) -> None:
        rules = [{"id": "R1", "defaultConfiguration": {"level": "note"}}]
        findings = parse_sarif(sarif(result(level=None), result(rule="R2", level=None), rules=rules))
        self.assertEqual([f.level for f in findings], ["note", "warning"])

    def test_rule_id_from_rule_reference(self) -> None:
        item = result()
        del item["ruleId"]
        item["rule"] = {"id": "R9"}
        [finding] = parse_sarif(sarif(item))
        self.assertEqual(finding.rule_id, "R9")

    def test_result_without_locations(self) -> None:
        item = result()
        del item["locations"]
        [finding] = parse_sarif(sarif(item))
        self.assertEqual((finding.uri, finding.start_line), ("", None))


class TestFingerprint(unittest.TestCase):
    def test_stable_across_tools_and_uri_spelling(self) -> None:
        [a] = parse_sarif(sarif(result(uri="./src/app.py"), tool="toolA"))
        [b] = parse_sarif(sarif(result(uri="src\\app.py", message="Bad   thing"), tool="toolB"))
        self.assertEqual(a.fingerprint, b.fingerprint)

    def test_differs_by_rule_file_message_and_line(self) -> None:
        base = parse_sarif(sarif(result()))[0].fingerprint
        for variant in (result(rule="R2"), result(uri="src/b.py"), result(message="Other"), result(line=11)):
            self.assertNotEqual(parse_sarif(sarif(variant))[0].fingerprint, base)

    def test_snippet_makes_fingerprint_line_insensitive(self) -> None:
        def with_snippet(line):
            item = result(line=line)
            item["locations"][0]["physicalLocation"]["region"]["snippet"] = {"text": "eval(x)"}
            return item

        [a] = parse_sarif(sarif(with_snippet(10)))
        [b] = parse_sarif(sarif(with_snippet(42)))
        self.assertEqual(a.fingerprint, b.fingerprint)


class TestMalformedSarif(unittest.TestCase):
    def assertRejected(self, document) -> None:
        with self.assertRaises(SarifError):
            parse_sarif(document)

    def test_invalid_json(self) -> None:
        self.assertRejected("{not json")

    def test_top_level_not_object(self) -> None:
        self.assertRejected([])

    def test_wrong_or_missing_version(self) -> None:
        doc = sarif(result())
        doc["version"] = "2.0.0"
        self.assertRejected(doc)
        del doc["version"]
        self.assertRejected(doc)

    def test_missing_runs(self) -> None:
        self.assertRejected({"version": "2.1.0"})

    def test_missing_tool_name(self) -> None:
        doc = sarif(result())
        del doc["runs"][0]["tool"]["driver"]["name"]
        self.assertRejected(doc)

    def test_missing_results(self) -> None:
        doc = sarif(result())
        del doc["runs"][0]["results"]
        self.assertRejected(doc)

    def test_missing_rule_id(self) -> None:
        item = result()
        del item["ruleId"]
        self.assertRejected(sarif(item))

    def test_missing_message_text(self) -> None:
        self.assertRejected(sarif(result(message="")))
        item = result()
        del item["message"]
        self.assertRejected(sarif(item))

    def test_invalid_level(self) -> None:
        self.assertRejected(sarif(result(level="critical")))

    def test_invalid_location(self) -> None:
        self.assertRejected(sarif(result(line=0)))
        self.assertRejected(sarif(result(locations="src/app.py")))
        item = result()
        del item["locations"][0]["physicalLocation"]["artifactLocation"]["uri"]
        self.assertRejected(sarif(item))


class TestDeduplicate(unittest.TestCase):
    def test_merges_tools_and_keeps_most_severe_level(self) -> None:
        findings = parse_sarif(sarif(result(level="warning"), tool="beta"))
        findings += parse_sarif(sarif(result(level="error"), tool="alpha"))
        findings += parse_sarif(sarif(result(level="note"), tool="beta"))
        [merged] = deduplicate(findings)
        self.assertEqual(merged.tools, ("alpha", "beta"))
        self.assertEqual(merged.level, "error")

    def test_distinct_findings_are_kept_in_stable_order(self) -> None:
        findings = parse_sarif(sarif(result(rule="R2", level="note"), result(uri="b.py"), result(uri="a.py")))
        merged = deduplicate(findings)
        self.assertEqual([(m.level, m.uri) for m in merged], [("error", "a.py"), ("error", "b.py"), ("note", "src/app.py")])
        self.assertEqual(deduplicate(reversed(findings)), merged)


class TestBaseline(unittest.TestCase):
    def test_rejects_malformed_baselines(self) -> None:
        fp = "a" * 64
        bad = [
            [],
            {},
            {"suppressions": {}},
            {"suppressions": ["x"]},
            {"suppressions": [suppression("not-a-hash")]},
            {"suppressions": [suppression(fp, reason="")]},
            {"suppressions": [suppression(fp, expires=None)]},
            {"suppressions": [suppression(fp, expires="31/12/2026")]},
            {"suppressions": [suppression(fp, expires="2026-02-30")]},
            {"suppressions": [suppression(fp), suppression(fp)]},
        ]
        for baseline in bad:
            with self.subTest(baseline=baseline), self.assertRaises(BaselineError):
                parse_baseline(baseline)

    def test_parses_valid_baseline(self) -> None:
        parsed = parse_baseline({"suppressions": [suppression("b" * 64, expires="2027-01-02")]})
        self.assertEqual(parsed["b" * 64].expires, date(2027, 1, 2))


class TestGate(unittest.TestCase):
    def setUp(self) -> None:
        self.findings = parse_sarif(
            sarif(result(rule="E1"), result(rule="W1", level="warning"), result(rule="N1", level="note"))
        )
        self.error_fp = self.findings[0].fingerprint

    def test_default_config_fails_on_any_error(self) -> None:
        gate = evaluate_gate(self.findings, {"suppressions": []}, GateConfig(), TODAY)
        self.assertFalse(gate.passed)
        self.assertEqual(gate.counts, {"error": 1, "warning": 1, "note": 1})
        self.assertEqual(gate.violations, ("1 error finding(s) exceed the cap of 0",))

    def test_passes_within_caps(self) -> None:
        config = GateConfig(max_error=1, max_warning=1, max_note=1)
        self.assertTrue(evaluate_gate(self.findings, {"suppressions": []}, config, TODAY).passed)

    def test_warning_and_note_caps(self) -> None:
        config = GateConfig(max_error=None, max_warning=0, max_note=0)
        gate = evaluate_gate(self.findings, {"suppressions": []}, config, TODAY)
        self.assertFalse(gate.passed)
        self.assertEqual(len(gate.violations), 2)

    def test_active_suppression_passes_gate(self) -> None:
        baseline = {"suppressions": [suppression(self.error_fp, expires="2026-06-15")]}
        gate = evaluate_gate(self.findings, baseline, GateConfig(), TODAY)
        self.assertTrue(gate.passed)
        self.assertEqual(gate.counts["error"], 0)
        self.assertEqual(gate.findings[0].status, SUPPRESSED)

    def test_expired_suppression_counts_as_active(self) -> None:
        baseline = {"suppressions": [suppression(self.error_fp, expires="2026-06-14")]}
        gate = evaluate_gate(self.findings, baseline, GateConfig(), TODAY)
        self.assertFalse(gate.passed)
        self.assertEqual(gate.counts["error"], 1)
        self.assertEqual([t.status for t in gate.findings], [EXPIRED, ACTIVE, ACTIVE])

    def test_none_level_is_not_gated(self) -> None:
        findings = parse_sarif(sarif(result(level="none")))
        self.assertTrue(evaluate_gate(findings, {"suppressions": []}, GateConfig(max_note=0), TODAY).passed)

    def test_malformed_baseline_fails_closed(self) -> None:
        with self.assertRaises(BaselineError):
            evaluate_gate(self.findings, {"suppressions": [{"fingerprint": self.error_fp}]}, GateConfig(), TODAY)

    def test_rejects_invalid_caps(self) -> None:
        for cap in (-1, 1.5, True):
            with self.subTest(cap=cap), self.assertRaises(ValueError):
                GateConfig(max_warning=cap)


class TestMarkdown(unittest.TestCase):
    def test_renders_deterministic_summary(self) -> None:
        findings = parse_sarif(sarif(result(message="pipe | here"), result(rule="W1", level="warning", line=3)))
        expired = suppression(findings[0].fingerprint, expires="2026-01-01")
        gate = evaluate_gate(findings, {"suppressions": [expired]}, GateConfig(), TODAY)
        self.assertEqual(
            render_markdown(gate),
            "# SARIF gate: FAIL\n"
            "\n"
            "| Level | Unsuppressed |\n"
            "| --- | --- |\n"
            "| error | 1 |\n"
            "| warning | 1 |\n"
            "| note | 0 |\n"
            "\n"
            "## Violations\n"
            "\n"
            "- 1 error finding(s) exceed the cap of 0\n"
            "\n"
            "## Findings\n"
            "\n"
            "| Status | Level | Rule | Location | Tools | Message |\n"
            "| --- | --- | --- | --- | --- | --- |\n"
            "| expired | error | R1 | src/app.py:10 | toolA | pipe \\| here |\n"
            "| active | warning | W1 | src/app.py:3 | toolA | Bad thing |\n",
        )
        reordered = evaluate_gate(list(reversed(findings)), {"suppressions": [expired]}, GateConfig(), TODAY)
        self.assertEqual(render_markdown(reordered), render_markdown(gate))

    def test_renders_empty_pass(self) -> None:
        gate = evaluate_gate([], {"suppressions": []}, GateConfig(), TODAY)
        text = render_markdown(gate)
        self.assertTrue(text.startswith("# SARIF gate: PASS\n"))
        self.assertIn("No findings.", text)
        self.assertNotIn("## Violations", text)


if __name__ == "__main__":
    unittest.main()
