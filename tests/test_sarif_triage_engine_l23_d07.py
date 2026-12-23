import copy
import datetime as dt
import json
import unittest

from repo_ready.sarif_gate_l23_d07 import (
    BaselineError,
    GateConfig,
    apply_baseline,
    evaluate_gate,
    merge_findings,
    parse_baseline,
    render_markdown,
)
from repo_ready.sarif_normalizer_l23_d07 import (
    SarifError,
    fingerprint,
    load_sarif,
    normalize_log,
)

TODAY = dt.date(2026, 6, 1)


def result(rule="R1", level="error", message="bad thing", uri="src/a.py", line=3):
    entry = {"ruleId": rule, "message": {"text": message}, "level": level}
    if uri is not None:
        entry["locations"] = [
            {"physicalLocation": {"artifactLocation": {"uri": uri}, "region": {"startLine": line}}}
        ]
    return entry


def log(tool="ToolA", *results):
    return {
        "version": "2.1.0",
        "runs": [{"tool": {"driver": {"name": tool}}, "results": list(results)}],
    }


def baseline(*entries):
    return {"suppressions": list(entries)}


def suppression(fp, expires="2026-12-31", reason="accepted risk"):
    return {"fingerprint": fp, "reason": reason, "expires": expires}


class TestNormalizer(unittest.TestCase):
    def test_normalizes_result_fields(self) -> None:
        [finding] = normalize_log(log("ToolA", result(uri="./src\\a.py")))
        self.assertEqual(finding.rule_id, "R1")
        self.assertEqual(finding.level, "error")
        self.assertEqual(finding.message, "bad thing")
        self.assertEqual(finding.uri, "src/a.py")
        self.assertEqual(finding.start_line, 3)
        self.assertEqual(finding.tools, ("ToolA",))
        self.assertRegex(finding.fingerprint, r"^[0-9a-f]{64}$")

    def test_load_sarif_parses_json_text(self) -> None:
        findings = load_sarif(json.dumps(log("ToolA", result(), result(rule="R2"))))
        self.assertEqual([f.rule_id for f in findings], ["R1", "R2"])

    def test_missing_level_defaults_to_warning(self) -> None:
        entry = result()
        del entry["level"]
        [finding] = normalize_log(log("ToolA", entry))
        self.assertEqual(finding.level, "warning")

    def test_rule_id_from_rule_reference(self) -> None:
        entry = result()
        del entry["ruleId"]
        entry["rule"] = {"id": "R9"}
        [finding] = normalize_log(log("ToolA", entry))
        self.assertEqual(finding.rule_id, "R9")

    def test_result_without_location(self) -> None:
        [finding] = normalize_log(log("ToolA", result(uri=None)))
        self.assertEqual((finding.uri, finding.start_line), ("", 0))

    def test_fingerprint_is_stable_and_tool_independent(self) -> None:
        [a] = normalize_log(log("ToolA", result(message="bad  thing")))
        [b] = normalize_log(log("ToolB", result(uri="file://src/a.py")))
        self.assertEqual(a.fingerprint, b.fingerprint)
        self.assertEqual(a.fingerprint, fingerprint("R1", "src/a.py", 3, "bad thing"))

    def test_fingerprint_distinguishes_content(self) -> None:
        base = fingerprint("R1", "src/a.py", 3, "bad thing")
        self.assertNotEqual(base, fingerprint("R2", "src/a.py", 3, "bad thing"))
        self.assertNotEqual(base, fingerprint("R1", "src/b.py", 3, "bad thing"))
        self.assertNotEqual(base, fingerprint("R1", "src/a.py", 4, "bad thing"))
        self.assertNotEqual(base, fingerprint("R1", "src/a.py", 3, "other"))


class TestMalformedSarif(unittest.TestCase):
    def assert_rejected(self, document) -> None:
        with self.assertRaises(SarifError):
            normalize_log(document)

    def test_invalid_json(self) -> None:
        with self.assertRaises(SarifError):
            load_sarif("{not json")

    def test_non_object_log(self) -> None:
        self.assert_rejected([])

    def test_wrong_or_missing_version(self) -> None:
        document = log("ToolA", result())
        document["version"] = "2.0.0"
        self.assert_rejected(document)
        del document["version"]
        self.assert_rejected(document)

    def test_missing_runs(self) -> None:
        self.assert_rejected({"version": "2.1.0"})
        self.assert_rejected({"version": "2.1.0", "runs": {}})

    def test_run_must_be_object(self) -> None:
        self.assert_rejected({"version": "2.1.0", "runs": ["x"]})

    def test_missing_tool_driver_name(self) -> None:
        document = log("ToolA", result())
        del document["runs"][0]["tool"]["driver"]["name"]
        self.assert_rejected(document)
        document["runs"][0]["tool"] = "ToolA"
        self.assert_rejected(document)

    def test_missing_results(self) -> None:
        document = log("ToolA")
        del document["runs"][0]["results"]
        self.assert_rejected(document)

    def test_missing_result_fields(self) -> None:
        for field in ("ruleId", "message"):
            entry = result()
            del entry[field]
            with self.subTest(field=field):
                self.assert_rejected(log("ToolA", entry))
        entry = result()
        entry["message"] = {"markdown": "only markdown"}
        self.assert_rejected(log("ToolA", entry))

    def test_result_must_be_object(self) -> None:
        self.assert_rejected(log("ToolA", "oops"))

    def test_unknown_level(self) -> None:
        self.assert_rejected(log("ToolA", result(level="critical")))

    def test_bad_location_values(self) -> None:
        bad_line = result()
        bad_line["locations"][0]["physicalLocation"]["region"]["startLine"] = 0
        self.assert_rejected(log("ToolA", bad_line))
        bad_uri = result()
        bad_uri["locations"][0]["physicalLocation"]["artifactLocation"]["uri"] = 7
        self.assert_rejected(log("ToolA", bad_uri))
        self.assert_rejected(log("ToolA", dict(result(), locations="src/a.py")))


class TestDeduplication(unittest.TestCase):
    def test_merges_same_finding_from_multiple_tools(self) -> None:
        a = normalize_log(log("ToolB", result(level="warning")))
        b = normalize_log(log("ToolA", result(level="error"), result(rule="R2")))
        merged = merge_findings(a, b)
        self.assertEqual(len(merged), 2)
        r1 = next(f for f in merged if f.rule_id == "R1")
        self.assertEqual(r1.tools, ("ToolA", "ToolB"))
        self.assertEqual(r1.level, "error")

    def test_merge_is_order_independent(self) -> None:
        a = normalize_log(log("ToolA", result(), result(rule="R2", level="note")))
        b = normalize_log(log("ToolB", result(uri="src/b.py", level="warning")))
        self.assertEqual(merge_findings(a, b), merge_findings(b, a))

    def test_distinct_findings_are_kept(self) -> None:
        findings = normalize_log(log("ToolA", result(line=1), result(line=2)))
        self.assertEqual(len(merge_findings(findings)), 2)


class TestBaseline(unittest.TestCase):
    def setUp(self) -> None:
        self.findings = normalize_log(log("ToolA", result(), result(rule="R2")))
        self.fp1 = self.findings[0].fingerprint

    def test_active_suppression_hides_finding(self) -> None:
        sups = parse_baseline(baseline(suppression(self.fp1, expires="2026-06-01")))
        active, suppressed, expired = apply_baseline(self.findings, sups, TODAY)
        self.assertEqual([f.rule_id for f in active], ["R2"])
        self.assertEqual([f.rule_id for f in suppressed], ["R1"])
        self.assertEqual(expired, [])

    def test_expired_suppression_makes_finding_active(self) -> None:
        sups = parse_baseline(baseline(suppression(self.fp1, expires="2026-05-31")))
        active, suppressed, expired = apply_baseline(self.findings, sups, TODAY)
        self.assertEqual([f.rule_id for f in active], ["R1", "R2"])
        self.assertEqual(suppressed, [])
        self.assertEqual([f.rule_id for f in expired], ["R1"])

    def test_invalid_baselines_are_rejected(self) -> None:
        valid = suppression(self.fp1)
        cases = {
            "not object": [],
            "no suppressions": {},
            "entry not object": baseline("x"),
            "bad fingerprint": baseline(dict(valid, fingerprint="abc")),
            "missing reason": baseline(dict(valid, reason="")),
            "missing expires": baseline({"fingerprint": self.fp1, "reason": "r"}),
            "bad expires": baseline(dict(valid, expires="31/12/2026")),
            "duplicate": baseline(valid, copy.deepcopy(valid)),
        }
        for name, document in cases.items():
            with self.subTest(name), self.assertRaises(BaselineError):
                parse_baseline(document)


class TestGate(unittest.TestCase):
    def setUp(self) -> None:
        self.findings = normalize_log(
            log(
                "ToolA",
                result(rule="E1", level="error"),
                result(rule="W1", level="warning"),
                result(rule="W2", level="warning"),
                result(rule="N1", level="note"),
                result(rule="X1", level="none"),
            )
        )
        self.error_fp = self.findings[0].fingerprint

    def test_default_config_fails_on_any_error(self) -> None:
        gate = evaluate_gate(self.findings, [], GateConfig(), TODAY)
        self.assertFalse(gate.passed)
        self.assertEqual(gate.counts, {"error": 1, "warning": 2, "note": 1})
        self.assertEqual(gate.violations, ("error: 1 > 0",))

    def test_passes_when_counts_at_caps(self) -> None:
        config = GateConfig(max_error=1, max_warning=2, max_note=1)
        self.assertTrue(evaluate_gate(self.findings, [], config, TODAY).passed)

    def test_fails_when_any_cap_exceeded(self) -> None:
        config = GateConfig(max_error=1, max_warning=1, max_note=0)
        gate = evaluate_gate(self.findings, [], config, TODAY)
        self.assertFalse(gate.passed)
        self.assertEqual(gate.violations, ("warning: 2 > 1", "note: 1 > 0"))

    def test_active_suppression_lets_gate_pass(self) -> None:
        sups = parse_baseline(baseline(suppression(self.error_fp)))
        gate = evaluate_gate(self.findings, sups, GateConfig(), TODAY)
        self.assertTrue(gate.passed)
        self.assertEqual(len(gate.suppressed), 1)

    def test_expired_suppression_fails_gate(self) -> None:
        sups = parse_baseline(baseline(suppression(self.error_fp, expires="2026-01-01")))
        gate = evaluate_gate(self.findings, sups, GateConfig(), TODAY)
        self.assertFalse(gate.passed)
        self.assertEqual([f.rule_id for f in gate.expired], ["E1"])

    def test_duplicates_count_once(self) -> None:
        twice = self.findings + normalize_log(log("ToolB", result(rule="E1", level="error")))
        gate = evaluate_gate(twice, [], GateConfig(max_error=1), TODAY)
        self.assertTrue(gate.passed)

    def test_rejects_invalid_caps(self) -> None:
        for config in (GateConfig(max_error=-1), GateConfig(max_note=True)):
            with self.subTest(config=config), self.assertRaises(ValueError):
                evaluate_gate(self.findings, [], config, TODAY)


class TestMarkdown(unittest.TestCase):
    def test_render_is_deterministic_and_complete(self) -> None:
        findings = normalize_log(
            log("ToolA", result(rule="E1", message="a | b"), result(rule="W1", level="warning"))
        )
        sups = parse_baseline(baseline(suppression(findings[1].fingerprint, expires="2026-01-01")))
        config = GateConfig(max_warning=5)
        gate = evaluate_gate(findings, sups, config, TODAY)
        reversed_gate = evaluate_gate(list(reversed(findings)), sups, config, TODAY)
        text = render_markdown(gate, config)
        self.assertEqual(text, render_markdown(reversed_gate, config))
        self.assertEqual(
            text,
            "# SARIF gate: FAIL\n"
            "\n"
            "| Level | Active | Cap |\n"
            "| --- | ---: | ---: |\n"
            "| error | 1 | 0 |\n"
            "| warning | 1 | 5 |\n"
            "| note | 0 | unlimited |\n"
            "\n"
            "Suppressed: 0; expired suppressions: 1\n"
            "\n"
            "## Violations\n"
            "\n"
            "- error: 1 > 0\n"
            "\n"
            "## Active findings\n"
            "\n"
            "- **error** `E1` src/a.py:3 [ToolA]: a \\| b\n"
            "- **warning** `W1` src/a.py:3 [ToolA]: bad thing (suppression expired)\n",
        )

    def test_render_pass_without_findings(self) -> None:
        config = GateConfig()
        gate = evaluate_gate([], [], config, TODAY)
        self.assertTrue(render_markdown(gate, config).startswith("# SARIF gate: PASS\n"))
        self.assertNotIn("## Active findings", render_markdown(gate, config))


if __name__ == "__main__":
    unittest.main()
