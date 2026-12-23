import copy
import datetime as dt
import json
import unittest

from repo_ready.sarif_gate_l23_c07 import (
    BaselineError,
    GatePolicy,
    evaluate_gate,
    load_baseline,
    merge_findings,
    render_markdown,
)
from repo_ready.sarif_normalizer_l23_c07 import (
    SarifError,
    compute_fingerprint,
    parse_sarif,
)

TODAY = dt.date(2026, 12, 23)


def result(rule="PY001", message="Use of eval", uri="src/app.py", line=10, level="error"):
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


def sarif(*results, tool="bandit", rules=None):
    driver = {"name": tool}
    if rules is not None:
        driver["rules"] = rules
    return {
        "version": "2.1.0",
        "runs": [{"tool": {"driver": driver}, "results": list(results)}],
    }


def suppression(fingerprint, expires="2027-01-31", reason="accepted risk"):
    return {"fingerprint": fingerprint, "reason": reason, "expires": expires}


class TestParseSarif(unittest.TestCase):
    def test_normalizes_result_fields(self) -> None:
        (finding,) = parse_sarif(json.dumps(sarif(result(uri="./src\\app.py", message="Use  of\neval"))))
        self.assertEqual(finding.rule_id, "PY001")
        self.assertEqual(finding.level, "error")
        self.assertEqual(finding.path, "src/app.py")
        self.assertEqual(finding.start_line, 10)
        self.assertEqual(finding.message, "Use of eval")
        self.assertEqual(finding.tools, ("bandit",))

    def test_level_defaults_from_rule_then_warning(self) -> None:
        rules = [{"id": "PY001", "defaultConfiguration": {"level": "note"}}]
        doc = sarif(result(level=None), result(rule="PY002", level=None), rules=rules)
        self.assertEqual([f.level for f in parse_sarif(doc)], ["note", "warning"])

    def test_result_without_locations_is_allowed(self) -> None:
        entry = result()
        del entry["locations"]
        (finding,) = parse_sarif(sarif(entry))
        self.assertEqual((finding.path, finding.start_line), ("", None))

    def test_accepts_bytes(self) -> None:
        self.assertEqual(len(parse_sarif(json.dumps(sarif(result())).encode())), 1)


class TestFingerprint(unittest.TestCase):
    def test_is_stable_sha256(self) -> None:
        first = compute_fingerprint("PY001", "src/app.py", "Use of eval")
        self.assertRegex(first, r"^[0-9a-f]{64}$")
        self.assertEqual(first, compute_fingerprint("PY001", "./src/app.py", " Use of  eval "))

    def test_ignores_tool_line_and_level(self) -> None:
        a = parse_sarif(sarif(result(line=10, level="error"), tool="bandit"))[0]
        b = parse_sarif(sarif(result(line=99, level="note"), tool="semgrep"))[0]
        self.assertEqual(a.fingerprint, b.fingerprint)

    def test_distinguishes_rule_path_and_message(self) -> None:
        base = compute_fingerprint("PY001", "src/app.py", "Use of eval")
        self.assertNotEqual(base, compute_fingerprint("PY002", "src/app.py", "Use of eval"))
        self.assertNotEqual(base, compute_fingerprint("PY001", "src/other.py", "Use of eval"))
        self.assertNotEqual(base, compute_fingerprint("PY001", "src/app.py", "Use of exec"))


class TestMalformedSarif(unittest.TestCase):
    def assert_rejected(self, document) -> None:
        with self.assertRaises(SarifError):
            parse_sarif(document)

    def mutated(self, mutate):
        doc = copy.deepcopy(sarif(result()))
        mutate(doc)
        return doc

    def test_invalid_json(self) -> None:
        self.assert_rejected("{not json")
        self.assert_rejected(b"\xff\xfe")

    def test_non_object_root(self) -> None:
        self.assert_rejected("[]")

    def test_wrong_or_missing_version(self) -> None:
        self.assert_rejected(self.mutated(lambda d: d.update(version="2.0.0")))
        self.assert_rejected(self.mutated(lambda d: d.pop("version")))

    def test_missing_runs(self) -> None:
        self.assert_rejected(self.mutated(lambda d: d.pop("runs")))
        self.assert_rejected(self.mutated(lambda d: d.update(runs={})))

    def test_missing_tool_driver_name(self) -> None:
        self.assert_rejected(self.mutated(lambda d: d["runs"][0].pop("tool")))
        self.assert_rejected(self.mutated(lambda d: d["runs"][0]["tool"].pop("driver")))
        self.assert_rejected(self.mutated(lambda d: d["runs"][0]["tool"]["driver"].update(name="")))

    def test_missing_results(self) -> None:
        self.assert_rejected(self.mutated(lambda d: d["runs"][0].pop("results")))

    def test_missing_rule_id(self) -> None:
        self.assert_rejected(self.mutated(lambda d: d["runs"][0]["results"][0].pop("ruleId")))

    def test_missing_message_text(self) -> None:
        self.assert_rejected(self.mutated(lambda d: d["runs"][0]["results"][0].pop("message")))
        self.assert_rejected(self.mutated(lambda d: d["runs"][0]["results"][0].update(message={})))

    def test_invalid_level(self) -> None:
        self.assert_rejected(self.mutated(lambda d: d["runs"][0]["results"][0].update(level="fatal")))

    def test_malformed_location(self) -> None:
        def drop_uri(d):
            d["runs"][0]["results"][0]["locations"][0]["physicalLocation"]["artifactLocation"].pop("uri")

        def bad_line(d):
            d["runs"][0]["results"][0]["locations"][0]["physicalLocation"]["region"]["startLine"] = 0

        self.assert_rejected(self.mutated(drop_uri))
        self.assert_rejected(self.mutated(bad_line))
        self.assert_rejected(self.mutated(lambda d: d["runs"][0]["results"][0].update(locations="x")))

    def test_non_object_result(self) -> None:
        self.assert_rejected(self.mutated(lambda d: d["runs"][0]["results"].append("oops")))


class TestMergeFindings(unittest.TestCase):
    def test_deduplicates_across_tools(self) -> None:
        bandit = parse_sarif(sarif(result(line=12, level="warning"), tool="bandit"))
        semgrep = parse_sarif(sarif(result(line=10, level="error"), result(rule="PY009"), tool="semgrep"))
        merged = merge_findings(bandit, semgrep)
        self.assertEqual(len(merged), 2)
        combined = next(f for f in merged if f.rule_id == "PY001")
        self.assertEqual(combined.tools, ("bandit", "semgrep"))
        self.assertEqual(combined.level, "error")
        self.assertEqual(combined.start_line, 10)

    def test_deduplicates_within_one_tool(self) -> None:
        findings = parse_sarif(sarif(result(line=1), result(line=2)))
        self.assertEqual(len(merge_findings(findings)), 1)

    def test_order_is_independent_of_input_order(self) -> None:
        a = parse_sarif(sarif(result(rule="A", level="note"), tool="t1"))
        b = parse_sarif(sarif(result(rule="B", level="error"), result(), tool="t2"))
        self.assertEqual(merge_findings(a, b), merge_findings(b, a))


class TestBaseline(unittest.TestCase):
    def test_loads_valid_baseline(self) -> None:
        fp = "a" * 64
        (entry,) = load_baseline({"suppressions": [suppression(fp)]})
        self.assertEqual((entry.fingerprint, entry.expires), (fp, dt.date(2027, 1, 31)))

    def test_rejects_malformed_baselines(self) -> None:
        cases = [
            [],
            {},
            {"suppressions": {}},
            {"suppressions": ["x"]},
            {"suppressions": [suppression("not-a-hash")]},
            {"suppressions": [suppression("a" * 64, reason=" ")]},
            {"suppressions": [suppression("a" * 64, expires="31/01/2027")]},
            {"suppressions": [suppression("a" * 64, expires=None)]},
            {"suppressions": [suppression("a" * 64), suppression("a" * 64)]},
        ]
        for case in cases:
            with self.subTest(case=case), self.assertRaises(BaselineError):
                load_baseline(case)


class TestEvaluateGate(unittest.TestCase):
    def setUp(self) -> None:
        self.findings = merge_findings(
            parse_sarif(
                sarif(
                    result(rule="E1", level="error"),
                    result(rule="W1", level="warning"),
                    result(rule="W2", level="warning"),
                    result(rule="N1", level="note"),
                )
            )
        )
        self.fp = {f.rule_id: f.fingerprint for f in self.findings}

    def test_active_suppression_hides_finding(self) -> None:
        baseline = load_baseline({"suppressions": [suppression(self.fp["E1"])]})
        outcome = evaluate_gate(self.findings, baseline, GatePolicy(), TODAY)
        self.assertTrue(outcome.passed)
        self.assertEqual([f.rule_id for f in outcome.suppressed], ["E1"])
        self.assertEqual(outcome.counts, {"error": 0, "warning": 2, "note": 1})

    def test_suppression_expiring_today_still_applies(self) -> None:
        baseline = load_baseline({"suppressions": [suppression(self.fp["E1"], expires="2026-12-23")]})
        self.assertTrue(evaluate_gate(self.findings, baseline, GatePolicy(), TODAY).passed)

    def test_expired_suppression_fails_gate(self) -> None:
        baseline = load_baseline({"suppressions": [suppression(self.fp["E1"], expires="2026-12-22")]})
        outcome = evaluate_gate(self.findings, baseline, GatePolicy(), TODAY)
        self.assertFalse(outcome.passed)
        self.assertEqual([f.rule_id for f in outcome.expired], ["E1"])
        self.assertIn("E1", [f.rule_id for f in outcome.active])
        self.assertEqual(outcome.suppressed, ())
        self.assertEqual(outcome.counts["error"], 1)

    def test_default_policy_fails_on_any_error(self) -> None:
        outcome = evaluate_gate(self.findings, [], GatePolicy(), TODAY)
        self.assertFalse(outcome.passed)
        self.assertEqual(outcome.violations, ("1 active error finding(s) exceed cap of 0",))

    def test_thresholds_at_and_above_cap(self) -> None:
        at_cap = GatePolicy(max_errors=1, max_warnings=2, max_notes=1)
        self.assertTrue(evaluate_gate(self.findings, [], at_cap, TODAY).passed)
        over = GatePolicy(max_errors=1, max_warnings=1, max_notes=0)
        outcome = evaluate_gate(self.findings, [], over, TODAY)
        self.assertFalse(outcome.passed)
        self.assertEqual(len(outcome.violations), 2)

    def test_unlimited_caps(self) -> None:
        policy = GatePolicy(max_errors=None, max_warnings=None, max_notes=None)
        self.assertTrue(evaluate_gate(self.findings, [], policy, TODAY).passed)

    def test_invalid_policy(self) -> None:
        for kwargs in ({"max_errors": -1}, {"max_warnings": True}, {"max_notes": "1"}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                GatePolicy(**kwargs)


class TestRenderMarkdown(unittest.TestCase):
    def test_renders_deterministic_summary(self) -> None:
        findings = merge_findings(
            parse_sarif(sarif(result(rule="E1", message="a | b"), tool="bandit")),
            parse_sarif(sarif(result(rule="E1", message="a | b"), result(rule="N1", level="note"), tool="semgrep")),
        )
        e1 = next(f for f in findings if f.rule_id == "E1")
        baseline = load_baseline({"suppressions": [suppression(e1.fingerprint, expires="2026-01-01")]})
        outcome = evaluate_gate(findings, baseline, GatePolicy(), TODAY)
        expected = "\n".join(
            [
                "# SARIF gate: FAIL",
                "",
                "| Level | Active |",
                "| --- | --- |",
                "| error | 1 |",
                "| warning | 0 |",
                "| note | 1 |",
                "",
                "Suppressed: 0; expired suppressions: 1",
                "",
                "## Violations",
                "",
                "- 1 active error finding(s) exceed cap of 0",
                "",
                "## Active findings",
                "",
                "| Level | Rule | Location | Tools | Message |",
                "| --- | --- | --- | --- | --- |",
                "| error | E1 | src/app.py:10 | bandit, semgrep | a \\| b (suppression expired) |",
                "| note | N1 | src/app.py:10 | semgrep | Use of eval |",
                "",
            ]
        )
        self.assertEqual(render_markdown(outcome), expected)
        self.assertEqual(render_markdown(evaluate_gate(list(reversed(findings)), baseline, GatePolicy(), TODAY)), expected)

    def test_clean_pass_has_no_findings_section(self) -> None:
        text = render_markdown(evaluate_gate([], [], GatePolicy(), TODAY))
        self.assertTrue(text.startswith("# SARIF gate: PASS\n"))
        self.assertNotIn("## Active findings", text)


if __name__ == "__main__":
    unittest.main()
