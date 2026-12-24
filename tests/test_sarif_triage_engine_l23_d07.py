import json
import unittest
from datetime import date

from repo_ready.sarif_gate_l23_d07 import (
    BaselineError,
    GateThresholds,
    apply_baseline,
    evaluate_gate,
    merge_findings,
    parse_baseline,
    render_markdown,
    run_gate,
)
from repo_ready.sarif_normalizer_l23_d07 import SarifError, fingerprint, parse_sarif

TODAY = date(2026, 12, 24)


def result(rule="R1", message="Bad thing", uri="src/app.py", line=3, level="error"):
    item = {
        "ruleId": rule,
        "message": {"text": message},
        "locations": [
            {"physicalLocation": {"artifactLocation": {"uri": uri}, "region": {"startLine": line}}}
        ],
    }
    if level is not None:
        item["level"] = level
    return item


def sarif(*runs):
    return {"version": "2.1.0", "runs": list(runs)}


def run(tool, *results, rules=None):
    driver = {"name": tool}
    if rules is not None:
        driver["rules"] = rules
    return {"tool": {"driver": driver}, "results": list(results)}


def baseline(*entries):
    return {"version": 1, "suppressions": list(entries)}


def suppression(fp, expires="2027-01-31", reason="accepted risk"):
    return {"fingerprint": fp, "expires": expires, "reason": reason}


class TestParseSarif(unittest.TestCase):
    def test_normalizes_result(self) -> None:
        text = json.dumps(sarif(run("tool-a", result(uri="./src\\app.py"))))
        (finding,) = parse_sarif(text)
        self.assertEqual(finding.tool, "tool-a")
        self.assertEqual(finding.rule_id, "R1")
        self.assertEqual(finding.level, "error")
        self.assertEqual(finding.path, "src/app.py")
        self.assertEqual(finding.start_line, 3)
        self.assertRegex(finding.fingerprint, r"^[0-9a-f]{64}$")

    def test_level_defaults(self) -> None:
        rules = [{"id": "R2", "defaultConfiguration": {"level": "note"}}]
        log = sarif(
            run(
                "tool-a",
                result(rule="R1", level=None),
                result(rule="R2", level=None),
                dict(result(rule="R3", level=None), kind="pass"),
                rules=rules,
            )
        )
        self.assertEqual([f.level for f in parse_sarif(log)], ["warning", "note", "none"])

    def test_rule_object_and_missing_location(self) -> None:
        log = sarif(run("tool-a", {"rule": {"id": "R9"}, "message": {"text": "m"}}))
        (finding,) = parse_sarif(log)
        self.assertEqual((finding.rule_id, finding.path, finding.start_line), ("R9", "", None))

    def test_fingerprint_is_stable_across_tools_lines_and_whitespace(self) -> None:
        log = sarif(
            run("tool-a", result(line=3, level="warning")),
            run("tool-b", result(message="Bad   thing", line=40, uri="./src/app.py")),
        )
        first, second = parse_sarif(log)
        self.assertEqual(first.fingerprint, second.fingerprint)
        self.assertEqual(first.fingerprint, fingerprint("R1", "src/app.py", "Bad thing"))

    def test_fingerprint_distinguishes_rule_path_and_message(self) -> None:
        base = fingerprint("R1", "a.py", "m")
        self.assertNotEqual(base, fingerprint("R2", "a.py", "m"))
        self.assertNotEqual(base, fingerprint("R1", "b.py", "m"))
        self.assertNotEqual(base, fingerprint("R1", "a.py", "n"))

    def test_empty_runs_is_valid(self) -> None:
        self.assertEqual(parse_sarif(sarif()), [])


class TestMalformedSarif(unittest.TestCase):
    def assert_rejected(self, document) -> None:
        with self.assertRaises(SarifError):
            parse_sarif(document)

    def test_invalid_json(self) -> None:
        self.assert_rejected("{not json")
        self.assert_rejected(b"\xff\xfe")

    def test_top_level_structure(self) -> None:
        self.assert_rejected("[]")
        self.assert_rejected({"runs": []})
        self.assert_rejected({"version": "2.0.0", "runs": []})
        self.assert_rejected({"version": "2.1.0"})
        self.assert_rejected({"version": "2.1.0", "runs": {}})

    def test_missing_run_fields(self) -> None:
        self.assert_rejected(sarif("not a run"))
        self.assert_rejected(sarif({"results": []}))
        self.assert_rejected(sarif({"tool": {"driver": {}}, "results": []}))
        self.assert_rejected(sarif({"tool": {"driver": {"name": "t"}}}))
        self.assert_rejected(sarif(run("t", rules={"R1": {}})))
        self.assert_rejected(sarif(run("t", rules=[{"defaultConfiguration": {}}])))

    def test_missing_result_fields(self) -> None:
        no_rule = result()
        del no_rule["ruleId"]
        no_message = result()
        del no_message["message"]
        self.assert_rejected(sarif(run("t", "not a result")))
        self.assert_rejected(sarif(run("t", no_rule)))
        self.assert_rejected(sarif(run("t", no_message)))
        self.assert_rejected(sarif(run("t", dict(result(), message={"id": "m"}))))

    def test_invalid_result_values(self) -> None:
        self.assert_rejected(sarif(run("t", result(level="critical"))))
        self.assert_rejected(sarif(run("t", result(line=0))))
        self.assert_rejected(sarif(run("t", result(line=True))))
        self.assert_rejected(sarif(run("t", dict(result(), locations={}))))
        bad_artifact = {"physicalLocation": {"artifactLocation": {}}}
        self.assert_rejected(sarif(run("t", dict(result(), locations=[bad_artifact]))))


class TestMerge(unittest.TestCase):
    def test_deduplicates_across_tools(self) -> None:
        log = sarif(
            run("tool-b", result(level="warning", line=9)),
            run("tool-a", result(level="error", line=4), result(rule="R2", level="note")),
        )
        merged = merge_findings(parse_sarif(log))
        self.assertEqual(len(merged), 2)
        top = merged[0]
        self.assertEqual(top.rule_id, "R1")
        self.assertEqual(top.level, "error")
        self.assertEqual(top.tools, ("tool-a", "tool-b"))
        self.assertEqual(top.start_line, 4)
        self.assertEqual(merged[1].rule_id, "R2")

    def test_order_is_independent_of_input_order(self) -> None:
        findings = parse_sarif(
            sarif(run("a", result(rule="R2", level="note"), result(), result(uri="b.py")))
        )
        self.assertEqual(merge_findings(findings), merge_findings(reversed(findings)))


class TestBaseline(unittest.TestCase):
    def setUp(self) -> None:
        self.findings = merge_findings(
            parse_sarif(sarif(run("t", result(rule="R1"), result(rule="R2"), result(rule="R3"))))
        )
        self.fps = {f.rule_id: f.fingerprint for f in self.findings}

    def test_active_and_expired_suppressions(self) -> None:
        suppressions = parse_baseline(
            json.dumps(
                baseline(
                    suppression(self.fps["R1"], expires="2027-01-01"),
                    suppression(self.fps["R2"], expires="2026-12-23"),
                )
            )
        )
        triage = apply_baseline(self.findings, suppressions, TODAY)
        self.assertEqual([f.rule_id for f in triage.suppressed], ["R1"])
        self.assertEqual([f.rule_id for f in triage.expired], ["R2"])
        self.assertEqual([f.rule_id for f in triage.active], ["R2", "R3"])

    def test_suppression_valid_through_expiry_date(self) -> None:
        suppressions = parse_baseline(baseline(suppression(self.fps["R1"], expires="2026-12-24")))
        triage = apply_baseline(self.findings, suppressions, TODAY)
        self.assertEqual([f.rule_id for f in triage.suppressed], ["R1"])
        self.assertEqual(triage.expired, ())

    def test_expired_suppression_fails_gate(self) -> None:
        log = sarif(run("t", result()))
        fp = parse_sarif(log)[0].fingerprint
        thresholds = GateThresholds(error=0)
        active = parse_baseline(baseline(suppression(fp, expires="2027-06-30")))
        expired = parse_baseline(baseline(suppression(fp, expires="2026-01-01")))
        self.assertTrue(run_gate(parse_sarif(log), active, thresholds, TODAY).passed)
        self.assertFalse(run_gate(parse_sarif(log), expired, thresholds, TODAY).passed)

    def test_malformed_baselines(self) -> None:
        fp = self.fps["R1"]
        bad = [
            "{",
            "[]",
            {"suppressions": []},
            {"version": 1},
            baseline("x"),
            baseline(suppression("abc")),
            baseline(suppression(fp.upper())),
            baseline(suppression(fp), suppression(fp)),
            baseline(suppression(fp, expires="31/12/2027")),
            baseline(suppression(fp, expires=None)),
            baseline(suppression(fp, reason=" ")),
        ]
        for document in bad:
            with self.subTest(document=document):
                with self.assertRaises(BaselineError):
                    parse_baseline(document)


class TestGate(unittest.TestCase):
    def setUp(self) -> None:
        log = sarif(
            run(
                "t",
                result(rule="E1", level="error"),
                result(rule="W1", level="warning"),
                result(rule="W2", level="warning"),
                result(rule="N1", level="note"),
                result(rule="X1", level="none"),
            )
        )
        self.triage = apply_baseline(merge_findings(parse_sarif(log)), [], TODAY)

    def test_counts(self) -> None:
        gate = evaluate_gate(self.triage, GateThresholds(error=None))
        self.assertEqual(dict(gate.counts), {"error": 1, "warning": 2, "note": 1})
        self.assertTrue(gate.passed)

    def test_default_thresholds_fail_on_any_error(self) -> None:
        gate = evaluate_gate(self.triage, GateThresholds())
        self.assertFalse(gate.passed)
        self.assertEqual(gate.violations, ("error: 1 active > cap 0",))

    def test_caps_at_boundary(self) -> None:
        self.assertTrue(evaluate_gate(self.triage, GateThresholds(1, 2, 1)).passed)
        gate = evaluate_gate(self.triage, GateThresholds(1, 1, 0))
        self.assertFalse(gate.passed)
        self.assertEqual(
            gate.violations, ("warning: 2 active > cap 1", "note: 1 active > cap 0")
        )

    def test_invalid_thresholds(self) -> None:
        for kwargs in ({"error": -1}, {"warning": 1.5}, {"note": True}):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    GateThresholds(**kwargs)


class TestMarkdown(unittest.TestCase):
    def test_render_is_deterministic(self) -> None:
        log = sarif(
            run("tool-b", result(message="pipe | here", line=7)),
            run(
                "tool-a",
                result(message="pipe |  here", line=2),
                result(rule="W1", level="warning"),
            ),
        )
        fp = parse_sarif(log)[2].fingerprint
        suppressions = parse_baseline(baseline(suppression(fp, expires="2026-01-01")))
        gate = run_gate(parse_sarif(log), suppressions, GateThresholds(error=0, warning=5), TODAY)
        error_fp = parse_sarif(log)[0].fingerprint[:12]
        expected = "\n".join(
            [
                "# SARIF gate: FAIL",
                "",
                "| Level | Active | Cap |",
                "| --- | ---: | ---: |",
                "| error | 1 | 0 |",
                "| warning | 1 | 5 |",
                "| note | 0 | - |",
                "",
                "## Violations",
                "",
                "- error: 1 active > cap 0",
                "",
                "## Active findings (2)",
                "",
                "| Level | Rule | Location | Message | Tools | Fingerprint |",
                "| --- | --- | --- | --- | --- | --- |",
                f"| error | R1 | src/app.py:2 | pipe \\| here | tool-a, tool-b | `{error_fp}` |",
                f"| warning | W1 | src/app.py:3 | Bad thing | tool-a | `{fp[:12]}` |",
                "",
                "## Expired suppressions (1)",
                "",
                "| Level | Rule | Location | Message | Tools | Fingerprint |",
                "| --- | --- | --- | --- | --- | --- |",
                f"| warning | W1 | src/app.py:3 | Bad thing | tool-a | `{fp[:12]}` |",
                "",
                "## Suppressed findings (0)",
                "",
                "_None._",
                "",
            ]
        )
        self.assertEqual(render_markdown(gate), expected)
        self.assertEqual(render_markdown(gate), render_markdown(gate))


if __name__ == "__main__":
    unittest.main()
