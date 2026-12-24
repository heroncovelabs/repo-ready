import json
import unittest
from datetime import date
from typing import Any

from repo_ready.sarif_gate_l23_c07 import (
    BaselineError,
    GateThresholds,
    deduplicate,
    evaluate_gate,
    parse_baseline,
    render_markdown,
)
from repo_ready.sarif_normalizer_l23_c07 import SarifError, fingerprint, parse_sarif

TODAY = date(2026, 6, 1)


def result(
    rule: str = "R1",
    message: str = "unsafe call",
    uri: str = "src/app.py",
    line: int = 10,
    level: str | None = "error",
) -> dict[str, Any]:
    item: dict[str, Any] = {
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
        item["level"] = level
    return item


def log(*results: dict[str, Any], tool: str = "scanner-a", rules: list | None = None) -> dict:
    driver: dict[str, Any] = {"name": tool}
    if rules is not None:
        driver["rules"] = rules
    return {"version": "2.1.0", "runs": [{"tool": {"driver": driver}, "results": list(results)}]}


def suppression(fp: str, expires: str = "2026-12-31", reason: str = "accepted risk") -> dict:
    return {"fingerprint": fp, "reason": reason, "expires": expires}


class TestParseSarif(unittest.TestCase):
    def test_normalizes_result_fields(self) -> None:
        (finding,) = parse_sarif(json.dumps(log(result(uri="file://./src\\app.py"))))
        self.assertEqual(finding.tool, "scanner-a")
        self.assertEqual(finding.rule_id, "R1")
        self.assertEqual(finding.level, "error")
        self.assertEqual(finding.message, "unsafe call")
        self.assertEqual(finding.path, "src/app.py")
        self.assertEqual(finding.start_line, 10)
        self.assertRegex(finding.fingerprint, r"^[0-9a-f]{64}$")

    def test_accepts_bytes_and_mappings(self) -> None:
        doc = log(result())
        self.assertEqual(parse_sarif(json.dumps(doc).encode()), parse_sarif(doc))

    def test_level_defaults_to_rule_configuration_then_warning(self) -> None:
        rules = [{"id": "R1", "defaultConfiguration": {"level": "note"}}]
        findings = parse_sarif(log(result(level=None), result(rule="R2", level=None), rules=rules))
        self.assertEqual([f.level for f in findings], ["note", "warning"])

    def test_rule_id_from_rule_reference(self) -> None:
        item = result()
        del item["ruleId"]
        item["rule"] = {"id": "R9"}
        self.assertEqual(parse_sarif(log(item))[0].rule_id, "R9")

    def test_result_without_location(self) -> None:
        (finding,) = parse_sarif(log({"ruleId": "R1", "message": {"text": "m"}}))
        self.assertEqual((finding.path, finding.start_line, finding.level), ("", None, "warning"))

    def test_empty_runs_and_results(self) -> None:
        self.assertEqual(parse_sarif({"version": "2.1.0", "runs": []}), [])
        self.assertEqual(parse_sarif(log()), [])


class TestFingerprint(unittest.TestCase):
    def test_stable_across_tool_line_and_level(self) -> None:
        a = parse_sarif(log(result(line=3, level="warning"), tool="a"))[0]
        b = parse_sarif(log(result(uri="./src/app.py", line=99, level="error"), tool="b"))[0]
        self.assertEqual(a.fingerprint, b.fingerprint)
        self.assertEqual(a.fingerprint, fingerprint("R1", "src/app.py", "unsafe   call"))

    def test_distinguishes_rule_path_message_and_snippet(self) -> None:
        base = fingerprint("R1", "a.py", "m")
        self.assertEqual(
            len({base, fingerprint("R2", "a.py", "m"), fingerprint("R1", "b.py", "m"),
                 fingerprint("R1", "a.py", "n"), fingerprint("R1", "a.py", "m", "eval(x)")}),
            5,
        )


class TestMalformedSarif(unittest.TestCase):
    def assert_rejected(self, doc: Any) -> None:
        with self.assertRaises(SarifError):
            parse_sarif(doc)
        with self.assertRaises(SarifError):
            evaluate_gate([doc], today=TODAY, thresholds=GateThresholds(error=None))

    def test_invalid_json(self) -> None:
        self.assert_rejected("{not json")
        self.assert_rejected(b"\xff\xfe")

    def test_invalid_top_level(self) -> None:
        self.assert_rejected("[]")
        self.assert_rejected({"runs": []})
        self.assert_rejected({"version": "2.0.0", "runs": []})
        self.assert_rejected({"version": "2.1.0"})
        self.assert_rejected({"version": "2.1.0", "runs": {}})

    def test_invalid_run(self) -> None:
        self.assert_rejected({"version": "2.1.0", "runs": ["x"]})
        self.assert_rejected({"version": "2.1.0", "runs": [{"results": []}]})
        self.assert_rejected({"version": "2.1.0", "runs": [{"tool": {}, "results": []}]})
        self.assert_rejected({"version": "2.1.0", "runs": [{"tool": {"driver": {"name": ""}}, "results": []}]})
        missing_results = log()
        del missing_results["runs"][0]["results"]
        self.assert_rejected(missing_results)
        self.assert_rejected(log(rules=[{"name": "no id"}]))

    def test_invalid_result(self) -> None:
        no_rule = result()
        del no_rule["ruleId"]
        no_message = result()
        del no_message["message"]
        self.assert_rejected(log("x"))
        self.assert_rejected(log(no_rule))
        self.assert_rejected(log(no_message))
        self.assert_rejected(log(result(message="  ")))
        self.assert_rejected(log(result(level="critical")))
        self.assert_rejected(log(result(line=0)))
        bad_uri = result()
        bad_uri["locations"][0]["physicalLocation"]["artifactLocation"] = {"uri": 7}
        self.assert_rejected(log(bad_uri))

    def test_error_names_the_log(self) -> None:
        with self.assertRaisesRegex(SarifError, "SARIF log 1"):
            evaluate_gate([log(), "{}"], today=TODAY)


class TestDeduplicate(unittest.TestCase):
    def test_merges_across_tools_keeping_most_severe(self) -> None:
        findings = parse_sarif(log(result(level="note"), tool="b")) + parse_sarif(
            log(result(level="error", line=12), tool="a")
        )
        (merged,) = deduplicate(findings)
        self.assertEqual(merged.tools, ("a", "b"))
        self.assertEqual(merged.finding.level, "error")
        self.assertEqual(merged.finding.tool, "a")

    def test_order_independent_and_sorted(self) -> None:
        findings = parse_sarif(
            log(result(rule="R3", level="note"), result(rule="R2", uri="b.py"), result(rule="R1", uri="a.py"))
        )
        forward = deduplicate(findings)
        self.assertEqual(forward, deduplicate(reversed(findings)))
        self.assertEqual([m.finding.rule_id for m in forward], ["R1", "R2", "R3"])

    def test_distinct_findings_are_kept(self) -> None:
        findings = parse_sarif(log(result(), result(rule="R2"), result(uri="other.py")))
        self.assertEqual(len(deduplicate(findings)), 3)


class TestBaseline(unittest.TestCase):
    def setUp(self) -> None:
        self.fp = parse_sarif(log(result()))[0].fingerprint

    def test_active_suppression_hides_finding(self) -> None:
        gate = evaluate_gate([log(result())], today=TODAY, baseline={"suppressions": [suppression(self.fp)]})
        self.assertTrue(gate.passed)
        self.assertEqual(len(gate.suppressed), 1)
        self.assertEqual((gate.active, gate.expired), ((), ()))

    def test_expired_suppression_fails_gate(self) -> None:
        baseline = {"suppressions": [suppression(self.fp, expires="2026-05-31")]}
        gate = evaluate_gate([log(result())], today=TODAY, baseline=baseline)
        self.assertFalse(gate.passed)
        self.assertEqual(gate.active, gate.expired)
        self.assertEqual(gate.counts["error"], 1)
        self.assertEqual(gate.suppressed, ())

    def test_suppression_expires_on_its_date(self) -> None:
        baseline = {"suppressions": [suppression(self.fp, expires="2026-06-01")]}
        self.assertFalse(evaluate_gate([log(result())], today=TODAY, baseline=baseline).passed)
        self.assertTrue(evaluate_gate([log(result())], today=date(2026, 5, 31), baseline=baseline).passed)

    def test_suppression_applies_to_merged_multi_tool_finding(self) -> None:
        logs = [log(result(), tool="a"), log(result(line=40), tool="b")]
        gate = evaluate_gate(logs, today=TODAY, baseline={"suppressions": [suppression(self.fp)]})
        self.assertTrue(gate.passed)
        self.assertEqual(gate.suppressed[0].tools, ("a", "b"))

    def test_malformed_baselines_rejected(self) -> None:
        bad = [
            [],
            {},
            {"suppressions": {}},
            {"suppressions": ["x"]},
            {"suppressions": [suppression("abc")]},
            {"suppressions": [suppression(self.fp.upper())]},
            {"suppressions": [suppression(self.fp, reason=" ")]},
            {"suppressions": [suppression(self.fp, expires="tomorrow")]},
            {"suppressions": [suppression(self.fp, expires=20261231)]},  # type: ignore[arg-type]
            {"suppressions": [suppression(self.fp), suppression(self.fp)]},
        ]
        for baseline in bad:
            with self.subTest(baseline=baseline), self.assertRaises(BaselineError):
                parse_baseline(baseline)  # type: ignore[arg-type]
        with self.assertRaises(BaselineError):
            evaluate_gate([log(result())], today=TODAY, baseline={"suppressions": None})


class TestThresholds(unittest.TestCase):
    def logs(self) -> list[dict]:
        return [
            log(
                result(rule="E1", level="error"),
                result(rule="W1", level="warning"),
                result(rule="W2", level="warning"),
                result(rule="N1", level="note"),
                result(rule="X1", level="none"),
            )
        ]

    def test_default_blocks_any_error(self) -> None:
        gate = evaluate_gate(self.logs(), today=TODAY)
        self.assertFalse(gate.passed)
        self.assertEqual(gate.counts, {"error": 1, "warning": 2, "note": 1})
        self.assertEqual(gate.violations, ("1 active error finding(s) exceed the cap of 0",))

    def test_passes_at_exact_caps(self) -> None:
        gate = evaluate_gate(self.logs(), today=TODAY, thresholds=GateThresholds(error=1, warning=2, note=1))
        self.assertTrue(gate.passed)
        self.assertEqual(gate.violations, ())

    def test_each_cap_can_fail(self) -> None:
        for caps, level in (
            (GateThresholds(error=None, warning=1), "warning"),
            (GateThresholds(error=None, note=0), "note"),
        ):
            with self.subTest(level=level):
                gate = evaluate_gate(self.logs(), today=TODAY, thresholds=caps)
                self.assertFalse(gate.passed)
                self.assertEqual(len(gate.violations), 1)
                self.assertIn(level, gate.violations[0])

    def test_unlimited_caps_pass(self) -> None:
        caps = GateThresholds(error=None, warning=None, note=None)
        self.assertTrue(evaluate_gate(self.logs(), today=TODAY, thresholds=caps).passed)

    def test_invalid_caps_rejected(self) -> None:
        for kwargs in ({"error": -1}, {"warning": 1.5}, {"note": True}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                GateThresholds(**kwargs)  # type: ignore[arg-type]

    def test_requires_date(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_gate(self.logs(), today="2026-06-01")  # type: ignore[arg-type]


class TestMarkdown(unittest.TestCase):
    def test_renders_deterministic_summary(self) -> None:
        expired_fp = fingerprint("R2", "b.py", "old | issue")
        baseline = {"suppressions": [suppression(expired_fp, expires="2026-01-01")]}
        logs = [
            log(result(rule="R2", uri="b.py", message="old | issue", line=4, level="warning"), tool="b"),
            log(result(uri="a.py"), tool="a"),
            log(result(uri="a.py", line=11), tool="c"),
        ]
        gate = evaluate_gate(logs, today=TODAY, baseline=baseline)
        expected = (
            "# SARIF gate: FAIL\n"
            "\n"
            "| Level | Active | Cap |\n"
            "| --- | ---: | ---: |\n"
            "| error | 1 | 0 |\n"
            "| warning | 1 | unlimited |\n"
            "| note | 0 | unlimited |\n"
            "\n"
            "Active: 2, suppressed: 0, expired suppressions: 1\n"
            "\n"
            "## Violations\n"
            "\n"
            "- 1 active error finding(s) exceed the cap of 0\n"
            "\n"
            "## Active findings\n"
            "\n"
            "| Level | Rule | Location | Tools | Message |\n"
            "| --- | --- | --- | --- | --- |\n"
            "| error | R1 | a.py:10 | a, c | unsafe call |\n"
            "| warning | R2 (suppression expired) | b.py:4 | b | old \\| issue |\n"
        )
        self.assertEqual(render_markdown(gate), expected)
        reordered = evaluate_gate(list(reversed(logs)), today=TODAY, baseline=baseline)
        self.assertEqual(render_markdown(reordered), expected)

    def test_passing_summary_omits_sections(self) -> None:
        markdown = render_markdown(evaluate_gate([log()], today=TODAY))
        self.assertTrue(markdown.startswith("# SARIF gate: PASS\n"))
        self.assertNotIn("## ", markdown)


if __name__ == "__main__":
    unittest.main()
