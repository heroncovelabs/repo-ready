import copy
import json
import unittest
from datetime import date

from repo_ready.sarif_gate_l23_a07 import (
    GateConfig,
    evaluate_gate,
    merge_findings,
    parse_baseline,
    render_markdown,
)
from repo_ready.sarif_normalizer_l23_a07 import SarifError, load_sarif, parse_sarif

TODAY = date(2026, 6, 1)


def result(rule="R1", level="warning", text="Unsafe call", uri="src/app.py", line=10):
    entry = {
        "ruleId": rule,
        "message": {"text": text},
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


def sarif(*runs):
    return {"version": "2.1.0", "runs": list(runs)}


def run(tool, *results, rules=None):
    driver = {"name": tool}
    if rules is not None:
        driver["rules"] = rules
    return {"tool": {"driver": driver}, "results": list(results)}


class TestNormalizer(unittest.TestCase):
    def test_parses_fields(self) -> None:
        [finding] = parse_sarif(sarif(run("lint", result(uri="./src\\app.py"))))
        self.assertEqual(finding.tool, "lint")
        self.assertEqual(finding.rule_id, "R1")
        self.assertEqual(finding.level, "warning")
        self.assertEqual(finding.message, "Unsafe call")
        self.assertEqual(finding.uri, "src/app.py")
        self.assertEqual(finding.start_line, 10)
        self.assertRegex(finding.fingerprint, r"^[0-9a-f]{64}$")

    def test_load_sarif_from_text(self) -> None:
        findings = load_sarif(json.dumps(sarif(run("lint", result()))))
        self.assertEqual(len(findings), 1)

    def test_level_defaults_to_rule_configuration_then_warning(self) -> None:
        rules = [{"id": "R1", "defaultConfiguration": {"level": "error"}}]
        findings = parse_sarif(sarif(run("lint", result(level=None), result("R2", level=None), rules=rules)))
        self.assertEqual([item.level for item in findings], ["error", "warning"])

    def test_location_is_optional(self) -> None:
        entry = {"ruleId": "R1", "message": {"text": "repo-wide"}}
        [finding] = parse_sarif(sarif(run("lint", entry)))
        self.assertEqual((finding.uri, finding.start_line), ("", None))

    def test_fingerprint_is_stable_and_tool_independent(self) -> None:
        [a] = parse_sarif(sarif(run("lint", result(text="Unsafe   call"))))
        [b] = parse_sarif(sarif(run("other", result(level="error"))))
        self.assertEqual(a.fingerprint, b.fingerprint)

    def test_fingerprint_distinguishes_content(self) -> None:
        base = parse_sarif(sarif(run("lint", result())))[0].fingerprint
        for variant in (result(rule="R2"), result(text="Other"), result(uri="x.py"), result(line=11)):
            self.assertNotEqual(parse_sarif(sarif(run("lint", variant)))[0].fingerprint, base)

    def test_snippet_makes_fingerprint_survive_line_shifts(self) -> None:
        first, moved = result(line=10), result(line=99)
        for entry in (first, moved):
            entry["locations"][0]["physicalLocation"]["region"]["snippet"] = {"text": "eval(x)"}
        [a] = parse_sarif(sarif(run("lint", first)))
        [b] = parse_sarif(sarif(run("lint", moved)))
        self.assertEqual(a.fingerprint, b.fingerprint)


class TestMalformedSarif(unittest.TestCase):
    def assert_rejected(self, document) -> None:
        with self.assertRaises(SarifError):
            parse_sarif(document)

    def test_invalid_json(self) -> None:
        with self.assertRaises(SarifError):
            load_sarif("{not json")

    def test_top_level_structure(self) -> None:
        self.assert_rejected([])
        self.assert_rejected({"runs": []})
        self.assert_rejected({"version": "2.0.0", "runs": []})
        self.assert_rejected({"version": "2.1.0"})
        self.assert_rejected({"version": "2.1.0", "runs": {}})

    def test_missing_run_fields(self) -> None:
        good = run("lint", result())
        for mutate in (
            lambda r: r.pop("tool"),
            lambda r: r["tool"].pop("driver"),
            lambda r: r["tool"]["driver"].pop("name"),
            lambda r: r["tool"]["driver"].update(name=""),
            lambda r: r.pop("results"),
            lambda r: r.update(results=None),
            lambda r: r["tool"]["driver"].update(rules=[{"name": "no id"}]),
        ):
            broken = copy.deepcopy(good)
            mutate(broken)
            self.assert_rejected(sarif(broken))
        self.assert_rejected(sarif("not a run"))

    def test_missing_or_invalid_result_fields(self) -> None:
        for mutate in (
            lambda r: r.pop("ruleId"),
            lambda r: r.pop("message"),
            lambda r: r["message"].pop("text"),
            lambda r: r.update(level="critical"),
            lambda r: r.update(locations={}),
            lambda r: r["locations"][0]["physicalLocation"].pop("artifactLocation"),
            lambda r: r["locations"][0]["physicalLocation"]["artifactLocation"].pop("uri"),
            lambda r: r["locations"][0]["physicalLocation"]["region"].update(startLine=0),
            lambda r: r["locations"][0]["physicalLocation"]["region"].update(startLine="3"),
        ):
            broken = result()
            mutate(broken)
            self.assert_rejected(sarif(run("lint", broken)))
        self.assert_rejected(sarif(run("lint", "not a result")))


class TestMerge(unittest.TestCase):
    def test_deduplicates_across_tools_keeping_most_severe(self) -> None:
        findings = parse_sarif(
            sarif(
                run("zeta", result(level="note")),
                run("alpha", result(level="error"), result("R2")),
            )
        )
        merged = merge_findings(findings)
        self.assertEqual(len(merged), 2)
        self.assertEqual(merged[0].rule_id, "R1")
        self.assertEqual(merged[0].level, "error")
        self.assertEqual(merged[0].tools, ("alpha", "zeta"))
        self.assertEqual(merged[1].tools, ("alpha",))

    def test_order_is_deterministic(self) -> None:
        findings = parse_sarif(
            sarif(run("t", result("B", uri="b.py"), result("A", uri="a.py"), result("C", level="error")))
        )
        forward = merge_findings(findings)
        self.assertEqual(forward, merge_findings(reversed(findings)))
        self.assertEqual([item.rule_id for item in forward], ["C", "A", "B"])


def suppression(fingerprint, expires="2026-12-31", reason="accepted risk"):
    return {"fingerprint": fingerprint, "reason": reason, "expires": expires}


class TestBaseline(unittest.TestCase):
    def test_rejects_malformed_baselines(self) -> None:
        fp = "a" * 64
        for data in (
            None,
            {},
            {"suppressions": {}},
            {"suppressions": ["x"]},
            {"suppressions": [suppression("short")]},
            {"suppressions": [suppression(fp, reason=" ")]},
            {"suppressions": [suppression(fp, expires="2026-13-01")]},
            {"suppressions": [suppression(fp, expires=None)]},
            {"suppressions": [suppression(fp), suppression(fp)]},
        ):
            with self.assertRaises(ValueError):
                parse_baseline(data)

    def test_parses_expiry_date(self) -> None:
        [entry] = parse_baseline({"suppressions": [suppression("b" * 64)]})
        self.assertEqual(entry.expires, date(2026, 12, 31))


class TestGate(unittest.TestCase):
    def setUp(self) -> None:
        self.findings = merge_findings(
            parse_sarif(sarif(run("t", result("E1", level="error"), result("W1"), result("N1", level="note"))))
        )
        self.error_fp = self.findings[0].fingerprint

    def test_default_config_fails_on_any_error(self) -> None:
        outcome = evaluate_gate(self.findings, [], GateConfig(), TODAY)
        self.assertFalse(outcome.passed)
        self.assertEqual(outcome.counts, {"error": 1, "warning": 1, "note": 1})
        self.assertEqual(outcome.violations, ("1 active error finding(s) exceed the cap of 0",))

    def test_thresholds(self) -> None:
        cases = (
            (GateConfig(max_error=1), True),
            (GateConfig(max_error=1, max_warning=1, max_note=1), True),
            (GateConfig(max_error=1, max_warning=0), False),
            (GateConfig(max_error=1, max_note=0), False),
            (GateConfig(max_error=None, max_warning=None, max_note=None), True),
        )
        for config, passed in cases:
            with self.subTest(config=config):
                self.assertEqual(evaluate_gate(self.findings, [], config, TODAY).passed, passed)

    def test_invalid_config(self) -> None:
        for kwargs in ({"max_error": -1}, {"max_warning": 1.5}, {"max_note": True}):
            with self.assertRaises(ValueError):
                GateConfig(**kwargs)

    def test_active_suppression_hides_finding(self) -> None:
        baseline = parse_baseline({"suppressions": [suppression(self.error_fp, expires="2026-06-01")]})
        outcome = evaluate_gate(self.findings, baseline, GateConfig(), TODAY)
        self.assertTrue(outcome.passed)
        self.assertEqual([item.fingerprint for item in outcome.suppressed], [self.error_fp])
        self.assertEqual(outcome.expired, ())
        self.assertEqual(outcome.counts["error"], 0)

    def test_expired_suppression_counts_as_active(self) -> None:
        baseline = parse_baseline({"suppressions": [suppression(self.error_fp, expires="2026-05-31")]})
        outcome = evaluate_gate(self.findings, baseline, GateConfig(), TODAY)
        self.assertFalse(outcome.passed)
        self.assertEqual(outcome.suppressed, ())
        self.assertEqual([item.fingerprint for item in outcome.expired], [self.error_fp])
        self.assertIn(self.error_fp, [item.fingerprint for item in outcome.active])

    def test_unused_suppressions_are_reported(self) -> None:
        baseline = parse_baseline({"suppressions": [suppression("c" * 64)]})
        outcome = evaluate_gate(self.findings, baseline, GateConfig(max_error=1), TODAY)
        self.assertEqual(outcome.unused_suppressions, ("c" * 64,))


class TestMarkdown(unittest.TestCase):
    def test_renders_deterministic_summary(self) -> None:
        findings = merge_findings(
            parse_sarif(
                sarif(
                    run("b", result("E1", level="error", text="bad | pipe")),
                    run("a", result("E1", level="error", text="bad | pipe")),
                    run("a", result("W1", uri="lib.py", line=3)),
                )
            )
        )
        baseline = parse_baseline({"suppressions": [suppression(findings[0].fingerprint, expires="2026-01-01")]})
        config = GateConfig(max_warning=5)
        outcome = evaluate_gate(findings, baseline, config, TODAY)
        expected = (
            "# SARIF gate: FAIL\n"
            "\n"
            "| Level | Active | Cap |\n"
            "| --- | ---: | ---: |\n"
            "| error | 1 | 0 |\n"
            "| warning | 1 | 5 |\n"
            "| note | 0 | unlimited |\n"
            "\n"
            "- Suppressed: 0\n"
            "- Expired suppressions: 1\n"
            "- Unused suppressions: 0\n"
            "\n"
            "## Violations\n"
            "\n"
            "- 1 active error finding(s) exceed the cap of 0\n"
            "\n"
            "## Active findings\n"
            "\n"
            "| Level | Rule | Location | Tools | Message |\n"
            "| --- | --- | --- | --- | --- |\n"
            "| error | E1 | src/app.py:10 | a, b | bad \\| pipe (suppression expired) |\n"
            "| warning | W1 | lib.py:3 | a | Unsafe call |\n"
        )
        self.assertEqual(render_markdown(outcome, config), expected)
        self.assertEqual(render_markdown(evaluate_gate(findings, baseline, config, TODAY), config), expected)

    def test_passing_summary_omits_sections(self) -> None:
        config = GateConfig()
        markdown = render_markdown(evaluate_gate([], [], config, TODAY), config)
        self.assertTrue(markdown.startswith("# SARIF gate: PASS\n"))
        self.assertNotIn("## Active findings", markdown)
        self.assertNotIn("## Violations", markdown)


if __name__ == "__main__":
    unittest.main()
