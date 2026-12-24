import json
import unittest
from datetime import date

from repo_ready.sarif_gate_l23_a07 import (
    GateThresholds,
    apply_baseline,
    deduplicate,
    evaluate_gate,
    parse_baseline,
    render_markdown,
)
from repo_ready.sarif_normalizer_l23_a07 import (
    SarifError,
    content_fingerprint,
    parse_sarif,
)

TODAY = date(2026, 12, 24)


def result(
    rule: str = "PY001",
    message: str = "Use of eval",
    uri: str = "src/app.py",
    line: int = 10,
    level: str | None = "error",
) -> dict:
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


def sarif(tool: str, *results: dict) -> dict:
    return {
        "version": "2.1.0",
        "runs": [{"tool": {"driver": {"name": tool}}, "results": list(results)}],
    }


def baseline(*entries: tuple[str, str]) -> dict:
    return {
        "suppressions": [
            {"fingerprint": fingerprint, "reason": "accepted risk", "expires": expires}
            for fingerprint, expires in entries
        ]
    }


EVAL_FP = content_fingerprint("PY001", "src/app.py", "Use of eval")


class TestParseSarif(unittest.TestCase):
    def test_normalizes_result(self) -> None:
        [finding] = parse_sarif(json.dumps(sarif("bandit", result(uri=".\\src\\app.py"))))
        self.assertEqual(finding.rule_id, "PY001")
        self.assertEqual(finding.level, "error")
        self.assertEqual(finding.path, "src/app.py")
        self.assertEqual(finding.start_line, 10)
        self.assertEqual(finding.tools, ("bandit",))
        self.assertEqual(finding.fingerprint, EVAL_FP)

    def test_level_defaults_to_warning(self) -> None:
        [finding] = parse_sarif(sarif("t", result(level=None)))
        self.assertEqual(finding.level, "warning")

    def test_result_without_locations(self) -> None:
        entry = result()
        del entry["locations"]
        [finding] = parse_sarif(sarif("t", entry))
        self.assertEqual((finding.path, finding.start_line), ("", 0))

    def test_accepts_bytes(self) -> None:
        self.assertEqual(len(parse_sarif(json.dumps(sarif("t", result())).encode())), 1)


class TestFingerprint(unittest.TestCase):
    def test_is_sha256_hex_and_stable(self) -> None:
        self.assertRegex(EVAL_FP, r"^[0-9a-f]{64}$")
        self.assertEqual(EVAL_FP, content_fingerprint("PY001", "src/app.py", "Use of eval"))

    def test_ignores_line_tool_level_and_whitespace(self) -> None:
        [a] = parse_sarif(sarif("bandit", result(line=10, level="error")))
        [b] = parse_sarif(sarif("semgrep", result(line=99, level="note", message=" Use  of\neval ")))
        self.assertEqual(a.fingerprint, b.fingerprint)

    def test_distinguishes_rule_path_and_message(self) -> None:
        variants = {
            content_fingerprint("PY002", "src/app.py", "Use of eval"),
            content_fingerprint("PY001", "src/other.py", "Use of eval"),
            content_fingerprint("PY001", "src/app.py", "Use of exec"),
        }
        self.assertEqual(len(variants), 3)
        self.assertNotIn(EVAL_FP, variants)


class TestMalformedSarif(unittest.TestCase):
    def assert_rejected(self, document: object) -> None:
        with self.assertRaises(SarifError):
            parse_sarif(document)  # type: ignore[arg-type]

    def test_invalid_json(self) -> None:
        self.assert_rejected("{not json")

    def test_non_object_root(self) -> None:
        self.assert_rejected("[]")

    def test_wrong_or_missing_version(self) -> None:
        for version in ("2.0.0", None):
            document = sarif("t", result())
            document["version"] = version
            self.assert_rejected(document)

    def test_missing_runs(self) -> None:
        self.assert_rejected({"version": "2.1.0"})

    def test_run_missing_tool_name(self) -> None:
        document = sarif("t", result())
        document["runs"][0]["tool"]["driver"] = {}
        self.assert_rejected(document)

    def test_run_missing_results(self) -> None:
        document = sarif("t")
        del document["runs"][0]["results"]
        self.assert_rejected(document)

    def test_result_missing_rule_id(self) -> None:
        entry = result()
        del entry["ruleId"]
        self.assert_rejected(sarif("t", entry))

    def test_result_missing_message_text(self) -> None:
        entry = result()
        entry["message"] = {}
        self.assert_rejected(sarif("t", entry))

    def test_result_unknown_level(self) -> None:
        self.assert_rejected(sarif("t", result(level="critical")))

    def test_location_missing_uri(self) -> None:
        entry = result()
        entry["locations"][0]["physicalLocation"]["artifactLocation"] = {}
        self.assert_rejected(sarif("t", entry))

    def test_invalid_start_line(self) -> None:
        self.assert_rejected(sarif("t", result(line="10")))  # type: ignore[arg-type]

    def test_gate_fails_closed_on_malformed_input(self) -> None:
        with self.assertRaises(SarifError):
            evaluate_gate([{"version": "2.1.0"}], None, GateThresholds(), TODAY)


class TestDeduplicate(unittest.TestCase):
    def test_merges_same_issue_across_tools(self) -> None:
        findings = parse_sarif(sarif("semgrep", result(level="warning")))
        findings += parse_sarif(sarif("bandit", result(level="error")))
        [merged] = deduplicate(findings)
        self.assertEqual(merged.tools, ("bandit", "semgrep"))
        self.assertEqual(merged.level, "error")

    def test_keeps_distinct_lines_and_rules(self) -> None:
        findings = parse_sarif(
            sarif("t", result(line=1), result(line=2), result(rule="PY002", line=1))
        )
        self.assertEqual(len(deduplicate(findings)), 3)

    def test_output_order_is_deterministic(self) -> None:
        findings = parse_sarif(sarif("t", result(uri="b.py"), result(uri="a.py", line=5)))
        forward = deduplicate(findings)
        self.assertEqual([f.path for f in forward], ["a.py", "b.py"])
        self.assertEqual(deduplicate(reversed(findings)), forward)


class TestBaseline(unittest.TestCase):
    def test_active_expired_and_unsuppressed(self) -> None:
        other = result(rule="PY002", message="Hardcoded password")
        findings = parse_sarif(sarif("t", result(), other, result(rule="PY003")))
        other_fp = content_fingerprint("PY002", "src/app.py", "Hardcoded password")
        suppressions = parse_baseline(baseline((EVAL_FP, "2027-01-01"), (other_fp, "2026-12-23")))
        active, suppressed, expired = apply_baseline(findings, suppressions, TODAY)
        self.assertEqual([f.rule_id for f in suppressed], ["PY001"])
        self.assertEqual([f.rule_id for f in expired], ["PY002"])
        self.assertEqual([f.rule_id for f in active], ["PY003"])

    def test_suppression_valid_through_expiry_date(self) -> None:
        findings = parse_sarif(sarif("t", result()))
        suppressions = parse_baseline(baseline((EVAL_FP, TODAY.isoformat())))
        _, suppressed, expired = apply_baseline(findings, suppressions, TODAY)
        self.assertEqual((len(suppressed), len(expired)), (1, 0))

    def test_rejects_malformed_baseline(self) -> None:
        bad_documents = [
            [],
            {},
            {"suppressions": [{"fingerprint": "abc", "reason": "x", "expires": "2027-01-01"}]},
            {"suppressions": [{"fingerprint": EVAL_FP, "reason": "", "expires": "2027-01-01"}]},
            {"suppressions": [{"fingerprint": EVAL_FP, "reason": "x"}]},
            {"suppressions": [{"fingerprint": EVAL_FP, "reason": "x", "expires": "next week"}]},
            baseline((EVAL_FP, "2027-01-01"), (EVAL_FP, "2027-02-01")),
        ]
        for document in bad_documents:
            with self.subTest(document=document), self.assertRaises(ValueError):
                parse_baseline(document)  # type: ignore[arg-type]


class TestGate(unittest.TestCase):
    def test_passes_when_within_caps(self) -> None:
        documents = [sarif("t", result(level="warning"), result(rule="N1", level="note"))]
        outcome = evaluate_gate(documents, None, GateThresholds(max_errors=0, max_warnings=1), TODAY)
        self.assertTrue(outcome.passed)
        self.assertEqual(outcome.counts["warning"], 1)
        self.assertEqual(outcome.violations, ())

    def test_fails_when_cap_exceeded(self) -> None:
        documents = [sarif("t", result(level="warning"), result(rule="W2", level="warning"))]
        outcome = evaluate_gate(documents, None, GateThresholds(max_warnings=1), TODAY)
        self.assertFalse(outcome.passed)
        self.assertEqual(outcome.violations, ("2 warning finding(s) exceed the cap of 1",))

    def test_default_caps_block_errors_only(self) -> None:
        notes = [sarif("t", *(result(rule=f"N{i}", level="note") for i in range(5)))]
        self.assertTrue(evaluate_gate(notes, None, GateThresholds(), TODAY).passed)
        errors = [sarif("t", result())]
        self.assertFalse(evaluate_gate(errors, None, GateThresholds(), TODAY).passed)

    def test_note_cap(self) -> None:
        documents = [sarif("t", result(level="note"))]
        outcome = evaluate_gate(documents, None, GateThresholds(max_notes=0), TODAY)
        self.assertFalse(outcome.passed)

    def test_duplicates_counted_once(self) -> None:
        documents = [sarif("bandit", result()), sarif("semgrep", result())]
        outcome = evaluate_gate(documents, None, GateThresholds(max_errors=1), TODAY)
        self.assertTrue(outcome.passed)
        self.assertEqual(outcome.counts["error"], 1)

    def test_active_suppression_passes_gate(self) -> None:
        documents = [sarif("t", result())]
        outcome = evaluate_gate(documents, baseline((EVAL_FP, "2027-06-30")), GateThresholds(), TODAY)
        self.assertTrue(outcome.passed)
        self.assertEqual(len(outcome.suppressed), 1)
        self.assertEqual(outcome.counts["error"], 0)

    def test_expired_suppression_fails_gate(self) -> None:
        documents = [sarif("t", result())]
        outcome = evaluate_gate(documents, baseline((EVAL_FP, "2026-01-01")), GateThresholds(), TODAY)
        self.assertFalse(outcome.passed)
        self.assertEqual(outcome.counts["error"], 1)
        self.assertEqual(len(outcome.expired), 1)
        self.assertEqual(outcome.active, outcome.expired)

    def test_invalid_thresholds_rejected(self) -> None:
        for kwargs in ({"max_errors": -1}, {"max_warnings": 1.5}, {"max_notes": True}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                GateThresholds(**kwargs)  # type: ignore[arg-type]


class TestMarkdown(unittest.TestCase):
    def test_renders_failure_summary(self) -> None:
        documents = [
            sarif("semgrep", result(), result(rule="R|1", level="note", uri="b.py", line=3)),
            sarif("bandit", result()),
        ]
        outcome = evaluate_gate(documents, baseline((EVAL_FP, "2026-01-01")), GateThresholds(), TODAY)
        note_fp = content_fingerprint("R|1", "b.py", "Use of eval")
        expected = "\n".join(
            [
                "# SARIF gate: FAIL",
                "",
                "| Level | Active | Cap |",
                "| --- | ---: | ---: |",
                "| error | 1 | 0 |",
                "| warning | 0 | unlimited |",
                "| note | 1 | unlimited |",
                "",
                "Suppressed: 0; expired suppressions: 1",
                "",
                "## Violations",
                "",
                "- 1 error finding(s) exceed the cap of 0",
                "",
                "## Active findings (2)",
                "",
                "| Level | Rule | Location | Tools | Fingerprint | Note |",
                "| --- | --- | --- | --- | --- | --- |",
                f"| note | R\\|1 | b.py:3 | semgrep | {note_fp[:12]} |  |",
                f"| error | PY001 | src/app.py:10 | bandit, semgrep | {EVAL_FP[:12]} | suppression expired |",
                "",
            ]
        )
        self.assertEqual(render_markdown(outcome), expected)

    def test_is_deterministic_across_input_order(self) -> None:
        a = sarif("a", result(), result(rule="X", uri="z.py"))
        b = sarif("b", result(level="warning"))
        thresholds = GateThresholds(max_errors=5)
        first = render_markdown(evaluate_gate([a, b], None, thresholds, TODAY))
        second = render_markdown(evaluate_gate([b, a], None, thresholds, TODAY))
        self.assertEqual(first, second)
        self.assertIn("# SARIF gate: PASS", first)

    def test_lists_suppressed_findings(self) -> None:
        outcome = evaluate_gate(
            [sarif("t", result())], baseline((EVAL_FP, "2027-01-01")), GateThresholds(), TODAY
        )
        markdown = render_markdown(outcome)
        self.assertIn("## Suppressed findings (1)", markdown)
        self.assertNotIn("## Active findings", markdown)


if __name__ == "__main__":
    unittest.main()
