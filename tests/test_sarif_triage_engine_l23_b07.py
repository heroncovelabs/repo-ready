import copy
import json
import unittest
from datetime import date

from repo_ready.sarif_gate_l23_b07 import (
    BaselineError,
    GateConfig,
    apply_baseline,
    evaluate_gate,
    merge_findings,
    parse_baseline,
    render_markdown,
)
from repo_ready.sarif_normalizer_l23_b07 import (
    NormalizedFinding,
    SarifError,
    fingerprint,
    parse_sarif,
)


def _result(rule="R1", level="warning", text="bad thing", uri="src/a.py", line=3):
    result = {"ruleId": rule, "level": level, "message": {"text": text}}
    if uri is not None:
        region = {"startLine": line} if line is not None else {}
        result["locations"] = [
            {"physicalLocation": {"artifactLocation": {"uri": uri}, "region": region}}
        ]
    return result


def _log(*results, tool="toolA"):
    return {
        "version": "2.1.0",
        "runs": [{"tool": {"driver": {"name": tool}}, "results": list(results)}],
    }


def _finding(tool="toolA", rule="R1", level="warning", text="bad", path="a.py", line=1):
    fp = fingerprint(tool, rule, level, text, path, line)
    return NormalizedFinding(tool, rule, level, text, path, line, fp)


class TestParseSarif(unittest.TestCase):
    def test_parses_single_result_fields(self) -> None:
        findings = parse_sarif(_log(_result()))
        self.assertEqual(len(findings), 1)
        f = findings[0]
        self.assertEqual(
            (f.tool, f.rule_id, f.level, f.message, f.path, f.line),
            ("toolA", "R1", "warning", "bad thing", "src/a.py", 3),
        )
        self.assertEqual(
            f.fingerprint, fingerprint("toolA", "R1", "warning", "bad thing", "src/a.py", 3)
        )
        self.assertEqual(len(f.fingerprint), 64)

    def test_accepts_json_text_and_bytes(self) -> None:
        text = json.dumps(_log(_result()))
        self.assertEqual(parse_sarif(text), parse_sarif(text.encode("utf-8")))

    def test_missing_level_defaults_to_warning(self) -> None:
        result = _result()
        del result["level"]
        self.assertEqual(parse_sarif(_log(result))[0].level, "warning")

    def test_result_without_location_has_empty_path_and_zero_line(self) -> None:
        findings = parse_sarif(_log(_result(uri=None)))
        self.assertEqual((findings[0].path, findings[0].line), ("", 0))

    def test_location_without_region_has_zero_line(self) -> None:
        findings = parse_sarif(_log(_result(line=None)))
        self.assertEqual(findings[0].line, 0)

    def test_empty_results_and_multiple_runs(self) -> None:
        self.assertEqual(parse_sarif(_log()), ())
        log = {
            "version": "2.1.0",
            "runs": [
                {"tool": {"driver": {"name": "t1"}}, "results": [_result(rule="B")]},
                {"tool": {"driver": {"name": "t2"}}, "results": [_result(rule="A")]},
            ],
        }
        self.assertEqual([f.rule_id for f in parse_sarif(log)], ["A", "B"])

    def test_output_is_independent_of_input_order(self) -> None:
        a, b = _result(rule="A", uri="x.py"), _result(rule="B", uri="a.py")
        self.assertEqual(parse_sarif(_log(a, b)), parse_sarif(_log(b, a)))

    def test_does_not_mutate_input(self) -> None:
        log = _log(_result())
        before = copy.deepcopy(log)
        parse_sarif(log)
        self.assertEqual(log, before)

    def test_to_dict_has_all_fields(self) -> None:
        f = parse_sarif(_log(_result()))[0]
        self.assertEqual(
            sorted(f.to_dict()),
            ["fingerprint", "level", "line", "message", "path", "rule_id", "tool"],
        )


class TestSarifMalformed(unittest.TestCase):
    def test_invalid_json_raises(self) -> None:
        with self.assertRaises(SarifError):
            parse_sarif("{not json")

    def test_non_object_log_raises(self) -> None:
        with self.assertRaises(SarifError):
            parse_sarif("[1, 2]")

    def test_wrong_version_raises(self) -> None:
        for version in ("2.0.0", None, 2.1):
            with self.subTest(version=version):
                log = _log(_result())
                log["version"] = version
                with self.assertRaises(SarifError):
                    parse_sarif(log)

    def test_missing_or_empty_runs_raises(self) -> None:
        for runs in (None, [], {}, "x"):
            with self.subTest(runs=runs):
                with self.assertRaises(SarifError):
                    parse_sarif({"version": "2.1.0", "runs": runs})

    def test_run_without_driver_name_raises(self) -> None:
        for tool in ({}, {"driver": {}}, {"driver": {"name": "  "}}, "tool"):
            with self.subTest(tool=tool):
                log = {"version": "2.1.0", "runs": [{"tool": tool, "results": []}]}
                with self.assertRaises(SarifError):
                    parse_sarif(log)

    def test_result_without_rule_id_raises(self) -> None:
        result = _result()
        del result["ruleId"]
        with self.assertRaises(SarifError):
            parse_sarif(_log(result))

    def test_result_without_message_text_raises(self) -> None:
        for message in (None, {}, {"text": ""}, "text"):
            with self.subTest(message=message):
                result = _result()
                result["message"] = message
                with self.assertRaises(SarifError):
                    parse_sarif(_log(result))

    def test_unknown_level_raises(self) -> None:
        with self.assertRaises(SarifError):
            parse_sarif(_log(_result(level="critical")))

    def test_bad_start_line_raises(self) -> None:
        for line in (0, -1, "3", True):
            with self.subTest(line=line):
                with self.assertRaises(SarifError):
                    parse_sarif(_log(_result(line=line)))

    def test_wrong_input_type_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_sarif(42)


class TestMerge(unittest.TestCase):
    def test_duplicates_across_tools_collapse(self) -> None:
        a = _finding(tool="toolA", level="warning")
        b = _finding(tool="toolB", level="warning")
        merged = merge_findings([a, b])
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0].tools, ("toolA", "toolB"))
        self.assertEqual(merged[0].level, "warning")

    def test_most_severe_level_is_kept(self) -> None:
        note = _finding(tool="toolA", level="note")
        error = _finding(tool="toolB", level="error")
        merged = merge_findings([note, error])
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0].level, "error")
        self.assertEqual(merged[0].fingerprint, error.fingerprint)

    def test_distinct_lines_are_not_merged(self) -> None:
        merged = merge_findings([_finding(line=1), _finding(line=2)])
        self.assertEqual(len(merged), 2)
        self.assertEqual([m.line for m in merged], [1, 2])

    def test_merge_is_order_independent(self) -> None:
        items = [_finding(tool="x"), _finding(tool="y", level="error"), _finding(rule="Q", path="b.py")]
        self.assertEqual(merge_findings(items), merge_findings(list(reversed(items))))

    def test_empty_input(self) -> None:
        self.assertEqual(merge_findings([]), ())

    def test_merged_findings_are_active_by_default(self) -> None:
        merged = merge_findings([_finding()])
        self.assertTrue(merged[0].active)
        self.assertFalse(merged[0].suppressed)
        self.assertFalse(merged[0].expired_suppression)


class TestBaseline(unittest.TestCase):
    def setUp(self) -> None:
        self.finding = merge_findings([_finding()])[0]
        self.fp = self.finding.fingerprint
        self.today = date(2024, 6, 1)

    def test_parse_valid_entries(self) -> None:
        entries = parse_baseline([{"fingerprint": self.fp, "expires": "2024-12-31", "reason": "legacy"}])
        self.assertEqual(entries[0].fingerprint, self.fp)
        self.assertEqual(entries[0].expires, date(2024, 12, 31))
        self.assertEqual(entries[0].reason, "legacy")

    def test_parse_rejects_malformed_entries(self) -> None:
        bad = [
            ["not a mapping"],
            [{"expires": "2024-12-31"}],
            [{"fingerprint": " ", "expires": "2024-12-31"}],
            [{"fingerprint": "x"}],
            [{"fingerprint": "x", "expires": "31/12/2024"}],
            [{"fingerprint": "x", "expires": "2024-02-30"}],
            [{"fingerprint": "x", "expires": "20241231"}],
            [{"fingerprint": "x", "expires": "2024-12-31", "reason": 5}],
        ]
        for entries in bad:
            with self.subTest(entries=entries):
                with self.assertRaises(BaselineError):
                    parse_baseline(entries)

    def test_active_suppression_suppresses(self) -> None:
        sup = parse_baseline([{"fingerprint": self.fp, "expires": "2024-06-01"}])
        result = apply_baseline([self.finding], sup, self.today)
        self.assertTrue(result[0].suppressed)
        self.assertFalse(result[0].active)
        self.assertFalse(result[0].expired_suppression)

    def test_expired_suppression_stays_active_and_is_flagged(self) -> None:
        sup = parse_baseline([{"fingerprint": self.fp, "expires": "2024-05-31"}])
        result = apply_baseline([self.finding], sup, self.today)
        self.assertFalse(result[0].suppressed)
        self.assertTrue(result[0].expired_suppression)
        self.assertTrue(result[0].active)

    def test_unmatched_finding_is_untouched(self) -> None:
        sup = parse_baseline([{"fingerprint": "other", "expires": "2099-01-01"}])
        result = apply_baseline([self.finding], sup, self.today)
        self.assertEqual(result, (self.finding,))

    def test_active_entry_wins_over_expired_duplicate(self) -> None:
        sup = parse_baseline(
            [
                {"fingerprint": self.fp, "expires": "2020-01-01"},
                {"fingerprint": self.fp, "expires": "2030-01-01"},
            ]
        )
        result = apply_baseline([self.finding], sup, self.today)
        self.assertTrue(result[0].suppressed)

    def test_rejects_non_date_today(self) -> None:
        with self.assertRaises(TypeError):
            apply_baseline([self.finding], [], "2024-06-01")


class TestGate(unittest.TestCase):
    def _findings(self, *levels):
        return merge_findings(
            [
                _finding(rule=f"R{i}", level=level, path=f"f{i}.py", line=i + 1)
                for i, level in enumerate(levels)
            ]
        )

    def test_default_config_fails_on_any_active_error(self) -> None:
        result = evaluate_gate(self._findings("error"), GateConfig())
        self.assertFalse(result.passed)
        self.assertEqual(result.counts["error"], 1)
        self.assertEqual(len(result.violations), 1)

    def test_no_errors_passes_default_config(self) -> None:
        result = evaluate_gate(self._findings("warning", "note"), GateConfig())
        self.assertTrue(result.passed)
        self.assertEqual(result.violations, ())

    def test_cap_at_boundary_passes_and_one_over_fails(self) -> None:
        config = GateConfig(max_error=0, max_warning=2)
        self.assertTrue(evaluate_gate(self._findings("warning", "warning"), config).passed)
        result = evaluate_gate(self._findings("warning", "warning", "warning"), config)
        self.assertFalse(result.passed)
        self.assertEqual(result.counts["warning"], 3)

    def test_none_cap_means_unlimited(self) -> None:
        config = GateConfig(max_error=None, max_warning=None, max_note=None)
        result = evaluate_gate(self._findings("error", "warning", "note", "note"), config)
        self.assertTrue(result.passed)
        self.assertEqual(result.counts, {"error": 1, "warning": 1, "note": 2, "none": 0})

    def test_suppressed_findings_do_not_count(self) -> None:
        findings = self._findings("error")
        suppressed = [
            f.__class__(**{**f.__dict__, "suppressed": True}) for f in findings
        ]
        result = evaluate_gate(suppressed, GateConfig())
        self.assertTrue(result.passed)
        self.assertEqual(result.counts["error"], 0)

    def test_negative_or_non_int_cap_rejected(self) -> None:
        for value in (-1, 1.5, True, "2"):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    GateConfig(max_warning=value)

    def test_evaluate_rejects_non_config(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_gate([], {"max_error": 0})

    def test_empty_findings_pass(self) -> None:
        self.assertTrue(evaluate_gate([], GateConfig()).passed)


class TestMarkdown(unittest.TestCase):
    def test_render_is_deterministic_and_reports_verdict(self) -> None:
        findings = merge_findings([_finding(level="error"), _finding(rule="Z", path="b.py", level="note")])
        result = evaluate_gate(findings, GateConfig())
        first = render_markdown(findings, result)
        self.assertEqual(first, render_markdown(list(reversed(findings)), result))
        self.assertIn("**Verdict:** FAIL", first)
        self.assertIn("| error | 1 |", first)
        self.assertIn("| a.py:1 | active |", first)

    def test_passing_summary_has_no_violations_section(self) -> None:
        text = render_markdown([], evaluate_gate([], GateConfig()))
        self.assertIn("**Verdict:** PASS", text)
        self.assertNotIn("## Violations", text)
        self.assertNotIn("## Findings", text)

    def test_pipe_in_message_is_escaped(self) -> None:
        findings = merge_findings([_finding(text="a|b")])
        text = render_markdown(findings, evaluate_gate(findings, GateConfig(max_error=None)))
        self.assertIn("a\\|b", text)


class TestEndToEnd(unittest.TestCase):
    def test_two_tools_dedup_then_baseline_then_gate(self) -> None:
        log_a = _log(_result(rule="R1", level="error", uri="src/x.py", line=5), tool="toolA")
        log_b = _log(_result(rule="R1", level="warning", uri="src/x.py", line=5), tool="toolB")
        findings = parse_sarif(log_a).__add__(parse_sarif(log_b))
        merged = merge_findings(findings)
        self.assertEqual(len(merged), 1)
        fp = merged[0].fingerprint
        sup = parse_baseline([{"fingerprint": fp, "expires": "2024-01-01"}])
        marked = apply_baseline(merged, sup, date(2024, 1, 2))
        result = evaluate_gate(marked, GateConfig(max_error=0))
        self.assertFalse(result.passed)
        self.assertTrue(marked[0].expired_suppression)
        self.assertEqual(result.counts["error"], 1)


if __name__ == "__main__":
    unittest.main()
