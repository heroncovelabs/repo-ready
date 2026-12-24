import datetime as dt
import json
import unittest

from repo_ready.sarif_gate_l23_a07 import (
    Suppression,
    apply_suppressions,
    deduplicate,
    evaluate_gate,
    parse_suppressions,
    render_markdown,
)
from repo_ready.sarif_normalizer_l23_a07 import (
    NormalizedFinding,
    SarifError,
    fingerprint_for,
    normalize_level,
    parse_sarif,
)

TODAY = dt.date(2024, 6, 15)


def _log(results, tool="lint", version="2.1.0", runs=None):
    if runs is None:
        runs = [{"tool": {"driver": {"name": tool}}, "results": results}]
    return {"version": version, "runs": runs}


def _result(rule="R1", text="bad thing", level=None, uri=None, line=None):
    item = {"ruleId": rule, "message": {"text": text}}
    if level is not None:
        item["level"] = level
    if uri is not None:
        region = {} if line is None else {"startLine": line}
        item["locations"] = [
            {"physicalLocation": {"artifactLocation": {"uri": uri}, "region": region}}
        ]
    return item


def _finding(tool="a", rule="R1", level="error", message="m", uri="x.py", line=1):
    fp = fingerprint_for(tool, rule, level, message, uri, line)
    return NormalizedFinding(tool, rule, level, message, uri, line, fp)


class TestParseSarif(unittest.TestCase):
    def test_basic_result_is_normalized(self) -> None:
        log = _log([_result("R1", "bad", "error", "src/a.py", 7)], tool="ruff")
        (finding,) = parse_sarif(log)
        self.assertEqual(finding.tool, "ruff")
        self.assertEqual(finding.rule_id, "R1")
        self.assertEqual(finding.level, "error")
        self.assertEqual(finding.message, "bad")
        self.assertEqual(finding.uri, "src/a.py")
        self.assertEqual(finding.line, 7)
        self.assertEqual(
            finding.fingerprint,
            fingerprint_for("ruff", "R1", "error", "bad", "src/a.py", 7),
        )

    def test_json_text_is_accepted(self) -> None:
        text = json.dumps(_log([_result("R1", "bad")]))
        (finding,) = parse_sarif(text)
        self.assertEqual(finding.level, "warning")

    def test_missing_level_defaults_to_warning(self) -> None:
        (finding,) = parse_sarif(_log([_result("R1", "bad")]))
        self.assertEqual(finding.level, "warning")
        self.assertEqual(finding.uri, "")
        self.assertEqual(finding.line, 0)

    def test_results_are_sorted_deterministically(self) -> None:
        results = [
            _result("R2", "b", "note", "z.py", 1),
            _result("R1", "a", "error", "a.py", 9),
            _result("R1", "a", "error", "a.py", 2),
        ]
        ordered = parse_sarif(_log(results))
        self.assertEqual([(f.uri, f.line) for f in ordered], [("a.py", 2), ("a.py", 9), ("z.py", 1)])
        self.assertEqual(parse_sarif(_log(list(reversed(results)))), ordered)

    def test_empty_results_yield_empty_tuple(self) -> None:
        self.assertEqual(parse_sarif(_log([])), ())

    def test_multiple_runs_are_merged(self) -> None:
        runs = [
            {"tool": {"driver": {"name": "a"}}, "results": [_result("R1", "x")]},
            {"tool": {"driver": {"name": "b"}}, "results": [_result("R1", "x")]},
        ]
        findings = parse_sarif(_log(None, runs=runs))
        self.assertEqual(sorted(f.tool for f in findings), ["a", "b"])

    def test_run_without_results_key_is_empty(self) -> None:
        runs = [{"tool": {"driver": {"name": "a"}}}]
        self.assertEqual(parse_sarif(_log(None, runs=runs)), ())

    def test_backslash_uri_is_normalized_to_slashes(self) -> None:
        (finding,) = parse_sarif(_log([_result("R1", "x", "note", "pkg\\mod.py", 3)]))
        self.assertEqual(finding.uri, "pkg/mod.py")

    def test_fingerprint_ignores_result_order_and_tool_is_part_of_it(self) -> None:
        a = parse_sarif(_log([_result("R1", "x")], tool="a"))[0]
        b = parse_sarif(_log([_result("R1", "x")], tool="b"))[0]
        self.assertNotEqual(a.fingerprint, b.fingerprint)
        self.assertEqual(len(a.fingerprint), 64)

    def test_to_dict_round_trip_keys(self) -> None:
        (finding,) = parse_sarif(_log([_result("R1", "x", "note", "a.py", 4)]))
        self.assertEqual(
            sorted(finding.to_dict()),
            ["fingerprint", "level", "line", "message", "rule_id", "tool", "uri"],
        )


class TestMalformedSarif(unittest.TestCase):
    def test_invalid_json_text_fails_closed(self) -> None:
        with self.assertRaises(SarifError):
            parse_sarif("{not json")

    def test_wrong_version_fails(self) -> None:
        for version in ("2.0.0", None, 2.1):
            with self.subTest(version=version):
                with self.assertRaises(SarifError):
                    parse_sarif(_log([], version=version))

    def test_missing_or_empty_runs_fail(self) -> None:
        with self.assertRaises(SarifError):
            parse_sarif({"version": "2.1.0"})
        with self.assertRaises(SarifError):
            parse_sarif(_log(None, runs=[]))

    def test_non_mapping_document_fails(self) -> None:
        with self.assertRaises(SarifError):
            parse_sarif([1, 2])

    def test_missing_tool_name_fails(self) -> None:
        runs = [{"tool": {"driver": {}}, "results": []}]
        with self.assertRaises(SarifError):
            parse_sarif(_log(None, runs=runs))

    def test_results_must_be_array(self) -> None:
        runs = [{"tool": {"driver": {"name": "a"}}, "results": {"ruleId": "R1"}}]
        with self.assertRaises(SarifError):
            parse_sarif(_log(None, runs=runs))

    def test_result_missing_rule_or_message_fails(self) -> None:
        bad = [
            {"message": {"text": "x"}},
            {"ruleId": "", "message": {"text": "x"}},
            {"ruleId": "R1"},
            {"ruleId": "R1", "message": {"text": "   "}},
        ]
        for item in bad:
            with self.subTest(item=item):
                with self.assertRaises(SarifError):
                    parse_sarif(_log([item]))

    def test_invalid_level_fails(self) -> None:
        with self.assertRaises(SarifError):
            parse_sarif(_log([_result("R1", "x", "fatal")]))

    def test_bad_start_line_fails(self) -> None:
        for line in (-1, True, "3"):
            with self.subTest(line=line):
                item = _result("R1", "x", "note", "a.py")
                item["locations"][0]["physicalLocation"]["region"] = {"startLine": line}
                with self.assertRaises(SarifError):
                    parse_sarif(_log([item]))

    def test_normalize_level_accepts_known_levels_only(self) -> None:
        self.assertEqual(normalize_level(" ERROR "), "error")
        self.assertEqual(normalize_level(None), "warning")
        with self.assertRaises(SarifError):
            normalize_level(3)


class TestDeduplicate(unittest.TestCase):
    def test_same_defect_from_two_tools_collapses_to_smallest_tool(self) -> None:
        a = _finding(tool="zeta", rule="R1", uri="x.py", line=3)
        b = _finding(tool="alpha", rule="R1", uri="x.py", line=3)
        result = deduplicate([a, b])
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0].tool, "alpha")
        self.assertEqual(result[0].fingerprint, b.fingerprint)

    def test_different_lines_are_not_merged(self) -> None:
        result = deduplicate([_finding(line=1), _finding(line=2)])
        self.assertEqual(len(result), 2)

    def test_mapping_inputs_are_accepted(self) -> None:
        item = _finding().to_dict()
        self.assertEqual(deduplicate([item, item]), (_finding(),))

    def test_empty_input(self) -> None:
        self.assertEqual(deduplicate([]), ())

    def test_non_sequence_rejected(self) -> None:
        with self.assertRaises(TypeError):
            deduplicate("abc")

    def test_missing_field_in_mapping_fails(self) -> None:
        with self.assertRaises(SarifError):
            deduplicate([{"tool": "a"}])


class TestSuppressions(unittest.TestCase):
    def test_valid_entries_parse(self) -> None:
        (entry,) = parse_suppressions(
            [{"fingerprint": " abc ", "expires": "2024-12-31", "reason": "legacy"}]
        )
        self.assertEqual(entry, Suppression("abc", dt.date(2024, 12, 31), "legacy"))

    def test_malformed_entries_fail(self) -> None:
        bad = [
            {"expires": "2024-12-31"},
            {"fingerprint": "", "expires": "2024-12-31"},
            {"fingerprint": "abc"},
            {"fingerprint": "abc", "expires": "31/12/2024"},
            {"fingerprint": "abc", "expires": "2024-02-30"},
            {"fingerprint": "abc", "expires": "2024-12-31", "reason": 5},
        ]
        for entry in bad:
            with self.subTest(entry=entry):
                with self.assertRaises(SarifError):
                    parse_suppressions([entry])

    def test_non_list_fails(self) -> None:
        with self.assertRaises(SarifError):
            parse_suppressions({"fingerprint": "a"})

    def test_empty_list_is_fine(self) -> None:
        self.assertEqual(parse_suppressions([]), ())


class TestApplySuppressions(unittest.TestCase):
    def test_active_suppression_hides_finding(self) -> None:
        f = _finding()
        sup = Suppression(f.fingerprint, dt.date(2024, 7, 1))
        active, suppressed, expired = apply_suppressions([f], [sup], TODAY)
        self.assertEqual(active, ())
        self.assertEqual(suppressed, (f,))
        self.assertEqual(expired, ())

    def test_expiry_day_is_still_active_suppression(self) -> None:
        f = _finding()
        sup = Suppression(f.fingerprint, TODAY)
        active, suppressed, _ = apply_suppressions([f], [sup], TODAY)
        self.assertEqual(active, ())
        self.assertEqual(suppressed, (f,))

    def test_expired_suppression_leaves_finding_active(self) -> None:
        f = _finding()
        sup = Suppression(f.fingerprint, dt.date(2024, 6, 14))
        active, suppressed, expired = apply_suppressions([f], [sup], TODAY)
        self.assertEqual(active, (f,))
        self.assertEqual(suppressed, ())
        self.assertEqual(expired, (f,))

    def test_unmatched_finding_stays_active(self) -> None:
        f = _finding()
        active, suppressed, expired = apply_suppressions([f], [], TODAY)
        self.assertEqual((active, suppressed, expired), ((f,), (), ()))

    def test_today_must_be_a_date(self) -> None:
        with self.assertRaises(TypeError):
            apply_suppressions([], [], "2024-06-15")


class TestEvaluateGate(unittest.TestCase):
    def test_no_findings_passes(self) -> None:
        result = evaluate_gate([])
        self.assertTrue(result.passed)
        self.assertEqual(result.counts, {"error": 0, "warning": 0, "note": 0})
        self.assertEqual(result.failures, ())

    def test_at_cap_passes(self) -> None:
        active = [_finding(level="error", line=i) for i in range(2)]
        result = evaluate_gate(active, {"error": 2})
        self.assertTrue(result.passed)
        self.assertEqual(result.counts["error"], 2)

    def test_over_cap_fails_with_message(self) -> None:
        active = [_finding(level="error", line=i) for i in range(3)]
        result = evaluate_gate(active, {"error": 2})
        self.assertFalse(result.passed)
        self.assertEqual(
            result.failures, ("error: 3 active finding(s) exceed cap 2",)
        )

    def test_missing_cap_defaults_to_zero(self) -> None:
        result = evaluate_gate([_finding(level="note")])
        self.assertFalse(result.passed)
        self.assertEqual(result.caps, {"error": 0, "warning": 0, "note": 0})

    def test_warning_cap_independent_of_error_cap(self) -> None:
        active = [_finding(level="warning", line=1), _finding(level="warning", line=2)]
        self.assertTrue(evaluate_gate(active, {"warning": 2, "error": 0}).passed)
        self.assertFalse(evaluate_gate(active, {"warning": 1}).passed)

    def test_invalid_caps_rejected(self) -> None:
        for caps in ({"fatal": 1}, {"error": -1}, {"error": True}, {"error": 1.5}):
            with self.subTest(caps=caps):
                with self.assertRaises(ValueError):
                    evaluate_gate([], caps)


class TestRenderMarkdown(unittest.TestCase):
    def test_pass_summary_is_exact(self) -> None:
        result = evaluate_gate([], {"error": 0})
        text = render_markdown(result, [], [], [])
        self.assertEqual(
            text,
            "# SARIF gate summary\n\n"
            "Status: PASS\n\n"
            "| Level | Active | Cap |\n"
            "| --- | ---: | ---: |\n"
            "| error | 0 | 0 |\n"
            "| warning | 0 | 0 |\n"
            "| note | 0 | 0 |\n\n"
            "Suppressed: 0\n"
            "Expired suppressions (active): 0\n",
        )

    def test_fail_summary_lists_failures_and_findings(self) -> None:
        active = [_finding(level="error", uri="a.py", line=4, message="boom")]
        result = evaluate_gate(active, {"error": 0})
        text = render_markdown(result, active, [], [])
        self.assertIn("Status: FAIL", text)
        self.assertIn("- error: 1 active finding(s) exceed cap 0", text)
        self.assertIn("- [error] `R1` a.py:4 boom", text)

    def test_rendering_is_deterministic(self) -> None:
        active = [_finding(line=9), _finding(line=2)]
        result = evaluate_gate(active, {"warning": 0})
        self.assertEqual(
            render_markdown(result, active),
            render_markdown(result, list(reversed(active))),
        )


class TestEndToEnd(unittest.TestCase):
    def test_pipeline_with_two_tools_and_expired_baseline(self) -> None:
        lint = _log([_result("R1", "dup", "error", "a.py", 1)], tool="alpha")
        typed = _log([_result("R1", "dup", "error", "a.py", 1)], tool="beta")
        findings = deduplicate(parse_sarif(lint) + parse_sarif(typed))
        self.assertEqual(len(findings), 1)
        expired = parse_suppressions(
            [{"fingerprint": findings[0].fingerprint, "expires": "2024-01-01"}]
        )
        active, suppressed, expired_hits = apply_suppressions(findings, expired, TODAY)
        self.assertEqual(len(active), 1)
        self.assertEqual(suppressed, ())
        self.assertEqual(len(expired_hits), 1)
        self.assertFalse(evaluate_gate(active, {"error": 0}).passed)


if __name__ == "__main__":
    unittest.main()
