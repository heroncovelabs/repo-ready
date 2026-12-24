import copy
import datetime as dt
import hashlib
import json
import unittest

from repo_ready.sarif_gate_l23_d07 import (
    GateError,
    GateResult,
    MergedFinding,
    Suppression,
    evaluate_gate,
    load_baseline,
    merge_findings,
    render_markdown,
)
from repo_ready.sarif_normalizer_l23_d07 import (
    Finding,
    SarifError,
    normalize_level,
    parse_sarif,
)

TODAY = dt.date(2024, 6, 15)


def _log(results, tool="lint", version="2.1.0", runs=None):
    if runs is None:
        runs = [{"tool": {"driver": {"name": tool}}, "results": results}]
    return {"version": version, "$schema": "x", "runs": runs}


def _result(rule="R1", level="error", text="bad", path="src/a.py", line=3):
    result = {"ruleId": rule, "level": level, "message": {"text": text}}
    if path is not None:
        region = {} if line is None else {"startLine": line}
        result["locations"] = [
            {"physicalLocation": {"artifactLocation": {"uri": path}, "region": region}}
        ]
    return result


def _finding(tool="a", rule="R1", level="error", message="bad", path="x.py", line=1, fp=None):
    return Finding(
        tool=tool,
        rule_id=rule,
        level=level,
        message=message,
        path=path,
        line=line,
        fingerprint=fp or f"fp-{tool}-{rule}-{path}-{line}",
    )


class TestParseValid(unittest.TestCase):
    def test_single_result_fields(self) -> None:
        (finding,) = parse_sarif(_log([_result()]))
        self.assertEqual(finding.tool, "lint")
        self.assertEqual(finding.rule_id, "R1")
        self.assertEqual(finding.level, "error")
        self.assertEqual(finding.message, "bad")
        self.assertEqual(finding.path, "src/a.py")
        self.assertEqual(finding.line, 3)

    def test_fingerprint_is_sha256_of_content(self) -> None:
        (finding,) = parse_sarif(_log([_result()]))
        payload = "\x1f".join(("lint", "R1", "error", "bad", "src/a.py", "3"))
        self.assertEqual(finding.fingerprint, hashlib.sha256(payload.encode("utf-8")).hexdigest())

    def test_fingerprint_stable_across_parses(self) -> None:
        first = parse_sarif(_log([_result()]))
        second = parse_sarif(json.dumps(_log([_result()])))
        self.assertEqual(first, second)

    def test_fingerprint_changes_with_line(self) -> None:
        a = parse_sarif(_log([_result(line=3)]))[0]
        b = parse_sarif(_log([_result(line=4)]))[0]
        self.assertNotEqual(a.fingerprint, b.fingerprint)

    def test_bytes_and_text_accepted(self) -> None:
        text = json.dumps(_log([_result()]))
        self.assertEqual(parse_sarif(text), parse_sarif(text.encode("utf-8")))

    def test_missing_level_defaults_to_warning(self) -> None:
        raw = _result()
        del raw["level"]
        self.assertEqual(parse_sarif(_log([raw]))[0].level, "warning")

    def test_none_level_maps_to_note(self) -> None:
        self.assertEqual(parse_sarif(_log([_result(level="none")]))[0].level, "note")

    def test_no_location_gives_empty_path_and_zero_line(self) -> None:
        raw = _result(path=None)
        (finding,) = parse_sarif(_log([raw]))
        self.assertEqual((finding.path, finding.line), ("", 0))

    def test_location_without_region_has_line_zero(self) -> None:
        (finding,) = parse_sarif(_log([_result(line=None)]))
        self.assertEqual(finding.line, 0)

    def test_rule_id_from_rule_object(self) -> None:
        raw = {"rule": {"id": "R9"}, "message": {"text": "m"}, "level": "note"}
        (finding,) = parse_sarif(_log([raw]))
        self.assertEqual(finding.rule_id, "R9")

    def test_multi_run_findings_keep_their_tool(self) -> None:
        log = _log(
            None,
            runs=[
                {"tool": {"driver": {"name": "b"}}, "results": [_result()]},
                {"tool": {"driver": {"name": "a"}}, "results": [_result()]},
            ],
        )
        self.assertEqual([f.tool for f in parse_sarif(log)], ["a", "b"])

    def test_results_sorted_deterministically(self) -> None:
        results = [_result(path="b.py", line=1), _result(path="a.py", line=9), _result(path="a.py", line=2)]
        found = parse_sarif(_log(results))
        self.assertEqual([(f.path, f.line) for f in found], [("a.py", 2), ("a.py", 9), ("b.py", 1)])

    def test_input_order_does_not_change_output(self) -> None:
        results = [_result(path="b.py"), _result(path="a.py")]
        self.assertEqual(parse_sarif(_log(results)), parse_sarif(_log(list(reversed(results)))))

    def test_empty_results_list_is_valid(self) -> None:
        self.assertEqual(parse_sarif(_log([])), ())

    def test_missing_results_key_is_valid(self) -> None:
        self.assertEqual(parse_sarif({"version": "2.1.0", "runs": [{"tool": {"driver": {"name": "t"}}}]}), ())

    def test_to_dict_round_trip_fields(self) -> None:
        (finding,) = parse_sarif(_log([_result()]))
        self.assertEqual(sorted(finding.to_dict()), sorted(
            ["tool", "rule_id", "level", "message", "path", "line", "fingerprint"]
        ))

    def test_normalize_level_values(self) -> None:
        self.assertEqual(normalize_level(" ERROR "), "error")
        self.assertEqual(normalize_level("none"), "note")
        self.assertEqual(normalize_level(None), "warning")


class TestParseMalformed(unittest.TestCase):
    def test_invalid_json(self) -> None:
        with self.assertRaises(SarifError):
            parse_sarif("{not json")

    def test_invalid_utf8_bytes(self) -> None:
        with self.assertRaises(SarifError):
            parse_sarif(b"\xff\xfe\x00")

    def test_wrong_type_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_sarif(42)  # type: ignore[arg-type]

    def test_wrong_version(self) -> None:
        for version in ("2.0.0", None, 2.1):
            with self.subTest(version=version):
                with self.assertRaises(SarifError):
                    parse_sarif(_log([], version=version))

    def test_top_level_not_object(self) -> None:
        with self.assertRaises(SarifError):
            parse_sarif("[]")

    def test_runs_missing_or_empty(self) -> None:
        for runs in (None, [], "runs", {}):
            with self.subTest(runs=runs):
                log = {"version": "2.1.0", "runs": runs}
                with self.assertRaises(SarifError):
                    parse_sarif(log)

    def test_run_not_object(self) -> None:
        with self.assertRaises(SarifError):
            parse_sarif(_log(None, runs=["x"]))

    def test_missing_tool_driver_name(self) -> None:
        bad_runs = [
            [{"results": []}],
            [{"tool": {}, "results": []}],
            [{"tool": {"driver": {}}, "results": []}],
            [{"tool": {"driver": {"name": "  "}}, "results": []}],
        ]
        for runs in bad_runs:
            with self.subTest(runs=runs):
                with self.assertRaises(SarifError):
                    parse_sarif(_log(None, runs=runs))

    def test_results_not_list(self) -> None:
        with self.assertRaises(SarifError):
            parse_sarif(_log({"ruleId": "R1"}))

    def test_result_missing_rule_id(self) -> None:
        raw = _result()
        del raw["ruleId"]
        with self.assertRaises(SarifError):
            parse_sarif(_log([raw]))

    def test_result_missing_message(self) -> None:
        for message in (None, {}, {"text": ""}, {"text": 5}):
            with self.subTest(message=message):
                raw = _result()
                raw["message"] = message
                with self.assertRaises(SarifError):
                    parse_sarif(_log([raw]))

    def test_unknown_level_fails_closed(self) -> None:
        with self.assertRaises(SarifError):
            parse_sarif(_log([_result(level="critical")]))

    def test_non_string_level_fails_closed(self) -> None:
        with self.assertRaises(SarifError):
            normalize_level(3)

    def test_bad_start_line(self) -> None:
        for line in (-1, "3", True, 1.5):
            with self.subTest(line=line):
                raw = _result()
                raw["locations"][0]["physicalLocation"]["region"] = {"startLine": line}
                with self.assertRaises(SarifError):
                    parse_sarif(_log([raw]))

    def test_non_mapping_result(self) -> None:
        with self.assertRaises(SarifError):
            parse_sarif(_log(["R1"]))

    def test_mapping_input_is_not_mutated(self) -> None:
        log = _log([_result()])
        before = copy.deepcopy(log)
        parse_sarif(log)
        self.assertEqual(log, before)


class TestMerge(unittest.TestCase):
    def test_same_defect_from_two_tools_collapses(self) -> None:
        merged = merge_findings(
            [
                _finding(tool="b", fp="f2"),
                _finding(tool="a", fp="f1"),
            ]
        )
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0].tools, ("a", "b"))
        self.assertEqual(merged[0].fingerprints, ("f1", "f2"))

    def test_most_severe_level_wins(self) -> None:
        merged = merge_findings(
            [_finding(tool="a", level="note"), _finding(tool="b", level="error")]
        )
        self.assertEqual(merged[0].level, "error")

    def test_different_lines_stay_separate(self) -> None:
        merged = merge_findings([_finding(line=1), _finding(line=2)])
        self.assertEqual([m.line for m in merged], [1, 2])

    def test_different_messages_stay_separate(self) -> None:
        merged = merge_findings([_finding(message="a"), _finding(message="b")])
        self.assertEqual(len(merged), 2)

    def test_output_sorted_by_path_then_rule(self) -> None:
        merged = merge_findings(
            [_finding(path="b.py", rule="A"), _finding(path="a.py", rule="Z"), _finding(path="a.py", rule="B")]
        )
        self.assertEqual([(m.path, m.rule_id) for m in merged], [("a.py", "B"), ("a.py", "Z"), ("b.py", "A")])

    def test_empty_input(self) -> None:
        self.assertEqual(merge_findings([]), ())

    def test_non_finding_rejected(self) -> None:
        with self.assertRaises(GateError):
            merge_findings([{"rule_id": "R1"}])  # type: ignore[list-item]

    def test_merged_to_dict(self) -> None:
        merged = merge_findings([_finding(tool="a", fp="f1")])[0]
        self.assertEqual(merged.to_dict()["tools"], ["a"])


class TestBaseline(unittest.TestCase):
    def test_none_is_empty(self) -> None:
        self.assertEqual(load_baseline(None), ())

    def test_entries_parsed_and_sorted(self) -> None:
        suppressions = load_baseline(
            [
                {"fingerprint": "zz", "expires": "2025-01-01", "reason": " later "},
                {"fingerprint": "aa", "expires": "2024-01-01"},
            ]
        )
        self.assertEqual([s.fingerprint for s in suppressions], ["aa", "zz"])
        self.assertEqual(suppressions[1].reason, "later")
        self.assertEqual(suppressions[0].reason, "")
        self.assertEqual(suppressions[0].expires, dt.date(2024, 1, 1))

    def test_malformed_entries_rejected(self) -> None:
        bad = [
            "aa",
            {"expires": "2025-01-01"},
            {"fingerprint": "  ", "expires": "2025-01-01"},
            {"fingerprint": "aa"},
            {"fingerprint": "aa", "expires": "2025-02-30"},
            {"fingerprint": "aa", "expires": "15/06/2025"},
            {"fingerprint": "aa", "expires": dt.date(2025, 1, 1)},
            {"fingerprint": "aa", "expires": "2025-01-01", "reason": 3},
        ]
        for entry in bad:
            with self.subTest(entry=entry):
                with self.assertRaises(GateError):
                    load_baseline([entry])

    def test_duplicate_fingerprint_rejected(self) -> None:
        entry = {"fingerprint": "aa", "expires": "2025-01-01"}
        with self.assertRaises(GateError):
            load_baseline([entry, dict(entry)])

    def test_string_baseline_rejected(self) -> None:
        with self.assertRaises(GateError):
            load_baseline("aa")  # type: ignore[arg-type]


class TestGateSuppression(unittest.TestCase):
    def test_active_suppression_hides_finding(self) -> None:
        findings = [_finding(fp="f1")]
        baseline = load_baseline([{"fingerprint": "f1", "expires": "2024-06-15"}])
        result = evaluate_gate(findings, baseline, today=TODAY, caps={"error": 0})
        self.assertTrue(result.passed)
        self.assertEqual(result.active, ())
        self.assertEqual(len(result.suppressed), 1)
        self.assertEqual(result.expired, ())

    def test_expired_suppression_fails_gate_as_active(self) -> None:
        findings = [_finding(fp="f1")]
        baseline = load_baseline([{"fingerprint": "f1", "expires": "2024-06-14"}])
        result = evaluate_gate(findings, baseline, today=TODAY)
        self.assertFalse(result.passed)
        self.assertEqual(len(result.active), 1)
        self.assertEqual(result.suppressed, ())
        self.assertEqual(len(result.expired), 1)
        self.assertEqual(
            result.violations,
            ("expired suppression for R1 at x.py:1", "error count 1 exceeds cap 0"),
        )

    def test_expired_warning_fails_only_with_zero_cap(self) -> None:
        findings = [_finding(level="warning", fp="f1")]
        baseline = load_baseline([{"fingerprint": "f1", "expires": "2020-01-01"}])
        result = evaluate_gate(findings, baseline, today=TODAY, caps={"warning": 5})
        self.assertFalse(result.passed)
        self.assertEqual(len(result.violations), 1)
        self.assertTrue(result.violations[0].startswith("expired suppression"))

    def test_any_live_match_wins_over_expired(self) -> None:
        findings = [_finding(tool="a", fp="old"), _finding(tool="b", fp="new")]
        baseline = load_baseline(
            [
                {"fingerprint": "old", "expires": "2020-01-01"},
                {"fingerprint": "new", "expires": "2030-01-01"},
            ]
        )
        result = evaluate_gate(findings, baseline, today=TODAY)
        self.assertTrue(result.passed)
        self.assertEqual(len(result.suppressed), 1)

    def test_suppression_expiring_today_is_active(self) -> None:
        findings = [_finding(fp="f1")]
        baseline = load_baseline([{"fingerprint": "f1", "expires": "2024-06-15"}])
        self.assertTrue(evaluate_gate(findings, baseline, today=TODAY).passed)

    def test_unmatched_suppression_is_ignored(self) -> None:
        baseline = load_baseline([{"fingerprint": "gone", "expires": "2020-01-01"}])
        result = evaluate_gate([_finding(fp="f1")], baseline, today=TODAY, caps={"error": 1})
        self.assertTrue(result.passed)
        self.assertEqual(result.expired, ())

    def test_today_must_be_date(self) -> None:
        for today in ("2024-06-15", dt.datetime(2024, 6, 15)):
            with self.subTest(today=today):
                with self.assertRaises(GateError):
                    evaluate_gate([], today=today)  # type: ignore[arg-type]

    def test_baseline_entries_must_be_suppressions(self) -> None:
        with self.assertRaises(GateError):
            evaluate_gate([], [{"fingerprint": "f"}], today=TODAY)  # type: ignore[list-item]


class TestGateThresholds(unittest.TestCase):
    def test_default_caps_fail_on_any_error(self) -> None:
        result = evaluate_gate([_finding(level="error")], today=TODAY)
        self.assertFalse(result.passed)
        self.assertEqual(result.violations, ("error count 1 exceeds cap 0",))

    def test_default_caps_allow_warnings_and_notes(self) -> None:
        findings = [_finding(level="warning"), _finding(level="note", rule="R2")]
        result = evaluate_gate(findings, today=TODAY)
        self.assertTrue(result.passed)
        self.assertEqual(result.counts, {"error": 0, "warning": 1, "note": 1})

    def test_cap_boundary_is_inclusive(self) -> None:
        findings = [_finding(level="warning", line=i) for i in range(1, 4)]
        self.assertTrue(evaluate_gate(findings, today=TODAY, caps={"warning": 3}).passed)
        result = evaluate_gate(findings, today=TODAY, caps={"warning": 2})
        self.assertFalse(result.passed)
        self.assertEqual(result.violations, ("warning count 3 exceeds cap 2",))

    def test_none_cap_is_unlimited(self) -> None:
        findings = [_finding(level="error", line=i) for i in range(1, 6)]
        self.assertTrue(evaluate_gate(findings, today=TODAY, caps={"error": None}).passed)

    def test_empty_findings_pass(self) -> None:
        result = evaluate_gate([], today=TODAY)
        self.assertTrue(result.passed)
        self.assertEqual(result.counts, {"error": 0, "warning": 0, "note": 0})

    def test_invalid_caps_rejected(self) -> None:
        for caps in ({"critical": 1}, {"error": -1}, {"error": True}, {"error": 1.5}, [("error", 1)]):
            with self.subTest(caps=caps):
                with self.assertRaises(GateError):
                    evaluate_gate([], today=TODAY, caps=caps)  # type: ignore[arg-type]

    def test_result_to_dict(self) -> None:
        result = evaluate_gate([_finding(level="note")], today=TODAY)
        data = result.to_dict()
        self.assertTrue(data["passed"])
        self.assertEqual(data["counts"]["note"], 1)
        self.assertEqual(data["violations"], [])
        self.assertIsInstance(result, GateResult)

    def test_merged_level_drives_count(self) -> None:
        findings = [_finding(tool="a", level="note"), _finding(tool="b", level="error")]
        result = evaluate_gate(findings, today=TODAY)
        self.assertFalse(result.passed)
        self.assertEqual(result.counts["error"], 1)
        self.assertEqual(result.counts["note"], 0)


class TestMarkdown(unittest.TestCase):
    def test_passing_summary(self) -> None:
        text = render_markdown(evaluate_gate([_finding(level="warning")], today=TODAY))
        self.assertEqual(
            text,
            "# SARIF gate summary\n\n"
            "**Status:** PASS\n\n"
            "| Level | Active |\n"
            "| --- | ---: |\n"
            "| error | 0 |\n"
            "| warning | 1 |\n"
            "| note | 0 |\n\n"
            "Suppressed: 0\n"
            "Expired suppressions: 0\n\n"
            "## Active findings\n\n"
            "- [warning] R1 at x.py:1: bad\n",
        )

    def test_failing_summary_lists_violations(self) -> None:
        findings = [_finding(level="error", path="", line=0)]
        text = render_markdown(evaluate_gate(findings, today=TODAY))
        self.assertIn("**Status:** FAIL", text)
        self.assertIn("- [error] R1 at (no location): bad", text)
        self.assertIn("## Violations\n\n- error count 1 exceeds cap 0\n", text)

    def test_deterministic(self) -> None:
        findings = [_finding(line=2), _finding(line=1, level="note")]
        baseline = load_baseline([{"fingerprint": "zz", "expires": "2020-01-01"}])
        first = render_markdown(evaluate_gate(findings, baseline, today=TODAY))
        second = render_markdown(evaluate_gate(list(reversed(findings)), baseline, today=TODAY))
        self.assertEqual(first, second)

    def test_rejects_non_result(self) -> None:
        with self.assertRaises(GateError):
            render_markdown({"passed": True})  # type: ignore[arg-type]


class TestEndToEnd(unittest.TestCase):
    def test_two_tools_merge_suppress_and_gate(self) -> None:
        log_a = _log([_result(rule="SEC1", level="error", path="app.py", line=7)], tool="scanA")
        log_b = _log(
            [
                _result(rule="SEC1", level="error", path="app.py", line=7),
                _result(rule="STY2", level="note", path="app.py", line=9),
            ],
            tool="scanB",
        )
        findings = parse_sarif(log_a) + parse_sarif(log_b)
        fp = parse_sarif(log_a)[0].fingerprint
        baseline = load_baseline([{"fingerprint": fp, "expires": "2025-01-01", "reason": "accepted"}])
        result = evaluate_gate(findings, baseline, today=TODAY)
        self.assertTrue(result.passed)
        self.assertEqual(len(result.suppressed), 1)
        self.assertEqual(result.suppressed[0].tools, ("scanA", "scanB"))
        self.assertEqual([f.rule_id for f in result.active], ["STY2"])
        self.assertEqual(result.counts, {"error": 0, "warning": 0, "note": 1})


if __name__ == "__main__":
    unittest.main()
