import copy
import datetime as dt
import hashlib
import json
import unittest

from repo_ready.sarif_gate_l23_b07 import (
    DEFAULT_THRESHOLDS,
    GateConfigError,
    evaluate_gate,
    merge_findings,
    parse_baseline,
    render_markdown,
    triage,
)
from repo_ready.sarif_normalizer_l23_b07 import Finding, SarifError, fingerprint_for, parse_sarif

TODAY = dt.date(2024, 6, 15)


def _result(rule="R1", level="error", text="bad", uri="a.py", line=3):
    result = {"ruleId": rule, "message": {"text": text}}
    if level is not None:
        result["level"] = level
    if uri is not None:
        result["locations"] = [
            {"physicalLocation": {"artifactLocation": {"uri": uri}, "region": {"startLine": line}}}
        ]
    return result


def _log(tool="toolA", results=None):
    return {
        "version": "2.1.0",
        "runs": [{"tool": {"driver": {"name": tool}}, "results": results or []}],
    }


def _finding(rule="R1", level="error", text="bad", uris=("a.py",), tool="toolA"):
    return Finding(
        tool=tool,
        rule_id=rule,
        level=level,
        message=text,
        uris=tuple(uris),
        line=0,
        fingerprint=fingerprint_for(tool, rule, level, text, tuple(uris)),
    )


class TestParseSarif(unittest.TestCase):
    def test_single_result_is_normalized(self) -> None:
        (finding,) = parse_sarif(_log(results=[_result()]))
        self.assertEqual(finding.tool, "toolA")
        self.assertEqual(finding.rule_id, "R1")
        self.assertEqual(finding.level, "error")
        self.assertEqual(finding.message, "bad")
        self.assertEqual(finding.uris, ("a.py",))
        self.assertEqual(finding.line, 3)

    def test_fingerprint_is_sha256_of_content(self) -> None:
        (finding,) = parse_sarif(_log(results=[_result()]))
        expected = hashlib.sha256(b"toolA\x00R1\x00error\x00bad\x00a.py").hexdigest()
        self.assertEqual(finding.fingerprint, expected)

    def test_fingerprint_ignores_line_number(self) -> None:
        (first,) = parse_sarif(_log(results=[_result(line=3)]))
        (second,) = parse_sarif(_log(results=[_result(line=90)]))
        self.assertEqual(first.fingerprint, second.fingerprint)

    def test_missing_level_defaults_to_warning(self) -> None:
        (finding,) = parse_sarif(_log(results=[_result(level=None)]))
        self.assertEqual(finding.level, "warning")

    def test_missing_locations_gives_no_uris_and_line_zero(self) -> None:
        (finding,) = parse_sarif(_log(results=[_result(uri=None)]))
        self.assertEqual(finding.uris, ())
        self.assertEqual(finding.line, 0)

    def test_uris_are_sorted_and_unique(self) -> None:
        result = _result()
        result["locations"] = [
            {"physicalLocation": {"artifactLocation": {"uri": u}}} for u in ("z.py", "a.py", "z.py")
        ]
        (finding,) = parse_sarif(_log(results=[result]))
        self.assertEqual(finding.uris, ("a.py", "z.py"))

    def test_str_bytes_and_mapping_inputs_agree(self) -> None:
        log = _log(results=[_result()])
        text = json.dumps(log)
        self.assertEqual(parse_sarif(text), parse_sarif(text.encode("utf-8")))
        self.assertEqual(parse_sarif(text), parse_sarif(log))

    def test_run_without_results_is_empty(self) -> None:
        self.assertEqual(parse_sarif(_log()), ())

    def test_results_keep_document_order(self) -> None:
        findings = parse_sarif(_log(results=[_result(rule="B"), _result(rule="A")]))
        self.assertEqual([f.rule_id for f in findings], ["B", "A"])

    def test_to_dict_fields(self) -> None:
        (finding,) = parse_sarif(_log(results=[_result()]))
        self.assertEqual(finding.to_dict()["uris"], ["a.py"])
        self.assertEqual(set(finding.to_dict()), {
            "tool", "rule_id", "level", "message", "uris", "line", "fingerprint",
        })


class TestMalformedSarif(unittest.TestCase):
    def assertRejected(self, source):
        with self.assertRaises(SarifError):
            parse_sarif(source)

    def test_invalid_json_text(self) -> None:
        self.assertRejected("{not json")

    def test_invalid_utf8_bytes(self) -> None:
        self.assertRejected(b"\xff\xfe\x00")

    def test_root_must_be_object(self) -> None:
        self.assertRejected("[]")
        self.assertRejected(42)

    def test_wrong_version(self) -> None:
        log = _log(results=[_result()])
        log["version"] = "2.0.0"
        self.assertRejected(log)

    def test_missing_version(self) -> None:
        log = _log()
        del log["version"]
        self.assertRejected(log)

    def test_runs_missing_or_empty(self) -> None:
        self.assertRejected({"version": "2.1.0"})
        self.assertRejected({"version": "2.1.0", "runs": []})
        self.assertRejected({"version": "2.1.0", "runs": "x"})

    def test_run_must_be_object(self) -> None:
        self.assertRejected({"version": "2.1.0", "runs": ["x"]})

    def test_driver_name_required(self) -> None:
        log = _log()
        del log["runs"][0]["tool"]["driver"]["name"]
        self.assertRejected(log)
        log = _log(tool="   ")
        self.assertRejected(log)

    def test_tool_driver_required(self) -> None:
        log = _log()
        del log["runs"][0]["tool"]
        self.assertRejected(log)

    def test_results_must_be_list(self) -> None:
        log = _log()
        log["runs"][0]["results"] = {}
        self.assertRejected(log)

    def test_result_must_be_object(self) -> None:
        self.assertRejected(_log(results=["R1"]))

    def test_rule_id_required(self) -> None:
        result = _result()
        del result["ruleId"]
        self.assertRejected(_log(results=[result]))
        self.assertRejected(_log(results=[_result(rule="  ")]))

    def test_message_text_required(self) -> None:
        result = _result()
        result["message"] = {}
        self.assertRejected(_log(results=[result]))
        self.assertRejected(_log(results=[_result(text="")]))

    def test_unknown_level_rejected(self) -> None:
        self.assertRejected(_log(results=[_result(level="critical")]))

    def test_locations_must_be_list_of_physical_locations(self) -> None:
        result = _result()
        result["locations"] = "a.py"
        self.assertRejected(_log(results=[result]))
        result = _result()
        result["locations"] = [{"logicalLocation": {}}]
        self.assertRejected(_log(results=[result]))


class TestMerge(unittest.TestCase):
    def test_duplicates_across_tools_collapse_to_most_severe(self) -> None:
        tool_a = [_finding(level="warning", tool="toolA")]
        tool_b = [_finding(level="error", tool="toolB")]
        merged = merge_findings(tool_a, tool_b)
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0].level, "error")
        self.assertEqual(merged[0].tool, "toolB")

    def test_equal_severity_keeps_alphabetically_first_tool(self) -> None:
        merged = merge_findings([_finding(tool="zeta")], [_finding(tool="alpha")])
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0].tool, "alpha")

    def test_different_uri_is_not_a_duplicate(self) -> None:
        merged = merge_findings([_finding(uris=("a.py",)), _finding(uris=("b.py",))])
        self.assertEqual(len(merged), 2)

    def test_output_sorted_by_severity_then_rule(self) -> None:
        merged = merge_findings(
            [_finding(rule="Z", level="note"), _finding(rule="B", level="warning"),
             _finding(rule="A", level="error")]
        )
        self.assertEqual([f.rule_id for f in merged], ["A", "B", "Z"])

    def test_empty_input(self) -> None:
        self.assertEqual(merge_findings(), ())
        self.assertEqual(merge_findings([]), ())

    def test_non_finding_rejected(self) -> None:
        with self.assertRaises(TypeError):
            merge_findings(["not a finding"])


class TestParseBaseline(unittest.TestCase):
    def test_valid_entries(self) -> None:
        (sup,) = parse_baseline([{"fingerprint": " abc ", "expires": "2024-07-01", "reason": "ok"}])
        self.assertEqual(sup.fingerprint, "abc")
        self.assertEqual(sup.expires, dt.date(2024, 7, 1))
        self.assertEqual(sup.reason, "ok")

    def test_empty_baseline(self) -> None:
        self.assertEqual(parse_baseline([]), ())

    def test_invalid_date_rejected(self) -> None:
        for value in ("2024-13-01", "2024/07/01", "tomorrow", None, 20240701):
            with self.subTest(value=value):
                with self.assertRaises(GateConfigError):
                    parse_baseline([{"fingerprint": "abc", "expires": value}])

    def test_fingerprint_required(self) -> None:
        for entry in ({"expires": "2024-07-01"}, {"fingerprint": " ", "expires": "2024-07-01"}):
            with self.subTest(entry=entry):
                with self.assertRaises(GateConfigError):
                    parse_baseline([entry])

    def test_duplicate_fingerprint_rejected(self) -> None:
        entry = {"fingerprint": "abc", "expires": "2024-07-01"}
        with self.assertRaises(GateConfigError):
            parse_baseline([entry, copy.deepcopy(entry)])

    def test_non_list_rejected(self) -> None:
        with self.assertRaises(GateConfigError):
            parse_baseline({"fingerprint": "abc"})


class TestTriage(unittest.TestCase):
    def _sup(self, finding, expires):
        return parse_baseline([{"fingerprint": finding.fingerprint, "expires": expires}])

    def test_unsuppressed_finding_is_active(self) -> None:
        result = triage([_finding()], [], TODAY)
        self.assertEqual(len(result.active), 1)
        self.assertEqual(result.suppressed, ())
        self.assertEqual(result.expired, ())

    def test_future_suppression_hides_finding(self) -> None:
        finding = _finding()
        result = triage([finding], self._sup(finding, "2024-07-01"), TODAY)
        self.assertEqual(result.active, ())
        self.assertEqual(result.suppressed, (finding,))
        self.assertEqual(result.expired, ())

    def test_suppression_expiring_today_is_still_valid(self) -> None:
        finding = _finding()
        result = triage([finding], self._sup(finding, "2024-06-15"), TODAY)
        self.assertEqual(result.suppressed, (finding,))
        self.assertEqual(result.active, ())

    def test_expired_suppression_leaves_finding_active(self) -> None:
        finding = _finding()
        result = triage([finding], self._sup(finding, "2024-06-14"), TODAY)
        self.assertEqual(result.active, (finding,))
        self.assertEqual(result.suppressed, ())
        self.assertEqual(result.expired, (finding.fingerprint,))

    def test_expired_suppression_fails_gate(self) -> None:
        finding = _finding()
        result = triage([finding], self._sup(finding, "2020-01-01"), TODAY)
        self.assertFalse(evaluate_gate(result.active).passed)

    def test_non_date_today_rejected(self) -> None:
        with self.assertRaises(TypeError):
            triage([], [], "2024-06-15")
        with self.assertRaises(TypeError):
            triage([], [], dt.datetime(2024, 6, 15))


class TestGate(unittest.TestCase):
    def test_one_error_fails_default_gate(self) -> None:
        result = evaluate_gate([_finding(level="error")])
        self.assertFalse(result.passed)
        self.assertEqual(result.breaches, ("error",))
        self.assertEqual(result.counts, {"error": 1, "warning": 0, "note": 0, "none": 0})

    def test_no_findings_passes(self) -> None:
        result = evaluate_gate([])
        self.assertTrue(result.passed)
        self.assertEqual(result.breaches, ())
        self.assertEqual(result.counts, {"error": 0, "warning": 0, "note": 0, "none": 0})

    def test_warnings_pass_default_gate(self) -> None:
        findings = [_finding(rule=f"R{i}", level="warning") for i in range(5)]
        self.assertTrue(evaluate_gate(findings).passed)

    def test_warning_cap_enforced(self) -> None:
        findings = [_finding(rule="R1", level="warning"), _finding(rule="R2", level="warning")]
        result = evaluate_gate(findings, {"error": 0, "warning": 1})
        self.assertFalse(result.passed)
        self.assertEqual(result.breaches, ("warning",))
        self.assertTrue(evaluate_gate(findings[:1], {"error": 0, "warning": 1}).passed)

    def test_cap_at_boundary_passes(self) -> None:
        self.assertTrue(evaluate_gate([_finding(level="error")], {"error": 1}).passed)
        self.assertFalse(evaluate_gate([_finding(level="error")] * 2, {"error": 1}).passed)

    def test_missing_level_is_unlimited(self) -> None:
        findings = [_finding(level="note")] * 3
        self.assertTrue(evaluate_gate(findings, {}).passed)

    def test_invalid_thresholds_rejected(self) -> None:
        for thresholds in ({"fatal": 0}, {"error": -1}, {"error": True}, {"error": "0"}, []):
            with self.subTest(thresholds=thresholds):
                with self.assertRaises(GateConfigError):
                    evaluate_gate([], thresholds)

    def test_default_thresholds_are_error_zero(self) -> None:
        self.assertEqual(DEFAULT_THRESHOLDS["error"], 0)
        self.assertIsNone(DEFAULT_THRESHOLDS["warning"])


class TestMarkdown(unittest.TestCase):
    def test_fail_summary_lists_finding(self) -> None:
        finding = _finding(level="error", text="bad | thing")
        text = render_markdown(evaluate_gate([finding]), [finding])
        self.assertIn("Verdict: **FAIL**", text)
        self.assertIn("| error | 1 |", text)
        self.assertIn("| error | R1 | a.py | bad \\| thing |", text)

    def test_pass_summary_has_no_findings_table(self) -> None:
        text = render_markdown(evaluate_gate([]), [])
        self.assertIn("Verdict: **PASS**", text)
        self.assertNotIn("Active findings", text)

    def test_expired_fingerprints_listed(self) -> None:
        text = render_markdown(evaluate_gate([]), [], ["bbb", "aaa", "aaa"])
        self.assertIn("- `aaa`\n- `bbb`", text)

    def test_rendering_is_deterministic(self) -> None:
        findings = [_finding(rule="Z", level="note"), _finding(rule="A", level="error")]
        first = render_markdown(evaluate_gate(findings), list(reversed(findings)))
        second = render_markdown(evaluate_gate(findings), findings)
        self.assertEqual(first, second)
        self.assertLess(first.index("| error | A"), first.index("| note | Z"))


if __name__ == "__main__":
    unittest.main()
