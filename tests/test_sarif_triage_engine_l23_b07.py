import datetime
import json
import unittest

from repo_ready.sarif_gate_l23_b07 import (
    GateThresholds,
    apply_baseline,
    evaluate_gate,
    merge_findings,
    merge_sarif_logs,
    parse_baseline,
    render_markdown,
    run_gate,
)
from repo_ready.sarif_normalizer_l23_b07 import (
    SarifError,
    compute_fingerprint,
    normalize_sarif,
    parse_sarif,
)

TODAY = datetime.date(2026, 6, 1)


def result(rule="R1", text="bad thing", uri="src/a.py", line=3, level="error", **extra):
    res = {
        "ruleId": rule,
        "message": {"text": text},
        "locations": [
            {"physicalLocation": {"artifactLocation": {"uri": uri}, "region": {"startLine": line}}}
        ],
    }
    if level is not None:
        res["level"] = level
    res.update(extra)
    return res


def log(*results, tool="toolA", rules=None):
    driver = {"name": tool}
    if rules is not None:
        driver["rules"] = rules
    return {"version": "2.1.0", "runs": [{"tool": {"driver": driver}, "results": list(results)}]}


def baseline(*entries):
    return {"version": 1, "suppressions": list(entries)}


class TestParseAndNormalize(unittest.TestCase):
    def test_parses_text_bytes_and_mapping(self):
        doc = log(result())
        for source in (doc, json.dumps(doc), json.dumps(doc).encode()):
            findings = normalize_sarif(source)
            self.assertEqual(len(findings), 1)
            f = findings[0]
            self.assertEqual((f.rule_id, f.level, f.path, f.start_line, f.tools), ("R1", "error", "src/a.py", 3, ("toolA",)))

    def test_level_falls_back_to_rule_default_then_warning(self):
        rules = [{"id": "R1", "defaultConfiguration": {"level": "note"}}, {"id": "R2"}]
        findings = normalize_sarif(log(result(level=None), result(rule="R2", level=None), rules=rules))
        levels = {f.rule_id: f.level for f in findings}
        self.assertEqual(levels, {"R1": "note", "R2": "warning"})

    def test_rule_id_from_rule_index(self):
        res = result()
        del res["ruleId"]
        res["ruleIndex"] = 0
        findings = normalize_sarif(log(res, rules=[{"id": "IDX"}]))
        self.assertEqual(findings[0].rule_id, "IDX")

    def test_path_normalization(self):
        findings = normalize_sarif(log(result(uri=".\\src\\a.py")))
        self.assertEqual(findings[0].path, "src/a.py")

    def test_fingerprint_stable_and_ignores_line_tool_level_whitespace(self):
        a = normalize_sarif(log(result(line=3, level="error", text="bad  thing"), tool="A"))[0]
        b = normalize_sarif(log(result(line=99, level="note", text="bad thing"), tool="B"))[0]
        self.assertEqual(a.fingerprint, b.fingerprint)
        self.assertRegex(a.fingerprint, r"^[0-9a-f]{64}$")
        self.assertEqual(a.fingerprint, compute_fingerprint("R1", "src/a.py", "bad thing"))

    def test_fingerprint_distinguishes_rule_path_message(self):
        base = compute_fingerprint("R1", "a.py", "m")
        self.assertNotEqual(base, compute_fingerprint("R2", "a.py", "m"))
        self.assertNotEqual(base, compute_fingerprint("R1", "b.py", "m"))
        self.assertNotEqual(base, compute_fingerprint("R1", "a.py", "n"))

    def test_output_order_is_deterministic(self):
        r = [result(rule="R2", level="note"), result(rule="R1", level="error"), result(rule="R3", level="warning")]
        a = normalize_sarif(log(*r))
        b = normalize_sarif(log(*reversed(r)))
        self.assertEqual(a, b)
        self.assertEqual([f.level for f in a], ["error", "warning", "note"])


class TestMalformedSarif(unittest.TestCase):
    def assertRejected(self, source):
        with self.assertRaises(SarifError):
            normalize_sarif(source)

    def test_invalid_json(self):
        self.assertRejected("{not json")
        self.assertRejected(b"\xff\xfe")
        self.assertRejected("[]")

    def test_wrong_or_missing_version(self):
        doc = log(result())
        doc["version"] = "2.0.0"
        self.assertRejected(doc)
        del doc["version"]
        self.assertRejected(doc)

    def test_missing_runs(self):
        self.assertRejected({"version": "2.1.0"})
        self.assertRejected({"version": "2.1.0", "runs": {}})
        self.assertRejected({"version": "2.1.0", "runs": ["x"]})

    def test_missing_tool_driver_name(self):
        for run in ({"results": []}, {"tool": {}, "results": []}, {"tool": {"driver": {"name": ""}}, "results": []}):
            self.assertRejected({"version": "2.1.0", "runs": [run]})

    def test_missing_results(self):
        self.assertRejected({"version": "2.1.0", "runs": [{"tool": {"driver": {"name": "x"}}}]})

    def test_missing_rule_id_or_message(self):
        res = result()
        del res["ruleId"]
        self.assertRejected(log(res))
        res = result()
        del res["message"]
        self.assertRejected(log(res))
        self.assertRejected(log(result(text="   ")))

    def test_bad_level_and_region(self):
        self.assertRejected(log(result(level="critical")))
        self.assertRejected(log(result(line=0)))
        self.assertRejected(log(result(line="3")))

    def test_bad_rule_index(self):
        res = result()
        del res["ruleId"]
        res["ruleIndex"] = 5
        self.assertRejected(log(res, rules=[{"id": "R"}]))

    def test_non_object_result(self):
        self.assertRejected(log("oops"))

    def test_parse_sarif_rejects_non_source(self):
        with self.assertRaises(SarifError):
            parse_sarif(42)

    def test_merge_fails_closed_when_any_log_invalid(self):
        with self.assertRaises(SarifError):
            merge_sarif_logs(log(result()), {"version": "2.1.0"})


class TestDeduplication(unittest.TestCase):
    def test_same_finding_from_two_tools_collapses(self):
        merged = merge_sarif_logs(
            log(result(level="warning"), tool="beta"),
            log(result(level="error"), tool="alpha"),
        )
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0].tools, ("alpha", "beta"))
        self.assertEqual(merged[0].level, "error")

    def test_different_lines_are_kept(self):
        merged = merge_sarif_logs(log(result(line=1), result(line=2)))
        self.assertEqual(len(merged), 2)

    def test_duplicate_within_one_run(self):
        merged = merge_sarif_logs(log(result(), result()))
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0].tools, ("toolA",))

    def test_merge_is_order_independent(self):
        a = normalize_sarif(log(result(level="note"), result(rule="X"), tool="A"))
        b = normalize_sarif(log(result(level="error"), tool="B"))
        self.assertEqual(merge_findings(a, b), merge_findings(b, a))

    def test_rejects_non_findings(self):
        with self.assertRaises(TypeError):
            merge_findings([{"rule": "x"}])


class TestBaseline(unittest.TestCase):
    def setUp(self):
        self.findings = merge_sarif_logs(log(result(rule="R1"), result(rule="R2")))
        self.fp = {f.rule_id: f.fingerprint for f in self.findings}

    def test_active_suppression(self):
        sup = parse_baseline(baseline({"fingerprint": self.fp["R1"], "reason": "accepted", "expires": "2026-12-31"}))
        triage = apply_baseline(self.findings, sup, today=TODAY)
        self.assertEqual([f.rule_id for f in triage.suppressed], ["R1"])
        self.assertEqual([f.rule_id for f in triage.active], ["R2"])
        self.assertEqual(triage.expired, ())

    def test_suppression_without_expiry_never_expires(self):
        sup = parse_baseline(baseline({"fingerprint": self.fp["R1"], "reason": "ok"}))
        triage = apply_baseline(self.findings, sup, today=datetime.date(2999, 1, 1))
        self.assertEqual(len(triage.suppressed), 1)

    def test_expiry_date_is_inclusive(self):
        sup = parse_baseline(baseline({"fingerprint": self.fp["R1"], "reason": "ok", "expires": "2026-06-01"}))
        self.assertEqual(len(apply_baseline(self.findings, sup, today=TODAY).suppressed), 1)
        later = apply_baseline(self.findings, sup, today=TODAY + datetime.timedelta(days=1))
        self.assertEqual([f.rule_id for f in later.expired], ["R1"])

    def test_expired_suppression_fails_gate(self):
        sup = parse_baseline(baseline(
            {"fingerprint": self.fp["R1"], "reason": "old", "expires": "2026-01-01"},
            {"fingerprint": self.fp["R2"], "reason": "ok", "expires": "2027-01-01"},
        ))
        triage = apply_baseline(self.findings, sup, today=TODAY)
        self.assertEqual(triage.active, ())
        self.assertEqual([f.rule_id for f in triage.expired], ["R1"])
        gate = evaluate_gate(triage, GateThresholds(error=0))
        self.assertFalse(gate.passed)
        self.assertEqual(gate.counts["error"], 1)

    def test_stale_suppressions_reported(self):
        stale_fp = "0" * 64
        sup = parse_baseline(baseline({"fingerprint": stale_fp, "reason": "gone"}))
        triage = apply_baseline(self.findings, sup, today=TODAY)
        self.assertEqual([s.fingerprint for s in triage.stale_suppressions], [stale_fp])

    def test_malformed_baselines_fail_closed(self):
        good = {"fingerprint": "a" * 64, "reason": "r"}
        bad_docs = [
            "{nope",
            [],
            {"version": 2, "suppressions": []},
            {"version": 1},
            baseline("x"),
            baseline({"fingerprint": "short", "reason": "r"}),
            baseline({"fingerprint": "A" * 64, "reason": "r"}),
            baseline({"fingerprint": "a" * 64}),
            baseline({**good, "expires": "2026-13-01"}),
            baseline({**good, "expires": "20260101"}),
            baseline({**good, "expires": 20260101}),
            baseline(good, good),
        ]
        for doc in bad_docs:
            with self.subTest(doc=doc), self.assertRaises(SarifError):
                parse_baseline(doc)

    def test_today_must_be_date(self):
        with self.assertRaises(TypeError):
            apply_baseline(self.findings, [], today="2026-06-01")


class TestGate(unittest.TestCase):
    def sources(self):
        return [log(
            result(rule="E1", level="error"),
            result(rule="W1", level="warning"),
            result(rule="W2", level="warning"),
            result(rule="N1", level="note"),
            result(rule="X1", level="none"),
        )]

    def test_default_thresholds_fail_on_any_error(self):
        gate = run_gate(self.sources(), today=TODAY)
        self.assertFalse(gate.passed)
        self.assertEqual(gate.counts, {"error": 1, "warning": 2, "note": 1})
        self.assertEqual(gate.violations, ("error: 1 > 0",))

    def test_caps_at_exact_limit_pass(self):
        gate = run_gate(self.sources(), thresholds=GateThresholds(error=1, warning=2, note=1), today=TODAY)
        self.assertTrue(gate.passed)
        self.assertEqual(gate.violations, ())

    def test_each_cap_can_fail(self):
        for kwargs, violation in (
            ({"error": 0, "warning": None}, "error: 1 > 0"),
            ({"error": None, "warning": 1}, "warning: 2 > 1"),
            ({"error": None, "note": 0}, "note: 1 > 0"),
        ):
            gate = run_gate(self.sources(), thresholds=GateThresholds(**kwargs), today=TODAY)
            self.assertFalse(gate.passed)
            self.assertEqual(gate.violations, (violation,))

    def test_suppressed_findings_do_not_count(self):
        fp = normalize_sarif(self.sources()[0])[0].fingerprint
        gate = run_gate(self.sources(), baseline=baseline({"fingerprint": fp, "reason": "triaged"}), today=TODAY)
        self.assertTrue(gate.passed)
        self.assertEqual(gate.counts["error"], 0)

    def test_thresholds_validation(self):
        for bad in (-1, 1.5, True, "3"):
            with self.assertRaises(ValueError):
                GateThresholds(error=bad)
        with self.assertRaises(ValueError):
            GateThresholds.from_mapping({"critical": 1})
        self.assertEqual(GateThresholds.from_mapping({"warning": 3}), GateThresholds(error=0, warning=3))


class TestMarkdown(unittest.TestCase):
    def test_render_is_deterministic_and_complete(self):
        sources = [
            log(result(rule="E1", text="pipe | here"), tool="b"),
            log(result(rule="E1", text="pipe | here"), result(rule="W1", level="warning", line=7), tool="a"),
        ]
        fp_w = normalize_sarif(sources[1])[1].fingerprint
        base = baseline({"fingerprint": fp_w, "reason": "old", "expires": "2020-01-01"})
        gate = run_gate(sources, baseline=base, thresholds=GateThresholds(error=0, warning=5), today=TODAY)
        md = render_markdown(gate)
        self.assertEqual(md, render_markdown(run_gate(list(reversed(sources)), baseline=base,
                                                      thresholds=GateThresholds(error=0, warning=5), today=TODAY)))
        expected = "\n".join([
            "# SARIF gate: FAIL",
            "",
            "| Level | Count | Cap |",
            "| --- | ---: | ---: |",
            "| error | 1 | 0 |",
            "| warning | 1 | 5 |",
            "| note | 0 | unlimited |",
            "",
            "- Active findings: 1",
            "- Expired suppressions: 1",
            "- Suppressed findings: 0",
            "- Stale suppressions: 0",
            "",
            "## Violations",
            "",
            "- error: 1 > 0",
            "",
            "## Failing findings",
            "",
            "| Level | Rule | Location | Tools | Status | Message |",
            "| --- | --- | --- | --- | --- | --- |",
            "| error | E1 | src/a.py:3 | a, b | active | pipe \\| here |",
            "| warning | W1 | src/a.py:7 | a | expired-suppression | bad thing |",
        ]) + "\n"
        self.assertEqual(md, expected)

    def test_render_pass_has_no_failing_section(self):
        md = render_markdown(run_gate([log()], today=TODAY))
        self.assertTrue(md.startswith("# SARIF gate: PASS\n"))
        self.assertNotIn("Failing findings", md)


if __name__ == "__main__":
    unittest.main()
