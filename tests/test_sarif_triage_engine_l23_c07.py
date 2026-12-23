import datetime as dt
import json
import unittest

from repo_ready.sarif_gate_l23_c07 import (
    BaselineError,
    GateConfig,
    apply_baseline,
    evaluate_gate,
    merge_findings,
    merge_sarif,
    parse_baseline,
    render_markdown,
)
from repo_ready.sarif_normalizer_l23_c07 import (
    SarifError,
    fingerprint,
    normalize_path,
    normalize_sarif,
    parse_sarif,
)

TODAY = dt.date(2026, 6, 1)


def result(rule="R1", text="Bad thing", level="error", uri="src/a.py", line=3):
    res = {"ruleId": rule, "message": {"text": text}, "level": level}
    if uri is not None:
        res["locations"] = [
            {"physicalLocation": {"artifactLocation": {"uri": uri}, "region": {"startLine": line}}}
        ]
    return res


def log(*results, tool="toolA"):
    return {"version": "2.1.0", "runs": [{"tool": {"driver": {"name": tool}}, "results": list(results)}]}


class TestParse(unittest.TestCase):
    def test_accepts_json_text_and_bytes(self) -> None:
        text = json.dumps(log(result()))
        self.assertEqual(parse_sarif(text), parse_sarif(text.encode()))

    def test_empty_runs_ok(self) -> None:
        self.assertEqual(normalize_sarif({"version": "2.1.0", "runs": []}), [])

    def test_malformed_inputs_fail_closed(self) -> None:
        bad_result = dict(result())
        del bad_result["ruleId"]
        no_text = result()
        no_text["message"] = {"text": "  "}
        cases = [
            "{not json",
            b"\xff\xfe",
            [],
            42,
            {"version": "2.0.0", "runs": []},
            {"version": "2.1.0"},
            {"version": "2.1.0", "runs": {}},
            {"version": "2.1.0", "runs": ["x"]},
            {"version": "2.1.0", "runs": [{"results": []}]},
            {"version": "2.1.0", "runs": [{"tool": {"driver": {"name": ""}}, "results": []}]},
            {"version": "2.1.0", "runs": [{"tool": {"driver": {"name": "t"}}}]},
            log(bad_result),
            log(no_text),
            log({"ruleId": "R"}),
            log(result(level="fatal")),
            log(result(line=0)),
            log(result(line=True)),
            log("not-an-object"),
        ]
        for case in cases:
            with self.subTest(case=case):
                with self.assertRaises(SarifError):
                    normalize_sarif(case)

    def test_rule_id_from_rule_index(self) -> None:
        res = result()
        del res["ruleId"]
        res["ruleIndex"] = 0
        data = log(res)
        data["runs"][0]["tool"]["driver"]["rules"] = [{"id": "IDX"}]
        self.assertEqual(normalize_sarif(data)[0].rule_id, "IDX")


class TestNormalize(unittest.TestCase):
    def test_fields_and_defaults(self) -> None:
        res = {"ruleId": "R9", "message": {"text": "a\n  b"}}
        (finding,) = normalize_sarif(log(res))
        self.assertEqual((finding.level, finding.path, finding.start_line, finding.message),
                         ("warning", "", 1, "a b"))
        self.assertRegex(finding.fingerprint, r"^[0-9a-f]{64}$")

    def test_path_normalization(self) -> None:
        self.assertEqual(normalize_path("./src\\a.py"), "src/a.py")
        self.assertEqual(normalize_path("file:///src/x/../a.py"), "src/a.py")
        self.assertEqual(normalize_path("%SRCROOT%/src/a.py"), "src/a.py")

    def test_fingerprint_stable_and_location_insensitive(self) -> None:
        a = normalize_sarif(log(result(line=3), tool="A"))[0]
        b = normalize_sarif(log(result(line=99, level="note", uri="./src/a.py"), tool="B"))[0]
        self.assertEqual(a.fingerprint, b.fingerprint)
        self.assertEqual(a.fingerprint, fingerprint("R1", "src/a.py", "Bad   thing"))
        self.assertNotEqual(a.fingerprint, fingerprint("R2", "src/a.py", "Bad thing"))

    def test_sorted_deterministically(self) -> None:
        data = log(result(level="note", uri="b.py"), result(level="error", uri="z.py"))
        self.assertEqual([f.level for f in normalize_sarif(data)], ["error", "note"])


class TestMerge(unittest.TestCase):
    def test_dedup_across_tools(self) -> None:
        merged = merge_sarif(
            log(result(level="warning", line=7), tool="semgrep"),
            log(result(level="error", line=3), result(rule="R2"), tool="codeql"),
        )
        self.assertEqual(len(merged), 2)
        top = merged[0]
        self.assertEqual(top.rule_id, "R1")
        self.assertEqual(top.level, "error")
        self.assertEqual(top.start_line, 3)
        self.assertEqual(top.tools, ("codeql", "semgrep"))

    def test_merge_order_independent(self) -> None:
        a = normalize_sarif(log(result(), result(rule="X"), tool="a"))
        b = normalize_sarif(log(result(level="note"), tool="b"))
        self.assertEqual(merge_findings(a, b), merge_findings(b, a))

    def test_merge_rejects_invalid_source(self) -> None:
        with self.assertRaises(SarifError):
            merge_sarif(log(result()), {"version": "2.1.0"})


def baseline_for(fp, expires=None, reason="accepted risk"):
    entry = {"fingerprint": fp, "reason": reason}
    if expires is not None:
        entry["expires"] = expires
    return {"suppressions": [entry]}


class TestBaseline(unittest.TestCase):
    def setUp(self) -> None:
        self.findings = merge_sarif(log(result(), result(rule="R2", level="warning")))
        self.fp = self.findings[0].fingerprint

    def test_active_suppression_hides_finding(self) -> None:
        base = parse_baseline(json.dumps(baseline_for(self.fp, "2026-06-01")))
        active, suppressed, expired = apply_baseline(self.findings, base, TODAY)
        self.assertEqual([f.rule_id for f in active], ["R2"])
        self.assertEqual([f.rule_id for f in suppressed], ["R1"])
        self.assertEqual(expired, [])

    def test_no_expiry_never_expires(self) -> None:
        base = parse_baseline(baseline_for(self.fp))
        _, suppressed, _ = apply_baseline(self.findings, base, dt.date(2100, 1, 1))
        self.assertEqual(len(suppressed), 1)

    def test_expired_suppression_is_active_and_fails_gate(self) -> None:
        base = parse_baseline(baseline_for(self.fp, "2026-05-31"))
        result_ = evaluate_gate(self.findings, base, GateConfig(max_error=0), today=TODAY)
        self.assertFalse(result_.passed)
        self.assertEqual([f.rule_id for f in result_.expired], ["R1"])
        self.assertIn("R1", [f.rule_id for f in result_.active])
        self.assertEqual(result_.suppressed, ())

    def test_active_suppression_passes_gate(self) -> None:
        base = parse_baseline(baseline_for(self.fp, "2026-12-31"))
        self.assertTrue(evaluate_gate(self.findings, base, GateConfig(max_error=0), today=TODAY).passed)

    def test_invalid_baselines_rejected(self) -> None:
        good = "a" * 64
        cases = [
            "nope",
            b"\xff",
            [],
            {},
            {"suppressions": {}},
            {"suppressions": ["x"]},
            baseline_for("ABC"),
            baseline_for(good, reason=""),
            baseline_for(good, expires="2026-02-30"),
            baseline_for(good, expires="tomorrow"),
            baseline_for(good, expires=20260101),
            {"suppressions": baseline_for(good)["suppressions"] * 2},
        ]
        for case in cases:
            with self.subTest(case=case):
                with self.assertRaises(BaselineError):
                    parse_baseline(case)


class TestGate(unittest.TestCase):
    def setUp(self) -> None:
        self.findings = merge_sarif(
            log(
                result(rule="E1", level="error"),
                result(rule="W1", level="warning"),
                result(rule="W2", level="warning"),
                result(rule="N1", level="note"),
                result(rule="X1", level="none"),
            )
        )

    def test_default_config_fails_on_error(self) -> None:
        res = evaluate_gate(self.findings, today=TODAY)
        self.assertFalse(res.passed)
        self.assertEqual(res.counts, {"error": 1, "warning": 2, "note": 1, "none": 1})
        self.assertEqual(res.violations, ("error: 1 active > max 0",))

    def test_thresholds(self) -> None:
        self.assertTrue(evaluate_gate(self.findings, None, GateConfig(1, 2, 1), today=TODAY).passed)
        res = evaluate_gate(self.findings, None, GateConfig(1, 1, 0), today=TODAY)
        self.assertFalse(res.passed)
        self.assertEqual(res.violations, ("warning: 2 active > max 1", "note: 1 active > max 0"))
        self.assertTrue(evaluate_gate(self.findings, None, GateConfig(None, None, None), today=TODAY).passed)

    def test_empty_passes(self) -> None:
        self.assertTrue(evaluate_gate([], today=TODAY).passed)

    def test_invalid_config(self) -> None:
        for bad in (-1, True, 1.5, "1"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    GateConfig(max_warning=bad)

    def test_markdown_deterministic(self) -> None:
        fp = self.findings[0].fingerprint
        base = parse_baseline(baseline_for(fp, "2026-01-01"))
        first = render_markdown(evaluate_gate(self.findings, base, GateConfig(), today=TODAY))
        second = render_markdown(evaluate_gate(list(reversed(self.findings)), base, GateConfig(), today=TODAY))
        self.assertEqual(first, second)
        self.assertTrue(first.startswith("# SARIF gate: FAILED\n"))
        self.assertIn("| warning | 2 | unlimited |", first)
        self.assertIn("## Expired suppressions", first)
        self.assertIn("## Violations", first)
        self.assertTrue(first.endswith("\n"))

    def test_markdown_escapes_pipes(self) -> None:
        findings = merge_sarif(log(result(text="a | b", level="note")))
        md = render_markdown(evaluate_gate(findings, today=TODAY))
        self.assertIn("a \\| b", md)
        self.assertTrue(md.startswith("# SARIF gate: PASSED"))


if __name__ == "__main__":
    unittest.main()
