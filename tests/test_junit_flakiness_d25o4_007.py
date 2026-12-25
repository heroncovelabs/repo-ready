import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d25o4_007 import (
    FAILED,
    FLAKY,
    NEVER_EXECUTED,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    JUnitParseError,
    JUnitSecurityError,
    classify_runs,
    parse_junit_run,
    percentile_95,
    render_json,
    render_markdown,
)


def report(cases: dict[str, str], time: str = "1.0") -> str:
    """Build a JUnit report where each value is 'pass', 'fail', 'error' or 'skip'."""
    bodies = {
        "pass": "",
        "fail": "<failure message='boom'/>",
        "error": "<error type='RuntimeError'/>",
        "skip": "<skipped/>",
    }
    rows = "".join(
        f"<testcase classname='pkg' name='{name}' time='{time}'>{bodies[kind]}</testcase>"
        for name, kind in cases.items()
    )
    return f"<?xml version='1.0'?><testsuites><testsuite name='unit'>{rows}</testsuite></testsuites>"


class ParseTests(unittest.TestCase):
    def test_parses_outcomes_and_durations(self) -> None:
        results = parse_junit_run(report({"a": "pass", "b": "fail", "c": "error", "d": "skip"}, "0.5"))
        self.assertEqual(
            {test_id: r.outcome for test_id, r in results.items()},
            {"pkg::a": PASSED, "pkg::b": FAILED, "pkg::c": FAILED, "pkg::d": SKIPPED},
        )
        self.assertEqual(results["pkg::a"].duration, 0.5)

    def test_bare_testsuite_root_and_bad_time(self) -> None:
        results = parse_junit_run(b"<testsuite><testcase name='t' time='nan'/></testsuite>")
        self.assertEqual(results["t"].outcome, PASSED)
        self.assertEqual(results["t"].duration, 0.0)

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_run("<testsuites/>"), {})
        self.assertEqual(parse_junit_run("<testsuites><testsuite name='x' tests='0'/></testsuites>"), {})
        self.assertEqual(classify_runs(["<testsuites/>", "<testsuite/>"]), [])
        self.assertEqual(json.loads(render_json([])), {"counts": {}, "tests": []})
        self.assertEqual(len(render_markdown([]).splitlines()), 2)

    def test_rejects_internal_entity_payload(self) -> None:
        payload = (
            "<?xml version='1.0'?><!DOCTYPE lol [<!ENTITY lol 'lol'>"
            "<!ENTITY lol2 '&lol;&lol;&lol;'>]><testsuites>&lol2;</testsuites>"
        )
        with self.assertRaises(JUnitSecurityError):
            parse_junit_run(payload)

    def test_rejects_external_entity_and_non_utf8_doctype(self) -> None:
        payload = "<?xml version='1.0'?><!DOCTYPE x [<!ENTITY e SYSTEM 'file:///etc/passwd'>]><testsuites>&e;</testsuites>"
        with self.assertRaises(JUnitSecurityError):
            parse_junit_run(payload)
        with self.assertRaises(JUnitSecurityError):
            parse_junit_run(payload.replace("'1.0'", "'1.0' encoding='utf-16'").encode("utf-16"))

    def test_rejects_malformed_xml_and_wrong_root(self) -> None:
        with self.assertRaises(JUnitParseError):
            parse_junit_run("<testsuites>")
        with self.assertRaises(JUnitParseError):
            parse_junit_run("<testsuites>&undefined;</testsuites>")
        with self.assertRaises(JUnitParseError):
            parse_junit_run("<html/>")


class ClassifyTests(unittest.TestCase):
    def classify(self, *runs: dict[str, str]) -> dict:
        return {s.test_id.removeprefix("pkg::"): s for s in classify_runs([report(run) for run in runs])}

    def test_multi_run_transitions(self) -> None:
        result = self.classify(
            {"stable": "pass", "broken": "fail", "regressed": "pass", "flaky": "pass", "fixed": "fail"},
            {"stable": "pass", "broken": "error", "regressed": "pass", "flaky": "fail", "fixed": "fail"},
            {"stable": "pass", "broken": "fail", "regressed": "fail", "flaky": "pass", "fixed": "pass"},
        )
        self.assertEqual(result["stable"].classification, STABLE_PASS)
        self.assertEqual(result["broken"].classification, STABLE_FAIL)
        self.assertEqual(result["regressed"].classification, NEWLY_REGRESSED)
        self.assertEqual(result["flaky"].classification, FLAKY)
        self.assertEqual(result["fixed"].classification, FLAKY)
        self.assertEqual(result["flaky"].transitions, 2)
        self.assertEqual(result["regressed"].transitions, 1)
        self.assertEqual(result["flaky"].pass_rate, Fraction(2, 3))
        self.assertEqual(result["broken"].pass_rate, Fraction(0))
        self.assertEqual(result["flaky"].outcomes, (PASSED, FAILED, PASSED))

    def test_skipped_runs_are_ignored_for_classification(self) -> None:
        result = self.classify(
            {"a": "pass", "b": "skip", "c": "pass"},
            {"a": "skip", "b": "skip", "c": "skip"},
            {"a": "pass", "b": "skip", "c": "fail"},
        )
        self.assertEqual(result["a"].classification, STABLE_PASS)
        self.assertEqual(result["a"].skipped, 1)
        self.assertEqual(result["a"].pass_rate, Fraction(1))
        self.assertEqual(result["b"].classification, NEVER_EXECUTED)
        self.assertIsNone(result["b"].pass_rate)
        self.assertEqual(result["c"].classification, NEWLY_REGRESSED)

    def test_missing_from_a_run_is_recorded_as_none(self) -> None:
        result = self.classify({"a": "pass"}, {"b": "pass"}, {"a": "fail"})
        self.assertEqual(result["a"].outcomes, (PASSED, None, FAILED))
        self.assertEqual(result["a"].classification, NEWLY_REGRESSED)

    def test_duration_p95_uses_nearest_rank_over_executed_runs(self) -> None:
        runs = [report({"t": "pass"}, str(seconds)) for seconds in range(1, 21)]
        runs.append(report({"t": "skip"}, "999"))
        (summary,) = classify_runs(runs)
        self.assertEqual(summary.duration_p95, 19.0)
        self.assertEqual(percentile_95([]), 0.0)
        self.assertEqual(percentile_95([3.0]), 3.0)


class RenderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.summaries = classify_runs(
            [
                report({"z_flaky": "pass", "a_fail": "fail", "b_fail": "fail", "ok": "pass"}),
                report({"z_flaky": "fail", "a_fail": "fail", "b_fail": "pass", "ok": "pass"}),
                report({"z_flaky": "pass", "a_fail": "fail", "b_fail": "fail", "ok": "pass"}),
            ]
        )

    def test_ranked_by_flakiness_then_failures_then_id(self) -> None:
        self.assertEqual(
            [s.test_id for s in self.summaries],
            ["pkg::b_fail", "pkg::z_flaky", "pkg::a_fail", "pkg::ok"],
        )

    def test_json_is_deterministic_and_sorted(self) -> None:
        output = render_json(self.summaries)
        self.assertEqual(output, render_json(list(reversed(self.summaries))))
        data = json.loads(output)
        self.assertEqual(data["counts"], {FLAKY: 2, STABLE_FAIL: 1, STABLE_PASS: 1})
        self.assertEqual(data["tests"][0]["pass_rate"], 0.333333)
        self.assertEqual(list(data["tests"][0]), sorted(data["tests"][0]))

    def test_markdown_table(self) -> None:
        lines = render_markdown(self.summaries).splitlines()
        self.assertEqual(len(lines), 6)
        self.assertEqual(lines[2], "| 1 | `pkg::b_fail` | flaky | 33.33% (1/3) | 2 | 2 | 1.000 |")
        self.assertEqual(lines[5], "| 4 | `pkg::ok` | stable_pass | 100.00% (3/3) | 0 | 0 | 1.000 |")
        self.assertEqual(render_markdown(self.summaries), render_markdown(list(reversed(self.summaries))))


if __name__ == "__main__":
    unittest.main()
