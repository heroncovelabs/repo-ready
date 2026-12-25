import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d25o5_170 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    CaseResult,
    classify_junit_reports,
    classify_runs,
    parse_junit_run,
    render_json,
    render_markdown,
)


def _report(cases: dict[str, str], time: str = "0.5") -> str:
    """Build a JUnit document with one case per ``name -> status`` entry."""
    bodies = {PASSED: "", FAILED: "<failure message='boom'/>", SKIPPED: "<skipped/>"}
    testcases = "".join(
        f"<testcase classname='pkg' name='{name}' time='{time}'>{bodies[status]}</testcase>"
        for name, status in cases.items()
    )
    return f"<testsuites><testsuite name='s'>{testcases}</testsuite></testsuites>"


def _by_id(report):
    return {test.identifier: test for test in report.tests}


class ParseJunitRunTest(unittest.TestCase):
    def test_parses_outcomes_and_durations(self) -> None:
        xml = (
            "<?xml version='1.0'?><testsuites><testsuite>"
            "<testcase classname='a' name='ok' time='1.25'/>"
            "<testcase classname='a' name='bad'><error/></testcase>"
            "<testcase name='skip'><skipped/></testcase>"
            "</testsuite></testsuites>"
        )
        self.assertEqual(
            parse_junit_run(xml),
            (
                CaseResult("a.ok", PASSED, 1.25),
                CaseResult("a.bad", FAILED, None),
                CaseResult("skip", SKIPPED, None),
            ),
        )

    def test_empty_inputs_and_suites(self) -> None:
        self.assertEqual(parse_junit_run(""), ())
        self.assertEqual(parse_junit_run("<testsuites/>"), ())
        self.assertEqual(parse_junit_run("<testsuite name='empty' tests='0'></testsuite>"), ())

    def test_rejects_entity_payloads(self) -> None:
        payloads = [
            "<!DOCTYPE x [<!ENTITY a 'aaaa'>]><testsuite><testcase name='&a;'/></testsuite>",
            "<?xml version='1.0'?>\n<!doctype testsuite SYSTEM 'file:///etc/passwd'><testsuite/>",
            "<testsuite><!ENTITY a 'x'></testsuite>",
        ]
        for payload in payloads:
            with self.subTest(payload=payload), self.assertRaisesRegex(ValueError, "DOCTYPE or ENTITY"):
                parse_junit_run(payload)

    def test_rejects_malformed_xml_and_bad_input(self) -> None:
        with self.assertRaisesRegex(ValueError, "malformed"):
            parse_junit_run("<testsuite><testcase>")
        with self.assertRaisesRegex(ValueError, "invalid time"):
            parse_junit_run("<testsuite><testcase name='t' time='-1'/></testsuite>")
        with self.assertRaises(TypeError):
            parse_junit_run(b"<testsuite/>")  # type: ignore[arg-type]


class ClassifyRunsTest(unittest.TestCase):
    def test_multi_run_transitions(self) -> None:
        runs = [
            _report({"steady": PASSED, "broken": FAILED, "regress": PASSED, "flip": PASSED, "recover": FAILED}),
            _report({"steady": PASSED, "broken": FAILED, "regress": PASSED, "flip": FAILED, "recover": FAILED}),
            _report({"steady": PASSED, "broken": FAILED, "regress": FAILED, "flip": PASSED, "recover": PASSED}),
            _report({"steady": PASSED, "broken": FAILED, "regress": FAILED, "flip": FAILED, "recover": PASSED}),
        ]
        tests = _by_id(classify_junit_reports(runs))
        self.assertEqual(tests["pkg.steady"].classification, STABLE_PASS)
        self.assertEqual(tests["pkg.broken"].classification, STABLE_FAIL)
        self.assertEqual(tests["pkg.regress"].classification, NEWLY_REGRESSED)
        self.assertEqual(tests["pkg.flip"].classification, FLAKY)
        self.assertEqual(tests["pkg.recover"].classification, FLAKY)
        self.assertEqual(tests["pkg.flip"].history, "PFPF")
        self.assertEqual(tests["pkg.flip"].flips, 3)
        self.assertEqual(tests["pkg.regress"].pass_rate, Fraction(1, 2))
        self.assertEqual(tests["pkg.broken"].pass_rate, Fraction(0))

    def test_regression_must_reach_latest_run(self) -> None:
        runs = [_report({"t": PASSED}), _report({"t": FAILED}), _report({"t": PASSED})]
        self.assertEqual(classify_junit_reports(runs).tests[0].classification, FLAKY)

    def test_skipped_and_absent_runs_do_not_count(self) -> None:
        runs = [
            _report({"t": PASSED, "only_skipped": SKIPPED}),
            _report({"t": SKIPPED, "only_skipped": SKIPPED}),
            _report({}),
            _report({"t": FAILED}),
        ]
        report = classify_junit_reports(runs)
        self.assertEqual(report.run_count, 4)
        self.assertEqual([test.identifier for test in report.tests], ["pkg.t"])
        test = report.tests[0]
        self.assertEqual(test.history, "PS-F")
        self.assertEqual((test.passes, test.failures, test.skips), (1, 1, 1))
        self.assertEqual(test.pass_rate, Fraction(1, 2))
        self.assertEqual(test.classification, NEWLY_REGRESSED)

    def test_duration_p95_uses_nearest_rank(self) -> None:
        runs = [[CaseResult("t", PASSED, float(seconds))] for seconds in range(1, 21)]
        runs.append([CaseResult("t", SKIPPED, 999.0)])
        self.assertEqual(classify_runs(runs).tests[0].duration_p95, 19.0)
        self.assertIsNone(classify_runs([[CaseResult("t", PASSED, None)]]).tests[0].duration_p95)

    def test_repeated_case_in_one_run_keeps_worst_outcome(self) -> None:
        run = [CaseResult("t", PASSED, 1.0), CaseResult("t", FAILED, 2.0)]
        test = classify_runs([run]).tests[0]
        self.assertEqual((test.history, test.duration_p95), ("F", 2.0))

    def test_empty_runs(self) -> None:
        self.assertEqual(classify_runs([]).tests, ())
        self.assertEqual(classify_junit_reports(["", "<testsuites/>"]).run_count, 2)

    def test_ranking_by_flips_then_failures_then_name(self) -> None:
        runs = [
            _report({"a": PASSED, "b": FAILED, "c": FAILED, "d": PASSED, "e": PASSED}),
            _report({"a": PASSED, "b": FAILED, "c": PASSED, "d": FAILED, "e": PASSED}),
            _report({"a": PASSED, "b": FAILED, "c": FAILED, "d": PASSED, "e": PASSED}),
        ]
        order = [test.identifier for test in classify_junit_reports(runs).tests]
        self.assertEqual(order, ["pkg.c", "pkg.d", "pkg.b", "pkg.a", "pkg.e"])


class RenderTest(unittest.TestCase):
    def setUp(self) -> None:
        self.runs = [
            _report({"z|pipe": PASSED, "flip": PASSED}, time="0.25"),
            _report({"z|pipe": PASSED, "flip": FAILED}, time="0.75"),
            _report({"z|pipe": PASSED, "flip": PASSED}, time="0.5"),
        ]

    def test_json_is_sorted_and_deterministic(self) -> None:
        report = classify_junit_reports(self.runs)
        rendered = render_json(report)
        self.assertEqual(rendered, render_json(classify_junit_reports(list(self.runs))))
        payload = json.loads(rendered)
        self.assertEqual(payload["run_count"], 3)
        self.assertEqual(
            payload["tests"][0],
            {
                "classification": FLAKY,
                "duration_p95": 0.75,
                "failures": 1,
                "flips": 2,
                "history": "PFP",
                "identifier": "pkg.flip",
                "pass_rate": "2/3",
                "passes": 2,
                "skips": 0,
            },
        )
        self.assertEqual(rendered, json.dumps(payload, indent=2, sort_keys=True) + "\n")

    def test_markdown_table_in_rank_order(self) -> None:
        lines = render_markdown(classify_junit_reports(self.runs)).splitlines()
        self.assertEqual(lines[0], "# Flaky test triage (3 runs)")
        self.assertEqual(
            lines[4], "| 1 | pkg.flip | flaky | 2/3 (66.67%) | 1 | 2 | 0.750 | `PFP` |"
        )
        self.assertEqual(
            lines[5], "| 2 | pkg.z\\|pipe | stable_pass | 3/3 (100.00%) | 0 | 0 | 0.750 | `PPP` |"
        )

    def test_markdown_for_empty_report(self) -> None:
        rendered = render_markdown(classify_runs([]))
        self.assertTrue(rendered.endswith("_No executed tests._\n"))


if __name__ == "__main__":
    unittest.main()
