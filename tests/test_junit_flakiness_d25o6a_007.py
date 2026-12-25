import json
import unittest

from repo_ready.junit_flakiness_d25o6a_007 import (
    FLAKY,
    NEWLY_REGRESSED,
    STABLE_FAIL,
    STABLE_PASS,
    analyze_junit_runs,
    classify_outcomes,
    to_json,
    to_markdown,
)
from repo_ready.junit_parser import FAILED, PASSED, SKIPPED


def _suite(*cases: str) -> str:
    return '<?xml version="1.0"?>\n<testsuites><testsuite name="s">' + "".join(cases) + "</testsuite></testsuites>"


def _case(name: str, status: str = PASSED, time: str | None = None) -> str:
    attr = "" if time is None else f' time="{time}"'
    if status == PASSED:
        return f'<testcase classname="pkg" name="{name}"{attr}/>'
    if status == FAILED:
        return f'<testcase classname="pkg" name="{name}"{attr}><failure message="x"/></testcase>'
    return f'<testcase classname="pkg" name="{name}"{attr}><skipped/></testcase>'


def _run(**statuses: str) -> str:
    return _suite(*(_case(name, status) for name, status in statuses.items()))


DOCTYPE_BOMB = (
    '<?xml version="1.0"?>\n'
    '<!DOCTYPE testsuites [<!ENTITY a "aaaa"><!ENTITY b "&a;&a;">]>\n'
    "<testsuites>&b;</testsuites>"
)


class TestClassifyOutcomes(unittest.TestCase):
    def test_stable_pass(self) -> None:
        self.assertEqual(classify_outcomes([PASSED, PASSED]), STABLE_PASS)

    def test_stable_fail(self) -> None:
        self.assertEqual(classify_outcomes([FAILED]), STABLE_FAIL)

    def test_newly_regressed_after_passes(self) -> None:
        self.assertEqual(classify_outcomes([PASSED, PASSED, FAILED]), NEWLY_REGRESSED)

    def test_fixed_after_failure_is_flaky(self) -> None:
        self.assertEqual(classify_outcomes([FAILED, PASSED]), FLAKY)

    def test_alternating_is_flaky(self) -> None:
        self.assertEqual(classify_outcomes([PASSED, FAILED, PASSED, FAILED]), FLAKY)

    def test_skipped_runs_are_ignored(self) -> None:
        self.assertEqual(classify_outcomes([PASSED, SKIPPED, PASSED]), STABLE_PASS)
        self.assertEqual(classify_outcomes([PASSED, SKIPPED, FAILED]), NEWLY_REGRESSED)

    def test_only_skipped_returns_none(self) -> None:
        self.assertIsNone(classify_outcomes([SKIPPED, SKIPPED]))

    def test_empty_returns_none(self) -> None:
        self.assertIsNone(classify_outcomes([]))

    def test_unknown_outcome_rejected(self) -> None:
        with self.assertRaises(ValueError):
            classify_outcomes([PASSED, "weird"])


class TestAnalyzeRuns(unittest.TestCase):
    def test_multi_run_transitions(self) -> None:
        report = analyze_junit_runs(
            [
                _run(steady="passed", broke="passed", wobble="passed", fixed="failed"),
                _run(steady="passed", broke="passed", wobble="failed", fixed="failed"),
                _run(steady="passed", broke="failed", wobble="passed", fixed="passed"),
            ]
        )
        by_name = {t.identifier: t for t in report.tests}
        self.assertEqual(report.runs, 3)
        self.assertEqual(by_name["pkg.steady"].classification, STABLE_PASS)
        self.assertEqual(by_name["pkg.broke"].classification, NEWLY_REGRESSED)
        self.assertEqual(by_name["pkg.wobble"].classification, FLAKY)
        self.assertEqual(by_name["pkg.fixed"].classification, FLAKY)
        self.assertEqual(by_name["pkg.fixed"].failed, 2)
        self.assertEqual(report.tests[0].identifier, "pkg.wobble")

    def test_stable_fail_and_exact_rates(self) -> None:
        report = analyze_junit_runs(
            [_run(a="failed", b="passed"), _run(a="failed", b="failed"), _run(a="failed", b="passed")]
        )
        by_name = {t.identifier: t for t in report.tests}
        self.assertEqual(by_name["pkg.a"].classification, STABLE_FAIL)
        self.assertEqual(by_name["pkg.a"].pass_rate, 0.0)
        self.assertEqual(by_name["pkg.b"].pass_rate, 0.6667)
        self.assertEqual(by_name["pkg.b"].flakiness, 1.0)

    def test_skipped_tests_do_not_count_as_passes_or_failures(self) -> None:
        report = analyze_junit_runs(
            [_run(a="passed"), _run(a="skipped"), _run(a="passed", b="skipped")]
        )
        self.assertEqual(len(report.tests), 1)
        test = report.tests[0]
        self.assertEqual(test.classification, STABLE_PASS)
        self.assertEqual(test.executed_runs, 2)
        self.assertEqual(test.skipped, 1)
        self.assertEqual(test.pass_rate, 1.0)

    def test_only_skipped_test_is_omitted(self) -> None:
        report = analyze_junit_runs([_run(a="skipped"), _run(a="skipped")])
        self.assertEqual(report.tests, ())

    def test_empty_suites_and_no_runs(self) -> None:
        empty = _suite()
        report = analyze_junit_runs([empty, "", "   "])
        self.assertEqual(report.runs, 3)
        self.assertEqual(report.tests, ())
        self.assertEqual(analyze_junit_runs([]).tests, ())

    def test_empty_run_between_real_runs(self) -> None:
        report = analyze_junit_runs([_run(a="passed"), _suite(), _run(a="failed")])
        self.assertEqual(report.tests[0].classification, NEWLY_REGRESSED)

    def test_duration_p95_nearest_rank(self) -> None:
        runs = [_suite(_case("t", PASSED, time=str(i))) for i in range(1, 21)]
        report = analyze_junit_runs(runs)
        self.assertEqual(report.tests[0].duration_p95, 19.0)

    def test_duration_p95_missing_is_none(self) -> None:
        report = analyze_junit_runs([_run(a="passed")])
        self.assertIsNone(report.tests[0].duration_p95)

    def test_invalid_time_rejected(self) -> None:
        for bad in ("abc", "-1", "nan", "inf"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    analyze_junit_runs([_suite(_case("t", PASSED, time=bad))])

    def test_duplicate_identifier_in_run_fail_wins(self) -> None:
        run = _suite(_case("t", PASSED), _case("t", FAILED))
        report = analyze_junit_runs([run, _run(t="passed")])
        self.assertEqual(report.tests[0].classification, FLAKY)
        self.assertEqual(report.tests[0].executed_runs, 2)

    def test_xml_entity_payload_rejected(self) -> None:
        with self.assertRaises(ValueError):
            analyze_junit_runs([_run(a="passed"), DOCTYPE_BOMB])

    def test_malformed_xml_rejected(self) -> None:
        with self.assertRaises(ValueError):
            analyze_junit_runs(["<testsuites><testcase"])

    def test_type_errors(self) -> None:
        with self.assertRaises(TypeError):
            analyze_junit_runs("<testsuites/>")
        with self.assertRaises(TypeError):
            analyze_junit_runs([None])  # type: ignore[list-item]


class TestRendering(unittest.TestCase):
    def setUp(self) -> None:
        self.report = analyze_junit_runs(
            [
                _run(a="passed", b="failed", c="passed"),
                _run(a="failed", b="passed", c="passed"),
                _run(a="passed", b="failed", c="passed"),
            ]
        )

    def test_json_is_sorted_and_deterministic(self) -> None:
        first = to_json(self.report)
        self.assertEqual(first, to_json(self.report))
        payload = json.loads(first)
        self.assertEqual(payload["runs"], 3)
        self.assertEqual([t["identifier"] for t in payload["tests"]], ["pkg.b", "pkg.a", "pkg.c"])
        self.assertEqual(payload["tests"][0]["classification"], FLAKY)
        self.assertEqual(payload["tests"][2]["classification"], STABLE_PASS)
        self.assertEqual(list(payload["tests"][0].keys()), sorted(payload["tests"][0].keys()))
        self.assertTrue(first.endswith("\n"))

    def test_markdown_table_ranked(self) -> None:
        text = to_markdown(self.report)
        rows = [line for line in text.splitlines() if line.startswith("| ") and "Rank" not in line]
        self.assertEqual(len(rows), 3)
        self.assertTrue(rows[0].startswith("| 1 | pkg.b |"))
        self.assertIn("| 0.3333 |", rows[0])
        self.assertIn("| - |", rows[0])
        self.assertTrue(rows[1].startswith("| 2 | pkg.a |"))
        self.assertIn("| 0.6667 |", rows[1])

    def test_markdown_escapes_pipes(self) -> None:
        report = analyze_junit_runs([_suite(_case("x|y", PASSED))])
        self.assertIn("pkg.x\\|y", to_markdown(report))

    def test_empty_report_rendering(self) -> None:
        report = analyze_junit_runs([])
        self.assertIn("_No executed tests found._", to_markdown(report))
        self.assertEqual(json.loads(to_json(report)), {"runs": 0, "tests": []})


if __name__ == "__main__":
    unittest.main()
