import json
import unittest

from repo_ready.junit_flakiness_d27o9a_019 import (
    FLAKY,
    NEWLY_REGRESSED,
    STABLE_FAIL,
    STABLE_PASS,
    CaseResult,
    classify_runs,
    parse_junit_run,
    report_to_json,
    report_to_markdown,
)


def run_xml(cases):
    """Build a JUnit document from (name, status, time) triples."""
    parts = []
    for name, status, time in cases:
        attrs = f'classname="suite" name="{name}" time="{time}"'
        if status == "failed":
            body = "<failure message='x'/>"
        elif status == "skipped":
            body = "<skipped/>"
        else:
            body = ""
        parts.append(f"<testcase {attrs}>{body}</testcase>" if body else f"<testcase {attrs}/>")
    return "<testsuites><testsuite>" + "".join(parts) + "</testsuite></testsuites>"


RUN1 = run_xml(
    [
        ("a", "passed", 0.1),
        ("b", "failed", 0.5),
        ("c", "skipped", 0),
        ("d", "passed", 1.0),
        ("e", "passed", 0.2),
        ("f", "failed", 0.3),
    ]
)
RUN2 = run_xml(
    [
        ("a", "passed", 0.1),
        ("b", "passed", 0.4),
        ("c", "skipped", 0),
        ("d", "failed", 2.0),
        ("e", "passed", 0.2),
        ("f", "failed", 0.3),
    ]
)
RUN3 = run_xml(
    [
        ("a", "passed", 0.1),
        ("b", "failed", 0.6),
        ("c", "skipped", 0),
        ("d", "passed", 1.5),
        ("e", "failed", 0.2),
        ("f", "failed", 0.3),
    ]
)


class TestParseJunitRun(unittest.TestCase):
    def test_observations_in_order_with_status_and_time(self) -> None:
        cases = parse_junit_run(RUN1)
        self.assertEqual(
            cases[:3],
            (
                CaseResult("suite.a", "passed", 0.1),
                CaseResult("suite.b", "failed", 0.5),
                CaseResult("suite.c", "skipped", 0.0),
            ),
        )
        self.assertEqual(len(cases), 6)

    def test_missing_time_is_zero(self) -> None:
        cases = parse_junit_run('<testsuite><testcase name="t"/></testsuite>')
        self.assertEqual(cases, (CaseResult("t", "passed", 0.0),))

    def test_empty_inputs_yield_no_observations(self) -> None:
        self.assertEqual(parse_junit_run(""), ())
        self.assertEqual(parse_junit_run("  \n"), ())
        self.assertEqual(parse_junit_run("<testsuites/>"), ())

    def test_error_child_counts_as_failed(self) -> None:
        cases = parse_junit_run('<testsuite><testcase name="t"><error/></testcase></testsuite>')
        self.assertEqual(cases[0].status, "failed")

    def test_malformed_xml_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_junit_run("<testsuite>")

    def test_undeclared_entity_reference_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_junit_run('<testsuite><testcase name="&xxe;"/></testsuite>')

    def test_doctype_is_rejected_fail_closed(self) -> None:
        xml = (
            '<!DOCTYPE t [<!ENTITY x "boom">]>'
            '<testsuite><testcase name="&x;"/></testsuite>'
        )
        with self.assertRaisesRegex(ValueError, "DOCTYPE"):
            parse_junit_run(xml)

    def test_invalid_time_values_are_rejected(self) -> None:
        for raw in ("-1", "nan", "inf", "fast"):
            xml = f'<testsuite><testcase name="t" time="{raw}"/></testsuite>'
            with self.assertRaises(ValueError, msg=raw):
                parse_junit_run(xml)

    def test_non_string_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_junit_run(b"<testsuite/>")  # type: ignore[arg-type]


class TestClassifyRuns(unittest.TestCase):
    def setUp(self) -> None:
        self.report = classify_runs([RUN1, RUN2, RUN3])
        self.by_name = {test.identifier: test for test in self.report.tests}

    def test_run_and_classification_counts(self) -> None:
        self.assertEqual(self.report.runs, 3)
        self.assertEqual(self.report.count(STABLE_PASS), 1)
        self.assertEqual(self.report.count(STABLE_FAIL), 1)
        self.assertEqual(self.report.count(FLAKY), 2)
        self.assertEqual(self.report.count(NEWLY_REGRESSED), 1)
        self.assertEqual(self.report.skipped_only, ("suite.c",))

    def test_stable_pass(self) -> None:
        test = self.by_name["suite.a"]
        self.assertEqual(test.classification, STABLE_PASS)
        self.assertEqual((test.executed, test.passed, test.failed, test.skipped), (3, 3, 0, 0))
        self.assertAlmostEqual(test.pass_rate, 1.0)
        self.assertAlmostEqual(test.flakiness, 0.0)
        self.assertAlmostEqual(test.duration_p95, 0.1)

    def test_flaky_with_failure_then_pass_then_failure(self) -> None:
        test = self.by_name["suite.b"]
        self.assertEqual(test.classification, FLAKY)
        self.assertEqual((test.passed, test.failed), (1, 2))
        self.assertAlmostEqual(test.pass_rate, 1 / 3)
        self.assertAlmostEqual(test.flakiness, 1 / 3)
        self.assertAlmostEqual(test.duration_p95, 0.6)

    def test_flaky_with_pass_fail_pass(self) -> None:
        test = self.by_name["suite.d"]
        self.assertEqual(test.classification, FLAKY)
        self.assertAlmostEqual(test.pass_rate, 2 / 3)
        self.assertAlmostEqual(test.flakiness, 1 / 3)
        self.assertAlmostEqual(test.duration_p95, 2.0)

    def test_newly_regressed_passes_then_fails(self) -> None:
        test = self.by_name["suite.e"]
        self.assertEqual(test.classification, NEWLY_REGRESSED)
        self.assertAlmostEqual(test.pass_rate, 2 / 3)
        self.assertAlmostEqual(test.flakiness, 1 / 3)

    def test_stable_fail(self) -> None:
        test = self.by_name["suite.f"]
        self.assertEqual(test.classification, STABLE_FAIL)
        self.assertAlmostEqual(test.pass_rate, 0.0)
        self.assertAlmostEqual(test.duration_p95, 0.3)

    def test_skipped_tests_are_not_classified(self) -> None:
        self.assertNotIn("suite.c", self.by_name)
        self.assertEqual(self.report.skipped_only, ("suite.c",))

    def test_skipped_observations_are_excluded_from_executed(self) -> None:
        report = classify_runs([run_xml([("s", "skipped", 0)]), run_xml([("s", "passed", 0.5)])])
        test = report.tests[0]
        self.assertEqual((test.classification, test.executed, test.skipped), (STABLE_PASS, 1, 1))
        self.assertAlmostEqual(test.pass_rate, 1.0)

    def test_newly_regressed_needs_an_earlier_pass(self) -> None:
        report = classify_runs([run_xml([("t", "failed", 0)]), run_xml([("t", "failed", 0)])])
        self.assertEqual(report.tests[0].classification, STABLE_FAIL)

    def test_ranking_by_flakiness_then_failures_then_name(self) -> None:
        self.assertEqual(
            [test.identifier for test in self.report.tests],
            ["suite.b", "suite.d", "suite.e", "suite.f", "suite.a"],
        )

    def test_equal_flakiness_is_ranked_by_failure_count(self) -> None:
        runs = [
            run_xml([("a", "passed", 0), ("b", "passed", 0)]),
            run_xml([("a", "failed", 0), ("b", "failed", 0)]),
            run_xml([("b", "passed", 0)]),
            run_xml([("b", "failed", 0)]),
        ]
        report = classify_runs(runs)
        self.assertEqual([t.identifier for t in report.tests], ["suite.b", "suite.a"])
        self.assertAlmostEqual(report.tests[0].flakiness, report.tests[1].flakiness)
        self.assertEqual((report.tests[0].failed, report.tests[1].failed), (2, 1))

    def test_single_run_classification(self) -> None:
        report = classify_runs([RUN1])
        self.assertEqual(self.by_name_of(report, "suite.b").classification, STABLE_FAIL)
        self.assertEqual(self.by_name_of(report, "suite.a").classification, STABLE_PASS)

    def test_empty_suites_yield_no_tests(self) -> None:
        report = classify_runs(["<testsuites/>", "   "])
        self.assertEqual(report.runs, 2)
        self.assertEqual(report.tests, ())
        self.assertEqual(report.skipped_only, ())

    def test_all_skipped_test_listed_separately(self) -> None:
        report = classify_runs([run_xml([("z", "skipped", 0)])])
        self.assertEqual(report.tests, ())
        self.assertEqual(report.skipped_only, ("suite.z",))

    def test_p95_nearest_rank_over_twenty_runs(self) -> None:
        runs = [run_xml([("t", "passed", value)]) for value in range(1, 21)]
        test = classify_runs(runs).tests[0]
        self.assertAlmostEqual(test.duration_p95, 19.0)

    def test_deterministic(self) -> None:
        self.assertEqual(classify_runs([RUN1, RUN2, RUN3]), self.report)

    @staticmethod
    def by_name_of(report, name):
        return next(test for test in report.tests if test.identifier == name)

    def test_invalid_inputs(self) -> None:
        with self.assertRaises(ValueError):
            classify_runs([])
        with self.assertRaises(TypeError):
            classify_runs(RUN1)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            classify_runs([RUN1, 5])  # type: ignore[list-item]
        with self.assertRaises(ValueError):
            classify_runs([RUN1, "<testsuite>"])


class TestRendering(unittest.TestCase):
    def setUp(self) -> None:
        self.report = classify_runs([RUN1, RUN2, RUN3])

    def test_json_is_sorted_and_deterministic(self) -> None:
        text = report_to_json(self.report)
        self.assertEqual(text, report_to_json(classify_runs([RUN1, RUN2, RUN3])))
        data = json.loads(text)
        self.assertEqual(data["runs"], 3)
        self.assertEqual(data["counts"][FLAKY], 2)
        self.assertEqual(data["skipped_only"], ["suite.c"])
        self.assertEqual(data["tests"][0]["identifier"], "suite.b")
        self.assertEqual(data["tests"][0]["failed"], 2)
        self.assertEqual(list(data["tests"][0]), sorted(data["tests"][0]))

    def test_markdown_table_is_ranked(self) -> None:
        text = report_to_markdown(self.report)
        lines = text.splitlines()
        self.assertEqual(lines[0], "# Flaky-test triage (3 runs)")
        self.assertIn("| 1 | suite.b | flaky | 0.3333 | 0.3333 | 2 | 3 | 0 | 0.600 |", lines)
        self.assertIn("| 5 | suite.a | stable_pass | 1.0000 | 0.0000 | 0 | 3 | 0 | 0.100 |", lines)
        self.assertIn("- suite.c", lines)

    def test_markdown_escapes_pipes(self) -> None:
        report = classify_runs([run_xml([("a|b", "passed", 0)])])
        self.assertIn("suite.a\\|b", report_to_markdown(report))


if __name__ == "__main__":
    unittest.main()
