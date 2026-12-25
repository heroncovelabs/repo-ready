import unittest

from repo_ready.junit_flakiness_d25o6a_095 import (
    FLAKY,
    NEWLY_REGRESSED,
    SKIPPED_ONLY,
    STABLE_FAIL,
    STABLE_PASS,
    aggregate_junit_reports,
    aggregate_runs,
    classify,
    duration_p95,
    pass_rate,
    to_json,
    to_markdown,
)


def run_xml(*cases: str) -> str:
    return "<testsuite>" + "".join(cases) + "</testsuite>"


PASS = '<testcase classname="C" name="{name}" time="{time}"/>'
FAIL = '<testcase classname="C" name="{name}" time="{time}"><failure/></testcase>'
SKIP = '<testcase classname="C" name="{name}" time="{time}"><skipped/></testcase>'


def case(template: str, name: str, time: str = "1") -> str:
    return template.format(name=name, time=time)


class TestClassify(unittest.TestCase):
    def test_stable_pass_and_stable_fail(self) -> None:
        self.assertEqual(classify(["passed", "passed"]), STABLE_PASS)
        self.assertEqual(classify(["failed"]), STABLE_FAIL)
        self.assertEqual(classify(["failed", "failed", "failed"]), STABLE_FAIL)

    def test_pass_then_fail_is_newly_regressed(self) -> None:
        self.assertEqual(classify(["passed", "passed", "failed"]), NEWLY_REGRESSED)

    def test_fail_then_pass_is_flaky(self) -> None:
        self.assertEqual(classify(["failed", "passed"]), FLAKY)

    def test_alternating_is_flaky(self) -> None:
        self.assertEqual(classify(["passed", "failed", "passed", "failed"]), FLAKY)

    def test_failure_then_pass_then_fail_is_flaky(self) -> None:
        self.assertEqual(classify(["failed", "passed", "failed"]), FLAKY)

    def test_skips_are_ignored_for_classification(self) -> None:
        self.assertEqual(classify(["passed", "skipped", "passed"]), STABLE_PASS)
        self.assertEqual(classify(["passed", "skipped", "failed"]), NEWLY_REGRESSED)
        self.assertEqual(classify(["skipped", "failed"]), STABLE_FAIL)

    def test_only_skips_is_skipped_only(self) -> None:
        self.assertEqual(classify(["skipped", "skipped"]), SKIPPED_ONLY)

    def test_empty_and_unknown_statuses_raise(self) -> None:
        with self.assertRaises(ValueError):
            classify([])
        with self.assertRaises(ValueError):
            classify(["passed", "error"])


class TestPassRateAndP95(unittest.TestCase):
    def test_pass_rate_rounds_to_four_decimals(self) -> None:
        self.assertEqual(pass_rate(2, 1), 0.6667)
        self.assertEqual(pass_rate(3, 0), 1.0)
        self.assertEqual(pass_rate(0, 4), 0.0)

    def test_pass_rate_none_without_decided_runs(self) -> None:
        self.assertIsNone(pass_rate(0, 0))

    def test_pass_rate_rejects_bad_counts(self) -> None:
        with self.assertRaises(ValueError):
            pass_rate(-1, 2)
        with self.assertRaises(TypeError):
            pass_rate(1.0, 0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            pass_rate(True, 0)  # type: ignore[arg-type]

    def test_p95_nearest_rank(self) -> None:
        # n=20 -> rank ceil(19) = 19 -> 19th smallest value.
        values = [float(i) for i in range(1, 21)]
        self.assertEqual(duration_p95(values), 19.0)
        self.assertEqual(duration_p95([5.0]), 5.0)
        self.assertEqual(duration_p95([3.0, 1.0, 2.0]), 3.0)

    def test_p95_empty_is_none(self) -> None:
        self.assertIsNone(duration_p95([]))

    def test_p95_rejects_bad_values(self) -> None:
        with self.assertRaises(ValueError):
            duration_p95([1.0, -0.5])
        with self.assertRaises(ValueError):
            duration_p95([float("nan")])
        with self.assertRaises(TypeError):
            duration_p95("12")  # type: ignore[arg-type]


class TestAggregateRuns(unittest.TestCase):
    def test_multi_run_transitions(self) -> None:
        runs = [
            [("a", "passed", 1.0), ("b", "passed", 1.0), ("c", "failed", 2.0)],
            [("a", "passed", 1.0), ("b", "failed", 1.0), ("c", "passed", 2.0)],
            [("a", "passed", 1.0), ("b", "passed", 1.0), ("c", "failed", 2.0)],
        ]
        report = aggregate_runs(runs)
        self.assertEqual(report.run_count, 3)
        by_id = {t.identifier: t for t in report.tests}
        self.assertEqual(by_id["a"].classification, STABLE_PASS)
        self.assertEqual(by_id["a"].pass_rate, 1.0)
        self.assertEqual(by_id["b"].classification, FLAKY)
        self.assertEqual(by_id["b"].pass_rate, 0.6667)
        self.assertEqual((by_id["b"].passed, by_id["b"].failed), (2, 1))
        # c: failed, passed, failed -> both outcomes seen, so flaky.
        self.assertEqual(by_id["c"].classification, FLAKY)
        self.assertEqual(by_id["c"].pass_rate, 0.3333)
        self.assertEqual(by_id["c"].duration_p95, 2.0)

    def test_absent_tests_are_not_counted(self) -> None:
        report = aggregate_runs([[("a", "failed", 0.5)], [], [("a", "passed", 0.5)]])
        (history,) = report.tests
        self.assertEqual(history.runs, 2)
        self.assertEqual(history.classification, FLAKY)

    def test_skipped_runs_do_not_affect_pass_rate(self) -> None:
        report = aggregate_runs(
            [[("a", "passed", 1.0)], [("a", "skipped", 1.0)], [("a", "failed", 1.0)]]
        )
        (history,) = report.tests
        self.assertEqual((history.passed, history.failed, history.skipped), (1, 1, 1))
        self.assertEqual(history.pass_rate, 0.5)
        self.assertEqual(history.classification, NEWLY_REGRESSED)

    def test_skipped_only_test_has_no_pass_rate(self) -> None:
        report = aggregate_runs([[("s", "skipped", 0.0)], [("s", "skipped", 0.0)]])
        (history,) = report.tests
        self.assertEqual(history.classification, SKIPPED_ONLY)
        self.assertIsNone(history.pass_rate)

    def test_empty_runs(self) -> None:
        report = aggregate_runs([])
        self.assertEqual(report.run_count, 0)
        self.assertEqual(report.tests, ())
        report = aggregate_runs([[], []])
        self.assertEqual((report.run_count, report.tests), (2, ()))

    def test_by_classification_filters(self) -> None:
        report = aggregate_runs([[("a", "passed", 1.0), ("b", "failed", 1.0)]])
        self.assertEqual(
            [t.identifier for t in report.by_classification(STABLE_FAIL)], ["b"]
        )

    def test_invalid_entries_raise(self) -> None:
        with self.assertRaises(TypeError):
            aggregate_runs([[("a", "passed")]])
        with self.assertRaises(ValueError):
            aggregate_runs([[("", "passed", 1.0)]])
        with self.assertRaises(ValueError):
            aggregate_runs([[("a", "error", 1.0)]])
        with self.assertRaises(ValueError):
            aggregate_runs([[("a", "passed", -1.0)]])
        with self.assertRaises(TypeError):
            aggregate_runs([[("a", "passed", True)]])


class TestAggregateJunitReports(unittest.TestCase):
    def test_parses_ordered_xml_runs(self) -> None:
        reports = [
            run_xml(case(PASS, "a", "0.5"), case(FAIL, "b", "2")),
            run_xml(case(FAIL, "a", "1.5"), case(PASS, "b", "2")),
        ]
        report = aggregate_junit_reports(reports)
        by_id = {t.identifier: t for t in report.tests}
        self.assertEqual(report.run_count, 2)
        # C.a: pass then fail -> newly regressed in the latest run.
        self.assertEqual(by_id["C.a"].classification, NEWLY_REGRESSED)
        self.assertEqual(by_id["C.a"].duration_p95, 1.5)
        self.assertEqual(by_id["C.b"].classification, FLAKY)

    def test_skipped_case_in_xml_is_skipped_only(self) -> None:
        xml = run_xml(case(SKIP, "s", "0.2"))
        (history,) = aggregate_junit_reports([xml, xml]).tests
        self.assertEqual(history.classification, SKIPPED_ONLY)
        self.assertEqual((history.runs, history.skipped), (2, 2))
        self.assertIsNone(history.pass_rate)
        self.assertEqual(history.duration_p95, 0.2)

    def test_empty_testsuite_element_is_an_empty_run(self) -> None:
        report = aggregate_junit_reports(["<testsuite name='x'/>", run_xml(case(PASS, "a"))])
        self.assertEqual(report.run_count, 2)
        (history,) = report.tests
        self.assertEqual((history.runs, history.classification), (1, STABLE_PASS))

    def test_missing_time_defaults_to_zero(self) -> None:
        xml = "<testsuite><testcase classname='C' name='n'/></testsuite>"
        (history,) = aggregate_junit_reports([xml]).tests
        self.assertEqual(history.duration_p95, 0.0)

    def test_empty_report_is_an_empty_run(self) -> None:
        report = aggregate_junit_reports(["<testsuites/>", ""])
        self.assertEqual((report.run_count, report.tests), (2, ()))

    def test_entity_payload_is_rejected(self) -> None:
        bad = (
            '<!DOCTYPE t [<!ENTITY a "x">]>'
            "<testsuite><testcase name='&a;'/></testsuite>"
        )
        with self.assertRaisesRegex(ValueError, "DOCTYPE"):
            aggregate_junit_reports([run_xml(case(PASS, "a")), bad])

    def test_invalid_time_is_rejected(self) -> None:
        xml = "<testsuite><testcase name='n' time='soon'/></testsuite>"
        with self.assertRaises(ValueError):
            aggregate_junit_reports([xml])

    def test_non_string_report_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            aggregate_junit_reports([b"<testsuite/>"])  # type: ignore[list-item]


class TestRendering(unittest.TestCase):
    def setUp(self) -> None:
        self.report = aggregate_runs(
            [
                [("ok", "passed", 1.0), ("bad", "failed", 1.0), ("flip", "failed", 1.0)],
                [("ok", "passed", 1.0), ("bad", "failed", 1.0), ("flip", "passed", 3.0)],
            ]
        )

    def test_json_is_sorted_and_ranked(self) -> None:
        payload = to_json(self.report)
        self.assertEqual(payload, to_json(self.report))
        self.assertLess(payload.index('"bad"'), payload.index('"ok"'))
        self.assertLess(payload.index('"flip"'), payload.index('"ok"'))
        self.assertLess(payload.index('"flip"'), payload.index('"bad"'))
        self.assertIn('"run_count": 2', payload)

    def test_markdown_lists_only_non_stable_tests_in_rank_order(self) -> None:
        table = to_markdown(self.report)
        rows = [line for line in table.splitlines() if line.startswith("| 1") or line.startswith("| 2")]
        self.assertEqual(len(rows), 2)
        self.assertIn("`flip`", rows[0])
        self.assertIn("`bad`", rows[1])
        self.assertNotIn("`ok`", table)

    def test_json_for_empty_report(self) -> None:
        payload = to_json(aggregate_runs([]))
        self.assertIn('"run_count": 0', payload)
        self.assertIn('"tests": []', payload)

    def test_markdown_empty_queue(self) -> None:
        report = aggregate_runs([[("ok", "passed", 1.0)]])
        self.assertIn("| - | none", to_markdown(report))


if __name__ == "__main__":
    unittest.main()
