import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d26o7c_031 import (
    FLAKY,
    NEWLY_REGRESSED,
    NOT_RUN,
    STABLE_FAIL,
    STABLE_PASS,
    RunResult,
    TestExecution,
    classify_runs,
    parse_junit_run,
    report_to_json,
    report_to_markdown,
)


def _suite(*cases: str) -> str:
    return "<testsuite>" + "".join(cases) + "</testsuite>"


def _ok(name: str, time: str = "1.0") -> str:
    return f'<testcase classname="C" name="{name}" time="{time}"/>'


def _fail(name: str, time: str = "1.0") -> str:
    return f'<testcase classname="C" name="{name}" time="{time}"><failure/></testcase>'


def _skip(name: str) -> str:
    return f'<testcase classname="C" name="{name}"><skipped/></testcase>'


def _run(label: str, *executions: tuple[str, str, float]) -> RunResult:
    return RunResult(
        label=label,
        executions=tuple(TestExecution(i, s, d) for i, s, d in executions),
    )


class TestParseJunitRun(unittest.TestCase):
    def test_executions_in_report_order_with_durations(self) -> None:
        run = parse_junit_run("r1", _suite(_ok("a", "0.5"), _fail("b", "2"), _skip("c")))
        self.assertEqual(run.label, "r1")
        self.assertEqual(
            run.executions,
            (
                TestExecution("C.a", "passed", 0.5),
                TestExecution("C.b", "failed", 2.0),
                TestExecution("C.c", "skipped", 0.0),
            ),
        )

    def test_empty_suite_gives_no_executions(self) -> None:
        self.assertEqual(parse_junit_run("r", "<testsuites/>").executions, ())

    def test_label_is_stripped(self) -> None:
        self.assertEqual(parse_junit_run("  run  ", "<testsuite/>").label, "run")

    def test_blank_label_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_junit_run("   ", "<testsuite/>")

    def test_non_string_label_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_junit_run(1, "<testsuite/>")  # type: ignore[arg-type]

    def test_doctype_is_rejected(self) -> None:
        xml = '<!DOCTYPE t [<!ENTITY x "y">]><testsuite><testcase name="&x;"/></testsuite>'
        with self.assertRaisesRegex(ValueError, "DOCTYPE"):
            parse_junit_run("r", xml)

    def test_malformed_xml_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_junit_run("r", "<testsuite>")

    def test_negative_time_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_junit_run("r", _suite(_ok("a", "-1")))

    def test_non_numeric_time_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_junit_run("r", _suite(_ok("a", "fast")))

    def test_infinite_time_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_junit_run("r", _suite(_ok("a", "inf")))


class TestClassifyRuns(unittest.TestCase):
    def test_stable_pass_and_stable_fail(self) -> None:
        report = classify_runs(
            [
                _run("r1", ("a", "passed", 1.0), ("b", "failed", 1.0)),
                _run("r2", ("a", "passed", 1.0), ("b", "failed", 1.0)),
            ]
        )
        by_name = {t.identifier: t for t in report.tests}
        self.assertEqual(by_name["a"].classification, STABLE_PASS)
        self.assertEqual(by_name["b"].classification, STABLE_FAIL)
        self.assertEqual(by_name["a"].pass_rate, Fraction(1, 1))
        self.assertEqual(by_name["b"].pass_rate, Fraction(0, 1))

    def test_flaky_when_pass_and_fail_mixed(self) -> None:
        report = classify_runs(
            [
                _run("r1", ("a", "failed", 1.0)),
                _run("r2", ("a", "passed", 1.0)),
                _run("r3", ("a", "failed", 1.0)),
            ]
        )
        test = report.tests[0]
        self.assertEqual(test.classification, FLAKY)
        self.assertEqual(test.pass_rate, Fraction(1, 3))
        self.assertEqual((test.passes, test.failures), (1, 2))

    def test_newly_regressed_after_stable_passes(self) -> None:
        report = classify_runs(
            [
                _run("r1", ("a", "passed", 1.0)),
                _run("r2", ("a", "passed", 1.0)),
                _run("r3", ("a", "failed", 1.0)),
            ]
        )
        self.assertEqual(report.tests[0].classification, NEWLY_REGRESSED)
        self.assertEqual(report.tests[0].pass_rate, Fraction(2, 3))

    def test_recovered_test_is_flaky_not_regressed(self) -> None:
        report = classify_runs(
            [
                _run("r1", ("a", "passed", 1.0)),
                _run("r2", ("a", "failed", 1.0)),
                _run("r3", ("a", "passed", 1.0)),
            ]
        )
        self.assertEqual(report.tests[0].classification, FLAKY)

    def test_fail_then_pass_then_fail_is_flaky(self) -> None:
        report = classify_runs(
            [
                _run("r1", ("a", "passed", 1.0)),
                _run("r2", ("a", "failed", 1.0)),
                _run("r3", ("a", "passed", 1.0)),
                _run("r4", ("a", "failed", 1.0)),
            ]
        )
        self.assertEqual(report.tests[0].classification, FLAKY)

    def test_first_run_failure_is_stable_fail_when_never_passed(self) -> None:
        report = classify_runs(
            [
                _run("r1", ("a", "failed", 1.0)),
                _run("r2", ("a", "failed", 1.0)),
            ]
        )
        self.assertEqual(report.tests[0].classification, STABLE_FAIL)

    def test_single_passing_run_is_stable_pass(self) -> None:
        report = classify_runs([_run("r1", ("a", "passed", 1.0))])
        self.assertEqual(report.tests[0].classification, STABLE_PASS)

    def test_skipped_runs_do_not_count_as_executions(self) -> None:
        report = classify_runs(
            [
                _run("r1", ("a", "passed", 1.0)),
                _run("r2", ("a", "skipped", 0.0)),
                _run("r3", ("a", "passed", 1.0)),
            ]
        )
        test = report.tests[0]
        self.assertEqual(test.classification, STABLE_PASS)
        self.assertEqual(test.executed_runs, 2)
        self.assertEqual(test.runs_seen, 3)
        self.assertEqual(test.skips, 1)
        self.assertEqual(test.pass_rate, Fraction(1, 1))

    def test_only_skipped_is_not_run(self) -> None:
        report = classify_runs([_run("r1", ("a", "skipped", 0.0))])
        test = report.tests[0]
        self.assertEqual(test.classification, NOT_RUN)
        self.assertEqual(test.executed_runs, 0)
        self.assertIsNone(test.pass_rate)
        self.assertIsNone(test.duration_p95)

    def test_test_missing_from_some_runs_counts_only_executions(self) -> None:
        report = classify_runs(
            [
                _run("r1", ("a", "passed", 1.0)),
                _run("r2", ("b", "failed", 1.0)),
                _run("r3", ("a", "failed", 1.0)),
            ]
        )
        by_name = {t.identifier: t for t in report.tests}
        self.assertEqual(by_name["a"].classification, NEWLY_REGRESSED)
        self.assertEqual(by_name["a"].runs_seen, 2)
        self.assertEqual(by_name["b"].classification, STABLE_FAIL)

    def test_duration_p95_nearest_rank(self) -> None:
        durations = [float(i) for i in range(1, 21)]  # 1..20
        report = classify_runs(
            [_run(f"r{i}", ("a", "passed", d)) for i, d in enumerate(durations)]
        )
        # ceil(0.95 * 20) = 19 -> 19th smallest value
        self.assertEqual(report.tests[0].duration_p95, 19.0)

    def test_duration_p95_single_value(self) -> None:
        report = classify_runs([_run("r1", ("a", "passed", 4.5))])
        self.assertEqual(report.tests[0].duration_p95, 4.5)

    def test_tests_are_sorted_and_counts_complete(self) -> None:
        report = classify_runs(
            [_run("r1", ("z", "passed", 1.0), ("a", "failed", 1.0), ("m", "skipped", 0.0))]
        )
        self.assertEqual([t.identifier for t in report.tests], ["a", "m", "z"])
        self.assertEqual(
            report.counts(),
            {STABLE_PASS: 1, STABLE_FAIL: 1, FLAKY: 0, NEWLY_REGRESSED: 0, NOT_RUN: 1},
        )
        self.assertEqual(report.run_labels, ("r1",))

    def test_empty_suite_run_contributes_nothing(self) -> None:
        report = classify_runs(
            [
                _run("r1", ("a", "passed", 1.0)),
                parse_junit_run("r2", "<testsuites/>"),
                _run("r3", ("a", "failed", 1.0)),
            ]
        )
        self.assertEqual(report.run_labels, ("r1", "r2", "r3"))
        test = report.tests[0]
        self.assertEqual(test.runs_seen, 2)
        self.assertEqual(test.executed_runs, 2)
        self.assertEqual(test.classification, NEWLY_REGRESSED)

    def test_empty_run_list_rejected(self) -> None:
        with self.assertRaises(ValueError):
            classify_runs([])

    def test_duplicate_labels_rejected(self) -> None:
        with self.assertRaises(ValueError):
            classify_runs([_run("r1"), _run("r1")])

    def test_wrong_element_type_rejected(self) -> None:
        with self.assertRaises(TypeError):
            classify_runs(["not a run"])  # type: ignore[list-item]

    def test_deterministic(self) -> None:
        runs = [_run("r1", ("a", "failed", 1.0)), _run("r2", ("a", "passed", 2.0))]
        self.assertEqual(classify_runs(runs), classify_runs(runs))


class TestRendering(unittest.TestCase):
    def setUp(self) -> None:
        self.report = classify_runs(
            [
                _run("r1", ("steady", "passed", 1.0), ("flip", "failed", 2.0), ("bad", "failed", 1.0), ("gone", "skipped", 0.0)),
                _run("r2", ("steady", "passed", 1.0), ("flip", "passed", 2.0), ("bad", "failed", 1.0)),
            ]
        )

    def test_json_is_sorted_and_exact(self) -> None:
        payload = json.loads(report_to_json(self.report))
        self.assertEqual(payload["run_labels"], ["r1", "r2"])
        self.assertEqual(
            payload["counts"],
            {STABLE_PASS: 1, STABLE_FAIL: 1, FLAKY: 1, NEWLY_REGRESSED: 0, NOT_RUN: 1},
        )
        flip = next(t for t in payload["tests"] if t["identifier"] == "flip")
        self.assertEqual(flip["pass_rate"], "1/2")
        self.assertEqual(flip["classification"], FLAKY)
        self.assertEqual(flip["duration_p95"], 2.0)

    def test_json_output_is_deterministic(self) -> None:
        self.assertEqual(report_to_json(self.report), report_to_json(self.report))
        text = report_to_json(self.report)
        self.assertEqual(text, json.dumps(json.loads(text), sort_keys=True, indent=2) + "\n")

    def test_markdown_ranks_flaky_before_stable(self) -> None:
        lines = report_to_markdown(self.report).splitlines()
        self.assertEqual(len(lines), 2 + 3)  # header, separator, three ranked tests
        self.assertIn("| 1 | flip | flaky | 1/2 | 1 | 2.000 |", lines[2])
        # "bad" (0/2, 2 failures) ranks above "steady" (2/2, 0 failures)
        self.assertIn("| 2 | bad | stable_fail | 0/2 | 2 | 1.000 |", lines[3])
        self.assertIn("| 3 | steady | stable_pass | 2/2 | 0 | 1.000 |", lines[4])
        self.assertNotIn("gone", report_to_markdown(self.report))

    def test_markdown_ties_broken_by_failure_count_then_name(self) -> None:
        report = classify_runs(
            [
                _run("r1", ("a", "passed", 1.0), ("b", "failed", 1.0), ("c", "passed", 1.0)),
                _run("r2", ("a", "failed", 1.0), ("b", "passed", 1.0), ("c", "failed", 1.0)),
                _run("r3", ("b", "failed", 1.0)),
                _run("r4", ("b", "passed", 1.0)),
            ]
        )
        # a: p,f -> 1/2 pass, 1 failure; c: same; b: f,p,f,p -> 1/2 pass, 2 failures.
        # Equal flakiness: b ranks first (more failures); a and c tie -> name order.
        rows = report_to_markdown(report).splitlines()[2:]
        names = [row.split("|")[2].strip() for row in rows]
        self.assertEqual(names, ["b", "a", "c"])

    def test_renderers_reject_wrong_type(self) -> None:
        with self.assertRaises(TypeError):
            report_to_json({})  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            report_to_markdown(None)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
