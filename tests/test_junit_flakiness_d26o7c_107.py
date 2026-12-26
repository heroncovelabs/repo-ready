import json
import unittest

from repo_ready.junit_flakiness_d26o7c_107 import (
    FLAKY,
    NEWLY_REGRESSED,
    STABLE_FAIL,
    STABLE_PASS,
    TestOutcome,
    analyze_runs,
    parse_run,
    to_json,
    to_markdown,
)


def run(*cases: tuple[str, str, str]) -> str:
    """Build a JUnit document from (name, time, kind) tuples.

    kind is one of "pass", "fail", "skip".
    """
    body = []
    for name, time, kind in cases:
        inner = {
            "pass": "",
            "fail": "<failure/>",
            "skip": "<skipped/>",
        }[kind]
        body.append(f'<testcase classname="suite" name="{name}" time="{time}">{inner}</testcase>')
    return "<testsuites><testsuite>" + "".join(body) + "</testsuite></testsuites>"


class TestParseRun(unittest.TestCase):
    def test_outcomes_in_report_order(self) -> None:
        outcomes = parse_run(run(("a", "0.5", "pass"), ("b", "1", "fail"), ("c", "2", "skip")))
        self.assertEqual(
            outcomes,
            (
                TestOutcome("suite.a", "passed", 0.5),
                TestOutcome("suite.b", "failed", 1.0),
                TestOutcome("suite.c", "skipped", 2.0),
            ),
        )

    def test_missing_time_is_zero(self) -> None:
        self.assertEqual(parse_run("<testsuite><testcase name='x'/></testsuite>")[0].duration, 0.0)

    def test_empty_input_yields_no_outcomes(self) -> None:
        self.assertEqual(parse_run("  \n"), ())
        self.assertEqual(parse_run("<testsuites/>"), ())

    def test_doctype_is_rejected(self) -> None:
        xml = '<!DOCTYPE t [<!ENTITY x "y">]><testsuite><testcase name="&x;"/></testsuite>'
        with self.assertRaisesRegex(ValueError, "DOCTYPE"):
            parse_run(xml)

    def test_malformed_xml_is_rejected_without_content(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            parse_run("<testsuite><testcase name='hunter2'>")
        self.assertNotIn("hunter2", str(ctx.exception))

    def test_invalid_time_is_rejected(self) -> None:
        for bad in ("abc", "-1", "nan", "inf"):
            with self.subTest(time=bad):
                with self.assertRaises(ValueError):
                    parse_run(f"<testsuite><testcase name='x' time='{bad}'/></testsuite>")

    def test_non_string_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_run(b"<testsuite/>")  # type: ignore[arg-type]


class TestAnalyzeRuns(unittest.TestCase):
    def test_empty_runs_rejected(self) -> None:
        with self.assertRaises(ValueError):
            analyze_runs([])

    def test_non_sequence_rejected(self) -> None:
        with self.assertRaises(TypeError):
            analyze_runs("<testsuite/>")
        with self.assertRaises(TypeError):
            analyze_runs(None)  # type: ignore[arg-type]

    def test_classifications_across_ordered_runs(self) -> None:
        runs = [
            run(("always_ok", "1", "pass"), ("always_bad", "1", "fail"),
                ("flip", "1", "pass"), ("regress", "1", "pass")),
            run(("always_ok", "1", "pass"), ("always_bad", "1", "fail"),
                ("flip", "1", "fail"), ("regress", "1", "pass")),
            run(("always_ok", "1", "pass"), ("always_bad", "1", "fail"),
                ("flip", "1", "pass"), ("regress", "1", "fail")),
        ]
        report = analyze_runs(runs)
        self.assertEqual(report.run_count, 3)
        by_name = {t.identifier: t for t in report.tests}
        self.assertEqual(by_name["suite.always_ok"].classification, STABLE_PASS)
        self.assertEqual(by_name["suite.always_bad"].classification, STABLE_FAIL)
        self.assertEqual(by_name["suite.flip"].classification, FLAKY)
        self.assertEqual(by_name["suite.regress"].classification, NEWLY_REGRESSED)

    def test_exact_rates_and_transitions(self) -> None:
        runs = [
            run(("t", "1.0", "pass")),
            run(("t", "2.0", "fail")),
            run(("t", "3.0", "pass")),
            run(("t", "4.0", "pass")),
        ]
        t = analyze_runs(runs).tests[0]
        self.assertEqual((t.executed_runs, t.passed_runs, t.failed_runs), (4, 3, 1))
        self.assertEqual(t.pass_rate, 0.75)
        self.assertEqual(t.flakiness, 2 / 3)
        self.assertEqual(t.duration_p95, 4.0)

    def test_p95_nearest_rank(self) -> None:
        runs = [run(("t", str(i), "pass")) for i in range(1, 21)]
        self.assertEqual(analyze_runs(runs).tests[0].duration_p95, 19.0)

    def test_skipped_runs_do_not_count(self) -> None:
        runs = [
            run(("t", "1", "skip")),
            run(("t", "1", "pass")),
            run(("t", "1", "skip")),
            run(("t", "1", "pass")),
        ]
        t = analyze_runs(runs).tests[0]
        self.assertEqual(t.classification, STABLE_PASS)
        self.assertEqual((t.executed_runs, t.skipped_runs), (2, 2))
        self.assertEqual(t.pass_rate, 1.0)
        self.assertEqual(t.flakiness, 0.0)

    def test_only_skipped_is_never_executed(self) -> None:
        report = analyze_runs([run(("b", "1", "skip"), ("a", "1", "skip")), run(("b", "1", "skip"))])
        self.assertEqual(report.tests, ())
        self.assertEqual(report.never_executed, ("suite.a", "suite.b"))

    def test_empty_suite_run_counts_but_has_no_tests(self) -> None:
        report = analyze_runs(["<testsuites/>", "  "])
        self.assertEqual(report.run_count, 2)
        self.assertEqual(report.tests, ())
        self.assertEqual(report.never_executed, ())

    def test_single_run_has_zero_flakiness(self) -> None:
        t = analyze_runs([run(("x", "1", "fail"))]).tests[0]
        self.assertEqual(t.classification, STABLE_FAIL)
        self.assertEqual(t.flakiness, 0.0)
        self.assertEqual(t.pass_rate, 0.0)

    def test_ranking_by_flakiness_then_failures_then_name(self) -> None:
        runs = [
            run(("b", "1", "pass"), ("a", "1", "pass"), ("c", "1", "fail")),
            run(("b", "1", "fail"), ("a", "1", "pass"), ("c", "1", "fail")),
        ]
        names = [t.identifier for t in analyze_runs(runs).tests]
        self.assertEqual(names, ["suite.b", "suite.c", "suite.a"])

    def test_deterministic_output(self) -> None:
        runs = [run(("b", "1", "pass")), run(("b", "1", "fail"))]
        self.assertEqual(to_json(analyze_runs(runs)), to_json(analyze_runs(runs)))


class TestRendering(unittest.TestCase):
    def test_json_is_sorted_and_parseable(self) -> None:
        report = analyze_runs([run(("t", "1", "pass"), ("s", "1", "skip")), run(("t", "1", "fail"))])
        data = json.loads(to_json(report))
        self.assertEqual(data["run_count"], 2)
        self.assertEqual(data["never_executed"], ["suite.s"])
        self.assertEqual(data["tests"][0]["classification"], NEWLY_REGRESSED)
        self.assertEqual(data["tests"][0]["pass_rate"], 0.5)
        self.assertEqual(list(data["tests"][0]), sorted(data["tests"][0]))

    def test_markdown_table_rows(self) -> None:
        report = analyze_runs([run(("t", "1", "pass")), run(("t", "1", "fail"))])
        text = to_markdown(report)
        self.assertIn("| 1 | suite.t | newly_regressed | 1 | 2 | 0.5000 | 1.000 | 1.0000 |", text)
        self.assertIn("# Flakiness triage (2 runs)", text)
