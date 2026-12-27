import json
import unittest

from repo_ready.junit_flakiness_d27o10c_181 import (
    FLAKY,
    NEWLY_REGRESSED,
    STABLE_FAIL,
    STABLE_PASS,
    CaseResult,
    classify_junit_runs,
    classify_runs,
    parse_junit_run,
    report_to_json,
    report_to_markdown,
)

BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"


def case(identifier: str, status: str = "passed", duration: float = 0.0) -> CaseResult:
    return CaseResult(identifier, status, duration)


def suite(*cases: str) -> str:
    return "<testsuites><testsuite>" + "".join(cases) + "</testsuite></testsuites>"


def tc(name: str, child: str = "", time: str | None = None) -> str:
    attr = f' time="{time}"' if time is not None else ""
    if child:
        return f'<testcase classname="pkg" name="{name}"{attr}>{child}</testcase>'
    return f'<testcase classname="pkg" name="{name}"{attr}/>'


FAIL = "<failure/>"
SKIP = "<skipped/>"


class TestParseJunitRun(unittest.TestCase):
    def test_statuses_and_durations_in_report_order(self) -> None:
        xml = suite(
            tc("a", time="0.5"),
            tc("b", FAIL, time="1.25"),
            tc("c", "<error/>"),
            tc("d", SKIP),
        )
        self.assertEqual(
            parse_junit_run(xml),
            (
                CaseResult("pkg.a", "passed", 0.5),
                CaseResult("pkg.b", "failed", 1.25),
                CaseResult("pkg.c", "failed", 0.0),
                CaseResult("pkg.d", "skipped", 0.0),
            ),
        )

    def test_namespaced_and_nested_cases_are_collected(self) -> None:
        xml = (
            '<t:testsuites xmlns:t="urn:x"><t:testsuite>'
            '<t:testcase classname="C" name="n"><t:failure/></t:testcase>'
            "</t:testsuite></t:testsuites>"
        )
        self.assertEqual(parse_junit_run(xml), (CaseResult("C.n", "failed", 0.0),))

    def test_empty_inputs_yield_no_cases(self) -> None:
        for text in ("", "  \n\t", BOM, "<testsuites/>", "<testsuite></testsuite>"):
            self.assertEqual(parse_junit_run(text), ())

    def test_bom_is_tolerated(self) -> None:
        self.assertEqual(
            parse_junit_run(BOM + suite(tc("a"))), (CaseResult("pkg.a", "passed", 0.0),)
        )

    def test_doctype_is_rejected(self) -> None:
        xml = '<!DOCTYPE t [<!ENTITY x "y">]><testsuite><testcase name="&x;"/></testsuite>'
        with self.assertRaisesRegex(ValueError, "DOCTYPE or ENTITY"):
            parse_junit_run(xml)

    def test_entity_declaration_is_rejected_even_after_prolog(self) -> None:
        xml = (
            '<?xml version="1.0"?>\n<testsuite>\n'
            '<!ENTITY xxe SYSTEM "file:///etc/passwd">\n'
            '<testcase name="&xxe;"/></testsuite>'
        )
        with self.assertRaisesRegex(ValueError, "DOCTYPE or ENTITY"):
            parse_junit_run(xml)

    def test_malformed_xml_raises_without_content(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            parse_junit_run("<testsuite><testcase name='hunter2'></testsuite>")
        self.assertNotIn("hunter2", str(ctx.exception))
        self.assertIsNone(ctx.exception.__cause__)

    def test_unexpected_root_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "root"):
            parse_junit_run("<report><testcase name='a'/></report>")

    def test_bad_time_attributes_are_rejected(self) -> None:
        for bad in ("abc", "-1", "nan", "inf"):
            with self.subTest(time=bad):
                with self.assertRaises(ValueError):
                    parse_junit_run(suite(tc("a", time=bad)))

    def test_blank_time_means_zero(self) -> None:
        self.assertEqual(parse_junit_run(suite(tc("a", time=" ")))[0].duration, 0.0)

    def test_non_string_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_junit_run(b"<testsuite/>")  # type: ignore[arg-type]


class TestClassifyRuns(unittest.TestCase):
    def test_stable_pass_and_stable_fail(self) -> None:
        report = classify_runs(
            [
                [case("ok"), case("bad", "failed")],
                [case("ok"), case("bad", "failed")],
            ]
        )
        by_id = {t.identifier: t for t in report.tests}
        self.assertEqual(by_id["ok"].classification, STABLE_PASS)
        self.assertEqual(by_id["ok"].pass_rate, 1.0)
        self.assertEqual(by_id["ok"].flakiness, 0.0)
        self.assertEqual(by_id["bad"].classification, STABLE_FAIL)
        self.assertEqual(by_id["bad"].pass_rate, 0.0)
        self.assertEqual(report.counts[STABLE_PASS], 1)
        self.assertEqual(report.counts[STABLE_FAIL], 1)

    def test_single_failing_run_is_stable_fail(self) -> None:
        report = classify_runs([[case("x", "failed")]])
        self.assertEqual(report.tests[0].classification, STABLE_FAIL)
        self.assertEqual(report.tests[0].flakiness, 0.0)

    def test_clean_regression_is_newly_regressed(self) -> None:
        runs = [[case("t")], [case("t")], [case("t", "failed")]]
        test = classify_runs(runs).tests[0]
        self.assertEqual(test.classification, NEWLY_REGRESSED)
        self.assertEqual(test.passed_runs, 2)
        self.assertEqual(test.failed_runs, 1)
        self.assertAlmostEqual(test.pass_rate, 2 / 3)
        self.assertAlmostEqual(test.flakiness, 0.5)

    def test_regression_then_recovery_is_flaky(self) -> None:
        runs = [[case("t")], [case("t", "failed")], [case("t")]]
        test = classify_runs(runs).tests[0]
        self.assertEqual(test.classification, FLAKY)
        self.assertAlmostEqual(test.flakiness, 1.0)

    def test_failure_then_pass_is_flaky_not_regressed(self) -> None:
        runs = [[case("t", "failed")], [case("t")]]
        self.assertEqual(classify_runs(runs).tests[0].classification, FLAKY)

    def test_alternating_outcomes_flakiness_and_p95(self) -> None:
        runs = [
            [case("t", "passed", 1.0)],
            [case("t", "failed", 2.0)],
            [case("t", "passed", 3.0)],
            [case("t", "failed", 4.0)],
            [case("t", "passed", 10.0)],
        ]
        test = classify_runs(runs).tests[0]
        self.assertEqual(test.classification, FLAKY)
        self.assertEqual(test.executed_runs, 5)
        self.assertEqual(test.failed_runs, 2)
        self.assertAlmostEqual(test.pass_rate, 0.6)
        self.assertAlmostEqual(test.flakiness, 1.0)
        self.assertEqual(test.duration_p95, 10.0)

    def test_p95_nearest_rank_over_twenty_runs(self) -> None:
        runs = [[case("t", "passed", float(i))] for i in range(1, 21)]
        self.assertEqual(classify_runs(runs).tests[0].duration_p95, 19.0)

    def test_skipped_runs_are_not_executions(self) -> None:
        runs = [[case("t", "skipped")], [case("t")], [case("t", "skipped")], [case("t")]]
        test = classify_runs(runs).tests[0]
        self.assertEqual(test.classification, STABLE_PASS)
        self.assertEqual(test.executed_runs, 2)
        self.assertEqual(test.skipped_runs, 2)
        self.assertEqual(test.flakiness, 0.0)

    def test_only_skipped_test_is_omitted(self) -> None:
        report = classify_runs([[case("s", "skipped")], [case("s", "skipped")]])
        self.assertEqual(report.tests, ())
        self.assertEqual(report.run_count, 2)

    def test_duplicate_identifier_in_one_run_failure_wins(self) -> None:
        run = [case("t", "skipped"), case("t", "passed"), case("t", "failed")]
        test = classify_runs([run]).tests[0]
        self.assertEqual(test.classification, STABLE_FAIL)
        self.assertEqual(test.executed_runs, 1)

    def test_missing_test_in_a_run_is_not_counted(self) -> None:
        runs = [[case("a")], [case("b")], [case("a", "failed")]]
        test = {t.identifier: t for t in classify_runs(runs).tests}["a"]
        self.assertEqual(test.executed_runs, 2)
        self.assertEqual(test.classification, NEWLY_REGRESSED)
        self.assertEqual(test.skipped_runs, 1)

    def test_empty_runs(self) -> None:
        report = classify_runs([])
        self.assertEqual(report.run_count, 0)
        self.assertEqual(report.tests, ())
        self.assertEqual(report.counts, {STABLE_PASS: 0, STABLE_FAIL: 0, FLAKY: 0, NEWLY_REGRESSED: 0})

    def test_ranking_by_flakiness_then_failures_then_name(self) -> None:
        runs = [
            [case("b", "failed"), case("a", "failed"), case("c"), case("z")],
            [case("b", "failed"), case("a"), case("c", "failed"), case("z")],
            [case("b", "failed"), case("a", "failed"), case("c"), case("z")],
        ]
        report = classify_runs(runs)
        self.assertEqual([t.identifier for t in report.tests], ["a", "c", "b", "z"])

    def test_invalid_inputs_raise(self) -> None:
        with self.assertRaises(TypeError):
            classify_runs("nope")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            classify_runs([[("a", "passed", 0.0)]])  # type: ignore[list-item]
        with self.assertRaises(ValueError):
            classify_runs([[case("a", "weird")]])
        with self.assertRaises(ValueError):
            classify_runs([[case("a", "passed", -1.0)]])


class TestClassifyJunitRuns(unittest.TestCase):
    def test_end_to_end_from_xml(self) -> None:
        report = classify_junit_runs(
            [
                suite(tc("a", time="1"), tc("b", FAIL, time="2")),
                suite(tc("a", time="3"), tc("b", time="2")),
                suite(tc("a", FAIL, time="5"), tc("b", time="2")),
            ]
        )
        by_id = {t.identifier: t for t in report.tests}
        self.assertEqual(by_id["pkg.a"].classification, NEWLY_REGRESSED)
        self.assertEqual(by_id["pkg.a"].duration_p95, 5.0)
        self.assertEqual(by_id["pkg.b"].classification, FLAKY)
        self.assertEqual(report.run_count, 3)

    def test_non_sequence_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            classify_junit_runs("<testsuite/>")

    def test_entity_in_any_run_fails_closed(self) -> None:
        with self.assertRaises(ValueError):
            classify_junit_runs([suite(tc("a")), '<!DOCTYPE x [<!ENTITY e "v">]><testsuite/>'])


class TestRendering(unittest.TestCase):
    def setUp(self) -> None:
        self.report = classify_runs(
            [
                [case("a|x"), case("b", "failed"), case("c")],
                [case("a|x", "failed"), case("b", "failed"), case("c")],
            ]
        )

    def test_json_is_sorted_and_deterministic(self) -> None:
        text = report_to_json(self.report)
        self.assertEqual(text, report_to_json(self.report))
        data = json.loads(text)
        self.assertEqual(data["run_count"], 2)
        self.assertEqual(data["counts"][STABLE_FAIL], 1)
        self.assertEqual(data["counts"][NEWLY_REGRESSED], 1)
        self.assertEqual(data["tests"][0]["identifier"], "a|x")
        self.assertEqual(list(data["tests"][0]), sorted(data["tests"][0]))

    def test_markdown_table_rows_are_ranked_and_escaped(self) -> None:
        lines = report_to_markdown(self.report).splitlines()
        self.assertEqual(lines[0], "# Flakiness triage (2 runs)")
        self.assertEqual(lines[4], "| 1 | a\\|x | newly_regressed | 1 | 1 | 0.5000 | 1.0000 | 0.0000 |")
        self.assertEqual(lines[5], "| 2 | b | stable_fail | 2 | 0 | 0.0000 | 0.0000 | 0.0000 |")
        self.assertEqual(len(lines), 7)

    def test_failed_then_passed_then_failed_is_flaky_with_full_flakiness(self) -> None:
        runs = [[case("t", "failed")], [case("t")], [case("t", "failed")]]
        test = classify_runs(runs).tests[0]
        self.assertEqual(test.classification, FLAKY)
        self.assertAlmostEqual(test.flakiness, 1.0)
        self.assertAlmostEqual(test.pass_rate, 1 / 3)

    def test_single_run_p95_is_its_only_duration(self) -> None:
        test = classify_runs([[case("t", "passed", 0.75)]]).tests[0]
        self.assertEqual(test.duration_p95, 0.75)
        self.assertEqual(test.executed_runs, 1)

    def test_empty_report_json_has_zero_counts(self) -> None:
        data = json.loads(report_to_json(classify_runs([])))
        self.assertEqual(data["tests"], [])
        self.assertEqual(data["run_count"], 0)
        self.assertEqual(data["counts"][FLAKY], 0)

    def test_markdown_empty_report(self) -> None:
        text = report_to_markdown(classify_runs([]))
        self.assertIn("(no executed tests)", text)


if __name__ == "__main__":
    unittest.main()
