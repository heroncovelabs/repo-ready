import json
import unittest

from repo_ready.junit_flakiness_d24e1_337 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    RunCase,
    aggregate_runs,
    analyze_runs,
    parse_junit_run,
    to_json,
    to_markdown,
)


def _suite(*cases: str) -> str:
    return f"<testsuites><testsuite name='s'>{''.join(cases)}</testsuite></testsuites>"


def _ok(name: str, time: str = "1.0") -> str:
    return f"<testcase classname='m' name='{name}' time='{time}'/>"


def _bad(name: str, time: str = "1.0") -> str:
    return f"<testcase classname='m' name='{name}' time='{time}'><failure message='x'/></testcase>"


def _skip(name: str) -> str:
    return f"<testcase classname='m' name='{name}' time='0'><skipped/></testcase>"


class TestParseJunitRun(unittest.TestCase):
    def test_outcomes_and_durations(self) -> None:
        cases = parse_junit_run(_suite(_ok("a", "0.5"), _bad("b", "2"), _skip("c")))
        self.assertEqual(
            cases,
            (
                RunCase("m.a", PASSED, 0.5),
                RunCase("m.b", FAILED, 2.0),
                RunCase("m.c", SKIPPED, 0.0),
            ),
        )

    def test_error_child_counts_as_failure_and_missing_time_is_zero(self) -> None:
        xml = "<testsuite><testcase name='e'><error/></testcase><testcase name='p'/></testsuite>"
        self.assertEqual(
            parse_junit_run(xml),
            (RunCase("e", FAILED, 0.0), RunCase("p", PASSED, 0.0)),
        )

    def test_namespaced_and_unnamed_cases(self) -> None:
        xml = "<ns:testsuites xmlns:ns='urn:x'><ns:testcase/></ns:testsuites>"
        self.assertEqual(parse_junit_run(xml), (RunCase("<unnamed>", PASSED, 0.0),))

    def test_empty_suites_yield_no_cases(self) -> None:
        self.assertEqual(parse_junit_run(""), ())
        self.assertEqual(parse_junit_run("  \n"), ())
        self.assertEqual(parse_junit_run("<testsuites/>"), ())
        self.assertEqual(parse_junit_run(_suite()), ())

    def test_duplicate_identifier_in_one_run_is_merged(self) -> None:
        cases = parse_junit_run(_suite(_ok("a", "1"), _bad("a", "2")))
        self.assertEqual(cases, (RunCase("m.a", FAILED, 3.0),))

    def test_rejects_doctype(self) -> None:
        xml = "<?xml version='1.0'?><!DOCTYPE testsuites><testsuites/>"
        with self.assertRaises(ValueError):
            parse_junit_run(xml)

    def test_rejects_entity_payload(self) -> None:
        xml = (
            "<!DOCTYPE t [<!ENTITY e 'boom'>]>"
            "<testsuites><testcase name='&e;'/></testsuites>"
        )
        with self.assertRaises(ValueError):
            parse_junit_run(xml)

    def test_rejects_entity_declaration_after_bom_and_comment(self) -> None:
        xml = "\ufeff<!-- c --><!doctype x><testsuites/>"
        with self.assertRaises(ValueError):
            parse_junit_run(xml)

    def test_rejects_malformed_xml_without_echoing_content(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            parse_junit_run("<testsuites><testcase name='secret-token'></testsuites>")
        self.assertNotIn("secret-token", str(ctx.exception))

    def test_rejects_invalid_time(self) -> None:
        for bad in ("abc", "-1", "nan", "inf"):
            with self.subTest(time=bad), self.assertRaises(ValueError):
                parse_junit_run(_suite(_ok("a", bad)))

    def test_type_error_for_non_string(self) -> None:
        with self.assertRaises(TypeError):
            parse_junit_run(None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            parse_junit_run(b"<testsuites/>")  # type: ignore[arg-type]


class TestClassification(unittest.TestCase):
    def _category(self, *statuses: str) -> str:
        runs = [[RunCase("t", status, 1.0)] for status in statuses]
        report = aggregate_runs(runs)
        self.assertEqual(len(report.tests), 1)
        return report.tests[0].category

    def test_stable_pass(self) -> None:
        self.assertEqual(self._category(PASSED, PASSED, PASSED), STABLE_PASS)

    def test_stable_fail(self) -> None:
        self.assertEqual(self._category(FAILED), STABLE_FAIL)
        self.assertEqual(self._category(FAILED, FAILED), STABLE_FAIL)

    def test_newly_regressed_pass_then_fail_tail(self) -> None:
        self.assertEqual(self._category(PASSED, PASSED, FAILED), NEWLY_REGRESSED)
        self.assertEqual(self._category(PASSED, FAILED, FAILED), NEWLY_REGRESSED)

    def test_fail_then_pass_is_flaky(self) -> None:
        self.assertEqual(self._category(FAILED, PASSED), FLAKY)

    def test_alternating_is_flaky(self) -> None:
        self.assertEqual(self._category(PASSED, FAILED, PASSED, FAILED), FLAKY)

    def test_regression_that_recovers_then_fails_is_flaky(self) -> None:
        self.assertEqual(self._category(PASSED, FAILED, PASSED, FAILED, FAILED), FLAKY)

    def test_skipped_runs_do_not_affect_classification(self) -> None:
        self.assertEqual(
            self._category(PASSED, SKIPPED, PASSED), STABLE_PASS
        )
        self.assertEqual(
            self._category(PASSED, SKIPPED, FAILED), NEWLY_REGRESSED
        )

    def test_skipped_only_test_is_left_out(self) -> None:
        report = aggregate_runs([[RunCase("s", SKIPPED, 0.0)], [RunCase("s", SKIPPED, 0.0)]])
        self.assertEqual(report.tests, ())
        self.assertEqual(report.run_count, 2)


class TestMetrics(unittest.TestCase):
    def test_pass_rate_flakiness_and_skipped_counts(self) -> None:
        runs = [
            [RunCase("t", PASSED, 1.0)],
            [RunCase("t", FAILED, 1.0)],
            [RunCase("t", SKIPPED, 0.0)],
            [RunCase("t", PASSED, 1.0)],
        ]
        test = aggregate_runs(runs).tests[0]
        self.assertEqual(test.runs, 3)
        self.assertEqual(test.passed, 2)
        self.assertEqual(test.failed, 1)
        self.assertEqual(test.skipped, 1)
        self.assertAlmostEqual(test.pass_rate, 2 / 3)
        self.assertEqual(test.flakiness, 1.0)  # 2 transitions over 2 gaps

    def test_single_run_has_zero_flakiness(self) -> None:
        test = aggregate_runs([[RunCase("t", PASSED, 1.0)]]).tests[0]
        self.assertEqual(test.flakiness, 0.0)
        self.assertEqual(test.pass_rate, 1.0)

    def test_p95_nearest_rank(self) -> None:
        durations = [float(i) for i in range(1, 21)]  # 1..20
        runs = [[RunCase("t", PASSED, d)] for d in durations]
        self.assertEqual(aggregate_runs(runs).tests[0].duration_p95, 19.0)

        runs = [[RunCase("t", PASSED, 4.0)]]
        self.assertEqual(aggregate_runs(runs).tests[0].duration_p95, 4.0)

    def test_p95_ignores_skipped_durations(self) -> None:
        runs = [[RunCase("t", PASSED, 2.0)], [RunCase("t", SKIPPED, 99.0)]]
        self.assertEqual(aggregate_runs(runs).tests[0].duration_p95, 2.0)

    def test_empty_run_list(self) -> None:
        report = aggregate_runs([])
        self.assertEqual(report.run_count, 0)
        self.assertEqual(report.tests, ())
        self.assertEqual(analyze_runs([]).tests, ())

    def test_empty_runs_in_sequence(self) -> None:
        report = analyze_runs([_suite(), _suite(_bad("a"))])
        self.assertEqual(report.run_count, 2)
        self.assertEqual(report.tests[0].category, STABLE_FAIL)

    def test_analyze_runs_rejects_bare_string_and_bad_items(self) -> None:
        with self.assertRaises(TypeError):
            analyze_runs("<testsuites/>")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            analyze_runs([None])  # type: ignore[list-item]
        with self.assertRaises(ValueError):
            analyze_runs(["<!DOCTYPE x><testsuites/>"])


class TestRanking(unittest.TestCase):
    def test_ranked_by_flakiness_then_failures_then_identifier(self) -> None:
        runs = [
            [RunCase("b", PASSED, 1), RunCase("a", PASSED, 1), RunCase("c", FAILED, 1), RunCase("d", PASSED, 1)],
            [RunCase("b", FAILED, 1), RunCase("a", PASSED, 1), RunCase("c", FAILED, 1), RunCase("d", FAILED, 1)],
        ]
        report = aggregate_runs(runs)
        self.assertEqual([t.identifier for t in report.tests], ["b", "d", "c", "a"])


class TestRendering(unittest.TestCase):
    def setUp(self) -> None:
        self.report = analyze_runs(
            [
                _suite(_ok("stable"), _bad("flip|pipe"), _ok("reg")),
                _suite(_ok("stable"), _ok("flip|pipe"), _bad("reg")),
                _suite(_ok("stable"), _bad("flip|pipe"), _bad("reg")),
            ]
        )

    def test_json_is_deterministic_and_sorted(self) -> None:
        first = to_json(self.report)
        self.assertEqual(first, to_json(self.report))
        data = json.loads(first)
        self.assertEqual(data["run_count"], 3)
        self.assertEqual(
            [t["identifier"] for t in data["tests"]],
            [t.identifier for t in self.report.tests],
        )
        self.assertEqual(list(data["tests"][0].keys()), sorted(data["tests"][0].keys()))

    def test_json_empty_report(self) -> None:
        data = json.loads(to_json(analyze_runs([])))
        self.assertEqual(data, {"run_count": 0, "tests": []})

    def test_markdown_table_ranked_and_escaped(self) -> None:
        text = to_markdown(self.report)
        lines = text.splitlines()
        self.assertEqual(lines[0], "Runs analyzed: 3")
        self.assertIn("| Rank | Test | Category |", lines[2])
        rows = lines[4:]
        self.assertEqual(len(rows), 3)
        self.assertTrue(rows[0].startswith("| 1 | m.flip\\|pipe | flaky |"))
        self.assertIn("| newly_regressed |", "\n".join(rows))
        self.assertIn("| stable_pass |", "\n".join(rows))

    def test_markdown_empty_report_has_header_only(self) -> None:
        lines = to_markdown(analyze_runs([])).splitlines()
        self.assertEqual(len(lines), 4)


if __name__ == "__main__":
    unittest.main()
