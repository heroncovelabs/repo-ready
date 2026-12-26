import json
import unittest

from repo_ready.junit_flakiness_d25o6a_155 import (
    FLAKY,
    NEWLY_REGRESSED,
    STABLE_FAIL,
    STABLE_PASS,
    TestResult,
    classify_runs,
    parse_junit_run,
    report_to_json,
    report_to_markdown,
)


def suite(*cases: str) -> str:
    return "<testsuite>" + "".join(cases) + "</testsuite>"


def case(name: str, status: str = "pass", time: str = "") -> str:
    attr = f' time="{time}"' if time else ""
    if status == "pass":
        return f'<testcase classname="C" name="{name}"{attr}/>'
    if status == "fail":
        return f'<testcase classname="C" name="{name}"{attr}><failure/></testcase>'
    return f'<testcase classname="C" name="{name}"{attr}><skipped/></testcase>'


class TestParseJunitRun(unittest.TestCase):
    def test_statuses_durations_and_identifiers(self) -> None:
        xml = suite(
            case("a", "pass", "0.5"),
            case("b", "fail", "1.25"),
            case("c", "skip"),
            '<testcase name="solo"><error/></testcase>',
        )
        self.assertEqual(
            parse_junit_run(xml),
            (
                TestResult("C.a", "passed", 0.5),
                TestResult("C.b", "failed", 1.25),
                TestResult("C.c", "skipped", 0.0),
                TestResult("solo", "failed", 0.0),
            ),
        )

    def test_namespaced_nested_and_empty(self) -> None:
        xml = (
            '<t:testsuites xmlns:t="urn:x"><t:testsuite>'
            '<t:testcase classname="C" name="n"><t:failure/></t:testcase>'
            "</t:testsuite></t:testsuites>"
        )
        self.assertEqual(parse_junit_run(xml), (TestResult("C.n", "failed", 0.0),))
        self.assertEqual(parse_junit_run("<testsuites/>"), ())
        self.assertEqual(parse_junit_run(""), ())
        self.assertEqual(parse_junit_run(" \n\t"), ())

    def test_entities_and_doctype_are_rejected(self) -> None:
        bomb = (
            '<!DOCTYPE t [<!ENTITY a "aaaa">]>'
            "<testsuite><testcase name='&a;'/></testsuite>"
        )
        entity_only = '<testsuite><!ENTITY x "y"><testcase name="a"/></testsuite>'
        for text in (bomb, entity_only):
            with self.assertRaisesRegex(ValueError, "DOCTYPE or ENTITY"):
                parse_junit_run(text)

    def test_malformed_and_bad_time_raise(self) -> None:
        with self.assertRaises(ValueError):
            parse_junit_run("<testsuite>")
        for bad in ("abc", "-1", "nan", "inf"):
            with self.assertRaises(ValueError):
                parse_junit_run(suite(case("a", "pass", bad)))

    def test_type_error_for_non_string(self) -> None:
        with self.assertRaises(TypeError):
            parse_junit_run(b"<testsuite/>")  # type: ignore[arg-type]


class TestClassifyRuns(unittest.TestCase):
    def test_stable_pass_and_stable_fail(self) -> None:
        runs = [suite(case("p", "pass")), suite(case("p", "pass"), case("f", "fail"))]
        report = classify_runs(runs)
        by_id = {t.identifier: t for t in report.tests}
        self.assertEqual(by_id["C.p"].classification, STABLE_PASS)
        self.assertEqual(by_id["C.p"].pass_rate, 1.0)
        self.assertEqual(by_id["C.f"].classification, STABLE_FAIL)
        self.assertEqual(by_id["C.f"].pass_rate, 0.0)
        self.assertEqual(report.runs, 2)

    def test_flaky_pass_rate_and_flips(self) -> None:
        runs = [
            suite(case("x", "pass")),
            suite(case("x", "fail")),
            suite(case("x", "pass")),
            suite(case("x", "pass")),
        ]
        (test,) = classify_runs(runs).tests
        self.assertEqual(test.classification, FLAKY)
        self.assertEqual((test.runs_executed, test.passed, test.failed), (4, 3, 1))
        self.assertEqual(test.pass_rate, 0.75)
        self.assertEqual(test.flips, 2)

    def test_newly_regressed_requires_pass_history_then_fail(self) -> None:
        runs = [suite(case("r", "pass")), suite(case("r", "pass")), suite(case("r", "fail"))]
        (test,) = classify_runs(runs).tests
        self.assertEqual(test.classification, NEWLY_REGRESSED)
        self.assertEqual(test.flips, 1)

    def test_fail_then_pass_is_flaky_not_regressed(self) -> None:
        runs = [suite(case("h", "fail")), suite(case("h", "pass"))]
        (test,) = classify_runs(runs).tests
        self.assertEqual(test.classification, FLAKY)

    def test_single_failing_run_is_stable_fail_not_regressed(self) -> None:
        (test,) = classify_runs([suite(case("s", "fail"))]).tests
        self.assertEqual(test.classification, STABLE_FAIL)

    def test_skipped_attempts_are_excluded_from_rate(self) -> None:
        runs = [suite(case("k", "pass")), suite(case("k", "skip")), suite(case("k", "pass"))]
        (test,) = classify_runs(runs).tests
        self.assertEqual(test.classification, STABLE_PASS)
        self.assertEqual((test.runs_executed, test.skipped_runs), (2, 1))
        self.assertEqual(test.flips, 0)

    def test_skipped_only_tests_are_listed_separately(self) -> None:
        report = classify_runs([suite(case("z", "skip")), suite(case("z", "skip"))])
        self.assertEqual(report.tests, ())
        self.assertEqual(report.skipped_only, ("C.z",))

    def test_empty_suites_produce_empty_report(self) -> None:
        report = classify_runs(["<testsuites/>", ""])
        self.assertEqual((report.runs, report.tests, report.skipped_only), (2, (), ()))

    def test_p95_is_nearest_rank(self) -> None:
        runs = [suite(case("t", "pass", str(i))) for i in range(1, 21)]
        (test,) = classify_runs(runs).tests
        self.assertEqual(test.p95_duration, 19.0)

    def test_ranking_by_flips_then_failures_then_identifier(self) -> None:
        runs = [
            suite(case("a", "pass"), case("b", "fail"), case("c", "pass"), case("d", "fail")),
            suite(case("a", "fail"), case("b", "fail"), case("c", "pass"), case("d", "fail")),
        ]
        order = [t.identifier for t in classify_runs(runs).tests]
        self.assertEqual(order, ["C.a", "C.b", "C.d", "C.c"])

    def test_invalid_run_inputs(self) -> None:
        with self.assertRaises(ValueError):
            classify_runs([])
        with self.assertRaises(TypeError):
            classify_runs("<testsuite/>")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            classify_runs([b"<testsuite/>"])  # type: ignore[list-item]
        with self.assertRaises(ValueError):
            classify_runs(["<testsuite>"])


class TestReports(unittest.TestCase):
    def _report(self):
        runs = [
            suite(case("a", "pass", "1.0"), case("b", "fail", "2.0")),
            suite(case("a", "fail", "3.0"), case("b", "fail", "2.0"), case("z", "skip")),
        ]
        return classify_runs(runs)

    def test_json_contents_and_sorted_keys(self) -> None:
        text = report_to_json(self._report())
        self.assertTrue(text.endswith("\n"))
        payload = json.loads(text)
        self.assertEqual(payload["runs"], 2)
        self.assertEqual(payload["skipped_only"], ["C.z"])
        self.assertEqual(
            payload["tests"],
            [
                {
                    "identifier": "C.a",
                    "classification": "newly_regressed",
                    "runs_executed": 2,
                    "passed": 1,
                    "failed": 1,
                    "skipped_runs": 0,
                    "pass_rate": 0.5,
                    "flips": 1,
                    "p95_duration": 3.0,
                },
                {
                    "identifier": "C.b",
                    "classification": "stable_fail",
                    "runs_executed": 2,
                    "passed": 0,
                    "failed": 2,
                    "skipped_runs": 0,
                    "pass_rate": 0.0,
                    "flips": 0,
                    "p95_duration": 2.0,
                },
            ],
        )
        self.assertEqual(text, json.dumps(payload, sort_keys=True, indent=2) + "\n")

    def test_json_is_deterministic(self) -> None:
        self.assertEqual(report_to_json(self._report()), report_to_json(self._report()))

    def test_markdown_table_rows_are_ranked(self) -> None:
        text = report_to_markdown(self._report())
        lines = text.splitlines()
        self.assertEqual(lines[0], "# Flakiness triage (2 runs)")
        self.assertEqual(
            lines[4],
            "| 1 | C.a | newly_regressed | 2 | 1 | 1 | 0.5000 | 1 | 3.000 |",
        )
        self.assertEqual(
            lines[5],
            "| 2 | C.b | stable_fail | 2 | 0 | 2 | 0.0000 | 0 | 2.000 |",
        )
        self.assertIn("## Skipped in every run", lines)
        self.assertEqual(lines[-1], "- C.z")

    def test_markdown_escapes_pipes_and_omits_empty_skip_section(self) -> None:
        report = classify_runs([suite('<testcase classname="C" name="x|y"/>')])
        text = report_to_markdown(report)
        self.assertIn("| 1 | C.x\\|y | stable_pass | 1 | 1 | 0 | 1.0000 | 0 | 0.000 |", text)
        self.assertNotIn("Skipped in every run", text)
