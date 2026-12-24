import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d24a6_076 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    TestResult,
    classify_junit_reports,
    classify_runs,
    parse_junit_xml,
    render_json,
    render_markdown,
)


def _suite(*cases: str) -> str:
    return "<testsuites><testsuite name='s'>" + "".join(cases) + "</testsuite></testsuites>"


def _case(name: str, outcome: str = "", time: str = "0.1") -> str:
    body = {"fail": "<failure message='x'/>", "error": "<error/>", "skip": "<skipped/>"}
    return (
        f"<testcase classname='pkg.T' name='{name}' time='{time}'>"
        f"{body.get(outcome, '')}</testcase>"
    )


class ParseJunitXmlTest(unittest.TestCase):
    def test_parses_outcomes_and_durations(self) -> None:
        results = parse_junit_xml(
            _suite(_case("a"), _case("b", "fail", "1.5"), _case("c", "error"), _case("d", "skip"))
        )
        self.assertEqual(
            results,
            (
                TestResult("pkg.T.a", PASSED, 0.1),
                TestResult("pkg.T.b", FAILED, 1.5),
                TestResult("pkg.T.c", FAILED, 0.1),
                TestResult("pkg.T.d", SKIPPED, 0.1),
            ),
        )

    def test_single_testsuite_root_and_missing_time(self) -> None:
        results = parse_junit_xml("<testsuite><testcase name='only'/></testsuite>")
        self.assertEqual(results, (TestResult("only", PASSED, 0.0),))

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), ())
        self.assertEqual(parse_junit_xml("<testsuite tests='0'></testsuite>"), ())

    def test_rejects_doctype_and_entities(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE t [<!ENTITY x "boom">]>'
            "<testsuites>&x;</testsuites>",
            '<!DOCTYPE t SYSTEM "file:///etc/passwd"><testsuites/>',
            '<testsuites><!ENTITY x "y"></testsuites>',
            "<!doctype testsuites><testsuites/>",
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaisesRegex(ValueError, "DOCTYPE or ENTITY"):
                    parse_junit_xml(payload)

    def test_rejects_invalid_documents(self) -> None:
        for payload in ["", "   ", "<testsuites>", "<html/>"]:
            with self.subTest(payload=payload):
                with self.assertRaises(ValueError):
                    parse_junit_xml(payload)
        with self.assertRaises(ValueError):
            parse_junit_xml(_suite(_case("a", time="soon")))
        with self.assertRaises(TypeError):
            parse_junit_xml(b"<testsuites/>")  # type: ignore[arg-type]


class ClassifyRunsTest(unittest.TestCase):
    def _classify(self, *histories: str) -> dict:
        outcome = {"P": "", "F": "fail", "S": "skip"}
        runs = []
        for index in range(len(histories[0])):
            cases = [
                _case(f"t{n}", outcome[history[index]])
                for n, history in enumerate(histories)
                if history[index] != "-"
            ]
            runs.append(_suite(*cases))
        report = classify_junit_reports(runs)
        return {test.identifier: test for test in report.tests}

    def test_multi_run_transitions(self) -> None:
        tests = self._classify("PPPP", "FFFF", "PPFF", "PFPP", "FPPP", "PFPF")
        self.assertEqual(tests["pkg.T.t0"].classification, STABLE_PASS)
        self.assertEqual(tests["pkg.T.t1"].classification, STABLE_FAIL)
        self.assertEqual(tests["pkg.T.t2"].classification, NEWLY_REGRESSED)
        self.assertEqual(tests["pkg.T.t3"].classification, FLAKY)
        self.assertEqual(tests["pkg.T.t4"].classification, FLAKY)
        self.assertEqual(tests["pkg.T.t5"].classification, FLAKY)
        self.assertEqual(tests["pkg.T.t2"].pass_rate, Fraction(1, 2))
        self.assertEqual(tests["pkg.T.t3"].pass_rate, Fraction(3, 4))
        self.assertEqual(tests["pkg.T.t5"].flakiness, Fraction(1))
        self.assertEqual(tests["pkg.T.t3"].flakiness, Fraction(2, 3))

    def test_skipped_runs_are_ignored_for_classification(self) -> None:
        tests = self._classify("PSF", "SSP", "PSP")
        regressed = tests["pkg.T.t0"]
        self.assertEqual(regressed.classification, NEWLY_REGRESSED)
        self.assertEqual((regressed.passed, regressed.failed, regressed.skipped), (1, 1, 1))
        self.assertEqual(regressed.history, (PASSED, SKIPPED, FAILED))
        self.assertEqual(tests["pkg.T.t1"].classification, STABLE_PASS)
        self.assertEqual(tests["pkg.T.t1"].pass_rate, Fraction(1))

    def test_skipped_only_and_missing_runs(self) -> None:
        report = classify_runs(
            [
                [TestResult("a", SKIPPED, 0.0), TestResult("b", PASSED, 1.0)],
                [TestResult("a", SKIPPED, 0.0)],
                [TestResult("a", SKIPPED, 0.0), TestResult("b", FAILED, 2.0)],
            ]
        )
        self.assertEqual(report.skipped_only, ("a",))
        self.assertEqual([t.identifier for t in report.tests], ["b"])
        self.assertEqual(report.tests[0].classification, NEWLY_REGRESSED)
        self.assertEqual(report.tests[0].history, (PASSED, FAILED))

    def test_duplicate_cases_in_one_run_keep_worst_outcome(self) -> None:
        report = classify_runs(
            [[TestResult("a", PASSED, 1.0), TestResult("a", FAILED, 3.0)]]
        )
        self.assertEqual(report.tests[0].history, (FAILED,))
        self.assertEqual(report.tests[0].duration_p95, 3.0)

    def test_duration_p95_nearest_rank(self) -> None:
        runs = [[TestResult("a", PASSED, float(seconds))] for seconds in range(1, 21)]
        runs.append([TestResult("a", SKIPPED, 99.0)])
        report = classify_runs(runs)
        self.assertEqual(report.tests[0].duration_p95, 19.0)

    def test_empty_inputs(self) -> None:
        report = classify_runs([])
        self.assertEqual((report.run_count, report.tests, report.skipped_only), (0, (), ()))
        report = classify_junit_reports(["<testsuites/>", "<testsuite/>"])
        self.assertEqual(report.run_count, 2)
        self.assertEqual(report.tests, ())

    def test_ranking_by_flakiness_then_failures(self) -> None:
        report = classify_runs(
            [
                [TestResult(n, s, 0.0) for n, s in run]
                for run in [
                    [("z", PASSED), ("y", FAILED), ("x", PASSED), ("w", FAILED), ("v", PASSED)],
                    [("z", FAILED), ("y", PASSED), ("x", PASSED), ("w", FAILED), ("v", FAILED)],
                    [("z", PASSED), ("y", FAILED), ("x", PASSED), ("w", FAILED), ("v", FAILED)],
                ]
            ]
        )
        self.assertEqual([t.identifier for t in report.tests], ["y", "z", "v", "w", "x"])


class RenderTest(unittest.TestCase):
    def _report(self):
        return classify_junit_reports(
            [
                _suite(_case("a"), _case("b|c"), _case("s", "skip")),
                _suite(_case("a", "fail"), _case("b|c"), _case("s", "skip")),
                _suite(_case("a"), _case("b|c", "fail", "2"), _case("s", "skip")),
            ]
        )

    def test_json_is_sorted_and_deterministic(self) -> None:
        text = render_json(self._report())
        self.assertEqual(text, render_json(self._report()))
        payload = json.loads(text)
        self.assertEqual(list(payload), sorted(payload))
        self.assertEqual(payload["run_count"], 3)
        self.assertEqual(
            payload["summary"],
            {FLAKY: 1, NEWLY_REGRESSED: 1, STABLE_FAIL: 0, STABLE_PASS: 0},
        )
        self.assertEqual(payload["skipped_only"], ["pkg.T.s"])
        first = payload["tests"][0]
        self.assertEqual(first["identifier"], "pkg.T.a")
        self.assertEqual(first["pass_rate"], "2/3")
        self.assertEqual(first["flakiness"], "1")
        self.assertEqual(first["history"], [PASSED, FAILED, PASSED])
        self.assertEqual(payload["tests"][1]["duration_p95"], 2.0)

    def test_markdown_table(self) -> None:
        lines = render_markdown(self._report()).splitlines()
        self.assertEqual(lines[0], "# Flaky test triage (3 runs)")
        self.assertEqual(lines[4], "| 1 | pkg.T.a | flaky | 2/3 | 2 | 1 | 0 | 1 | 0.100 |")
        self.assertEqual(
            lines[5], "| 2 | pkg.T.b\\|c | newly_regressed | 2/3 | 2 | 1 | 0 | 1/2 | 2.000 |"
        )
        self.assertEqual(lines[-1], "- pkg.T.s")

    def test_markdown_empty_report(self) -> None:
        text = render_markdown(classify_runs([]))
        self.assertIn("_no executed tests_", text)


if __name__ == "__main__":
    unittest.main()
