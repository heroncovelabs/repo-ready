import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d24e1_001 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    TestResult,
    analyze_junit_runs,
    classify_runs,
    parse_junit_xml,
    render_json,
    render_markdown,
)


def _case(name, outcome="pass", time="0.1"):
    body = {
        "pass": "",
        "fail": "<failure message='boom'>token=hunter2</failure>",
        "error": "<error type='RuntimeError'/>",
        "skip": "<skipped/>",
    }[outcome]
    return f'<testcase classname="pkg" name="{name}" time="{time}">{body}</testcase>'


def _run(*cases):
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n<testsuites><testsuite name="unit">'
        + "".join(cases)
        + "</testsuite></testsuites>"
    )


def _by_id(report):
    return {test.identifier: test for test in report.tests}


class ParseJunitXmlTest(unittest.TestCase):
    def test_parses_statuses_and_durations(self):
        results = parse_junit_xml(
            _run(
                _case("a"),
                _case("b", "fail", "1.5"),
                _case("c", "error"),
                _case("d", "skip"),
                '<testcase name="e"/>',
            )
        )
        self.assertEqual(
            results,
            (
                TestResult("pkg.a", PASSED, 0.1),
                TestResult("pkg.b", FAILED, 1.5),
                TestResult("pkg.c", FAILED, 0.1),
                TestResult("pkg.d", SKIPPED, 0.1),
                TestResult("e", PASSED, None),
            ),
        )

    def test_single_testsuite_root_and_namespaces(self):
        xml = (
            '<testsuite xmlns="urn:x"><testcase classname="k" name="t">'
            "<failure/></testcase></testsuite>"
        )
        self.assertEqual(parse_junit_xml(xml), (TestResult("k.t", FAILED, None),))

    def test_empty_suites(self):
        self.assertEqual(parse_junit_xml("<testsuites/>"), ())
        self.assertEqual(parse_junit_xml('<testsuite tests="0"></testsuite>'), ())

    def test_rejects_entity_payloads(self):
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE t [<!ENTITY x "y">]>'
            "<testsuites>&x;</testsuites>",
            '<!DOCTYPE testsuites SYSTEM "file:///etc/passwd"><testsuites/>',
            '<!-- c --><!doctype testsuites><testsuites/>',
            '<testsuites><!ENTITY x "y"></testsuites>',
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaisesRegex(ValueError, "DOCTYPE or ENTITY"):
                    parse_junit_xml(payload)

    def test_rejects_malformed_and_unexpected_documents(self):
        for bad in ["", "<testsuites>", "<report/>"]:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    parse_junit_xml(bad)
        with self.assertRaisesRegex(ValueError, "time"):
            parse_junit_xml(_run(_case("a", time="-1")))
        with self.assertRaises(TypeError):
            parse_junit_xml(b"<testsuites/>")

    def test_error_messages_do_not_leak_content(self):
        with self.assertRaises(ValueError) as ctx:
            parse_junit_xml("<testsuites><testcase name='hunter2'></testsuites>")
        self.assertNotIn("hunter2", str(ctx.exception))


class ClassifyRunsTest(unittest.TestCase):
    def test_multi_run_transitions(self):
        report = analyze_junit_runs(
            [
                _run(_case("ok"), _case("broken", "fail"), _case("flip"), _case("reg")),
                _run(_case("ok"), _case("broken", "error"), _case("flip", "fail"),
                     _case("reg")),
                _run(_case("ok"), _case("broken", "fail"), _case("flip"),
                     _case("reg", "fail")),
                _run(_case("ok"), _case("broken", "fail"), _case("flip", "fail"),
                     _case("reg", "fail")),
            ]
        )
        tests = _by_id(report)
        self.assertEqual(tests["pkg.ok"].classification, STABLE_PASS)
        self.assertEqual(tests["pkg.broken"].classification, STABLE_FAIL)
        self.assertEqual(tests["pkg.flip"].classification, FLAKY)
        self.assertEqual(tests["pkg.reg"].classification, NEWLY_REGRESSED)
        self.assertEqual(tests["pkg.flip"].transitions, 3)
        self.assertEqual(tests["pkg.reg"].transitions, 1)
        self.assertEqual(tests["pkg.reg"].pass_rate, Fraction(1, 2))
        self.assertEqual(tests["pkg.broken"].pass_rate, Fraction(0))
        self.assertEqual(
            [test.identifier for test in report.tests],
            ["pkg.flip", "pkg.reg", "pkg.broken", "pkg.ok"],
        )

    def test_recovery_and_intermittent_failures_are_flaky(self):
        report = analyze_junit_runs(
            [
                _run(_case("fixed", "fail"), _case("blip")),
                _run(_case("fixed"), _case("blip", "fail")),
                _run(_case("fixed"), _case("blip")),
            ]
        )
        tests = _by_id(report)
        self.assertEqual(tests["pkg.fixed"].classification, FLAKY)
        self.assertEqual(tests["pkg.blip"].classification, FLAKY)
        self.assertEqual(tests["pkg.blip"].pass_rate, Fraction(2, 3))

    def test_skipped_runs_are_ignored_for_classification(self):
        report = analyze_junit_runs(
            [
                _run(_case("a"), _case("never", "skip")),
                _run(_case("a", "skip"), _case("never", "skip")),
                _run(_case("a"), _case("never", "skip")),
            ]
        )
        (test,) = report.tests
        self.assertEqual(test.classification, STABLE_PASS)
        self.assertEqual((test.passed, test.failed, test.skipped), (2, 0, 1))
        self.assertEqual(test.pass_rate, Fraction(1))
        self.assertEqual(test.outcomes, (PASSED, SKIPPED, PASSED))
        self.assertEqual(report.skipped_only, ("pkg.never",))

    def test_regression_after_skip_and_absence(self):
        report = analyze_junit_runs(
            [_run(_case("t")), _run(), _run(_case("t", "skip")), _run(_case("t", "fail"))]
        )
        (test,) = report.tests
        self.assertEqual(test.classification, NEWLY_REGRESSED)
        self.assertEqual(test.outcomes, (PASSED, SKIPPED, FAILED))

    def test_duplicate_cases_within_a_run_collapse_to_failure(self):
        report = analyze_junit_runs([_run(_case("t"), _case("t", "fail"))])
        (test,) = report.tests
        self.assertEqual(test.outcomes, (FAILED,))
        self.assertEqual(test.classification, STABLE_FAIL)

    def test_duration_p95_nearest_rank(self):
        runs = [
            [TestResult("t", PASSED, float(seconds))] for seconds in range(20, 0, -1)
        ]
        runs.append([TestResult("t", SKIPPED, 999.0)])
        runs.append([TestResult("t", PASSED, None)])
        (test,) = classify_runs(runs).tests
        self.assertEqual(test.duration_p95, 19.0)
        (untimed,) = classify_runs([[TestResult("u", PASSED, None)]]).tests
        self.assertIsNone(untimed.duration_p95)

    def test_empty_inputs(self):
        for report in (classify_runs([]), analyze_junit_runs(["<testsuites/>"])):
            with self.subTest(report=report):
                self.assertEqual(report.tests, ())
                self.assertEqual(report.skipped_only, ())


class RenderTest(unittest.TestCase):
    def setUp(self):
        self.runs = [
            _run(_case("b|pipe", "fail"), _case("a"), _case("s", "skip")),
            _run(_case("b|pipe"), _case("a", "fail", "2.5")),
        ]

    def test_json_is_deterministic_and_ranked(self):
        rendered = render_json(analyze_junit_runs(self.runs))
        self.assertEqual(rendered, render_json(analyze_junit_runs(self.runs)))
        payload = json.loads(rendered)
        self.assertEqual(list(payload), sorted(payload))
        self.assertEqual(payload["run_count"], 2)
        self.assertEqual(
            payload["summary"],
            {FLAKY: 1, NEWLY_REGRESSED: 1, STABLE_FAIL: 0, STABLE_PASS: 0},
        )
        self.assertEqual(payload["skipped_only"], ["pkg.s"])
        first, second = payload["tests"]
        self.assertEqual(
            first,
            {
                "rank": 1,
                "identifier": "pkg.a",
                "classification": NEWLY_REGRESSED,
                "passed": 1,
                "failed": 1,
                "skipped": 0,
                "transitions": 1,
                "pass_rate": "1/2",
                "duration_p95": 2.5,
                "outcomes": [PASSED, FAILED],
            },
        )
        self.assertEqual(second["identifier"], "pkg.b|pipe")
        self.assertNotIn("hunter2", rendered)

    def test_markdown_table(self):
        rendered = render_markdown(analyze_junit_runs(self.runs))
        lines = rendered.splitlines()
        self.assertIn("Runs analysed: 2", lines)
        self.assertIn(
            "| 1 | pkg.a | newly_regressed | 1/2 | 1 | 1 | 0 | 1 | 2.500 |", lines
        )
        self.assertIn("| 2 | pkg.b\\|pipe | flaky | 1/2 | 1 | 1 | 0 | 1 | 0.100 |", lines)
        self.assertIn("- pkg.s", lines)
        self.assertEqual(rendered, render_markdown(analyze_junit_runs(self.runs)))

    def test_markdown_empty_report(self):
        rendered = render_markdown(classify_runs([]))
        self.assertIn("_no executed tests_", rendered)
        self.assertNotIn("Skipped in every run", rendered)


if __name__ == "__main__":
    unittest.main()
