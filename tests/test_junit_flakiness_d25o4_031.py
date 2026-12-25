import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d25o4_031 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    CaseResult,
    UnsafeXMLError,
    analyze_junit_runs,
    classify_runs,
    parse_junit_xml,
    render_json,
    render_markdown,
)


def _case(name, outcome="pass", time="0.1"):
    body = {
        "pass": "",
        "fail": "<failure message='boom'/>",
        "error": "<error type='RuntimeError'/>",
        "skip": "<skipped/>",
    }[outcome]
    return f'<testcase classname="pkg" name="{name}" time="{time}">{body}</testcase>'


def _report(*cases):
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n<testsuites>'
        f'<testsuite name="unit">{"".join(cases)}</testsuite></testsuites>'
    )


def _by_id(report):
    return {test.identifier: test for test in report.tests}


class ParseJunitXmlTests(unittest.TestCase):
    def test_parses_statuses_and_durations(self):
        cases = parse_junit_xml(
            _report(
                _case("a"),
                _case("b", "fail", "1.5"),
                _case("c", "error"),
                _case("d", "skip", ""),
            )
        )
        self.assertEqual(
            cases,
            (
                CaseResult("pkg.a", PASSED, 0.1),
                CaseResult("pkg.b", FAILED, 1.5),
                CaseResult("pkg.c", FAILED, 0.1),
                CaseResult("pkg.d", SKIPPED, None),
            ),
        )

    def test_single_testsuite_root_and_namespaces(self):
        xml = '<testsuite xmlns="urn:x"><testcase name="t"/></testsuite>'
        self.assertEqual(parse_junit_xml(xml), (CaseResult("t", PASSED, None),))

    def test_empty_suites_yield_no_cases(self):
        self.assertEqual(parse_junit_xml("<testsuites/>"), ())
        self.assertEqual(parse_junit_xml(_report()), ())
        self.assertEqual(parse_junit_xml('<testsuite tests="0"></testsuite>'), ())

    def test_rejects_doctype_and_entities(self):
        payloads = [
            '<!DOCTYPE testsuites [<!ENTITY x "boom">]><testsuites>&x;</testsuites>',
            '<?xml version="1.0"?>\n<!doctype testsuites SYSTEM "file:///etc/passwd">'
            "<testsuites/>",
            '<testsuites><!ENTITY lol "lol"></testsuites>',
            '<testsuites><testcase name="t"><system-out><![CDATA[<!ENTITY x>]]>'
            "</system-out></testcase></testsuites>",
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaises(UnsafeXMLError):
                    parse_junit_xml(payload)

    def test_rejects_malformed_and_unexpected_input(self):
        for payload in ["", "   ", "<testsuites>", "<html/>"]:
            with self.subTest(payload=payload):
                with self.assertRaises(ValueError):
                    parse_junit_xml(payload)
        with self.assertRaises(ValueError):
            parse_junit_xml(_report(_case("a", time="soon")))
        with self.assertRaises(ValueError):
            parse_junit_xml(_report(_case("a", time="-1")))
        with self.assertRaises(TypeError):
            parse_junit_xml(b"<testsuites/>")


class ClassifyRunsTests(unittest.TestCase):
    def test_multi_run_transitions(self):
        runs = [
            _report(_case("ok"), _case("broken", "fail"), _case("flip"), _case("reg"),
                    _case("fixed", "fail")),
            _report(_case("ok"), _case("broken", "fail"), _case("flip", "fail"),
                    _case("reg"), _case("fixed")),
            _report(_case("ok"), _case("broken", "error"), _case("flip"),
                    _case("reg", "fail"), _case("fixed")),
            _report(_case("ok"), _case("broken", "fail"), _case("flip", "fail"),
                    _case("reg", "fail"), _case("fixed")),
        ]
        tests = _by_id(analyze_junit_runs(runs))
        self.assertEqual(tests["pkg.ok"].classification, STABLE_PASS)
        self.assertEqual(tests["pkg.broken"].classification, STABLE_FAIL)
        self.assertEqual(tests["pkg.flip"].classification, FLAKY)
        self.assertEqual(tests["pkg.flip"].transitions, 3)
        self.assertEqual(tests["pkg.flip"].flip_rate, Fraction(1))
        self.assertEqual(tests["pkg.reg"].classification, NEWLY_REGRESSED)
        self.assertEqual(tests["pkg.reg"].pass_rate, Fraction(1, 2))
        self.assertEqual(tests["pkg.fixed"].classification, FLAKY)
        self.assertEqual(tests["pkg.ok"].pass_rate, Fraction(1))
        self.assertEqual(tests["pkg.broken"].pass_rate, Fraction(0))

    def test_regression_must_end_in_failure_after_passes_only(self):
        runs = [
            _report(_case("t")),
            _report(_case("t", "fail")),
            _report(_case("t")),
        ]
        self.assertEqual(analyze_junit_runs(runs).tests[0].classification, FLAKY)

    def test_skipped_runs_are_excluded_from_rates(self):
        runs = [
            _report(_case("t"), _case("s", "skip")),
            _report(_case("t", "skip"), _case("s", "skip")),
            _report(_case("t", "fail")),
        ]
        report = analyze_junit_runs(runs)
        (test,) = report.tests
        self.assertEqual(test.classification, NEWLY_REGRESSED)
        self.assertEqual((test.passes, test.failures, test.skips), (1, 1, 1))
        self.assertEqual(test.pass_rate, Fraction(1, 2))
        self.assertEqual(test.transitions, 1)
        self.assertEqual(report.skipped_only, ("pkg.s",))

    def test_exact_pass_rate_and_duration_p95(self):
        durations = [str(n) for n in range(1, 21)]
        outcomes = ["pass", "pass", "fail"] * 6 + ["pass", "pass"]
        runs = [
            _report(_case("t", outcome, time))
            for outcome, time in zip(outcomes, durations)
        ]
        (test,) = analyze_junit_runs(runs).tests
        self.assertEqual(test.pass_rate, Fraction(14, 20))
        self.assertEqual(test.duration_p95, 19.0)

    def test_retries_within_run_count_as_failed_run(self):
        run = [CaseResult("t", FAILED, 1.0), CaseResult("t", PASSED, 2.0)]
        (test,) = classify_runs([run]).tests
        self.assertEqual(test.classification, STABLE_FAIL)
        self.assertEqual(test.duration_p95, 2.0)

    def test_empty_runs(self):
        report = analyze_junit_runs([_report(), "<testsuites/>"])
        self.assertEqual(report.run_count, 2)
        self.assertEqual(report.tests, ())
        self.assertEqual(report.skipped_only, ())
        self.assertEqual(classify_runs([]).tests, ())

    def test_ranked_by_flakiness_then_failures_then_name(self):
        runs = [
            _report(_case("b", "fail"), _case("a", "fail"), _case("z"), _case("f")),
            _report(_case("b", "fail"), _case("a", "fail"), _case("z"), _case("f", "fail")),
            _report(_case("b", "fail"), _case("a"), _case("z"), _case("f")),
        ]
        order = [test.identifier for test in analyze_junit_runs(runs).tests]
        self.assertEqual(order, ["pkg.f", "pkg.a", "pkg.b", "pkg.z"])


class RenderTests(unittest.TestCase):
    RUNS = [
        _report(_case("flip"), _case("ok"), _case("s", "skip")),
        _report(_case("flip", "fail"), _case("ok")),
        _report(_case("flip"), _case("ok")),
    ]

    def test_json_is_sorted_and_deterministic(self):
        first = render_json(analyze_junit_runs(self.RUNS))
        second = render_json(analyze_junit_runs(list(self.RUNS)))
        self.assertEqual(first, second)
        payload = json.loads(first)
        self.assertEqual(first, json.dumps(payload, indent=2, sort_keys=True) + "\n")
        self.assertEqual([t["identifier"] for t in payload["tests"]], ["pkg.flip", "pkg.ok"])
        flip = payload["tests"][0]
        self.assertEqual(flip["classification"], FLAKY)
        self.assertEqual(flip["pass_rate"], 0.6667)
        self.assertEqual(flip["pass_rate_exact"], "2/3")
        self.assertEqual(flip["duration_p95"], 0.1)
        self.assertEqual(payload["skipped_only"], ["pkg.s"])

    def test_markdown_table(self):
        markdown = render_markdown(analyze_junit_runs(self.RUNS))
        lines = markdown.splitlines()
        self.assertEqual(lines[0], "# Flaky test triage (3 runs)")
        self.assertTrue(lines[4].startswith("| 1 | pkg.flip | flaky | 2/3 (66.7%) | 1.00 | 1 |"))
        self.assertTrue(lines[5].startswith("| 2 | pkg.ok | stable_pass | 3/3 (100.0%)"))
        self.assertIn("- pkg.s", lines)

    def test_markdown_escapes_pipes_and_handles_empty(self):
        run = [CaseResult("a|b", PASSED, None)]
        self.assertIn("| a\\|b |", render_markdown(classify_runs([run])))
        self.assertIn("_no executed tests_", render_markdown(classify_runs([])))


if __name__ == "__main__":
    unittest.main()
