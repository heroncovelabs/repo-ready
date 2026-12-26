import json
import unittest

from repo_ready.junit_flakiness_d25o6b_094 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    CaseResult,
    JunitParseError,
    analyze_reports,
    build_report,
    classify,
    duration_p95,
    parse_junit_xml,
    render_json,
    render_markdown,
)


def _case(name, outcome=PASSED, time="0.1"):
    body = {
        PASSED: "",
        FAILED: "<failure message='boom'/>",
        SKIPPED: "<skipped/>",
    }[outcome]
    return f'<testcase classname="pkg.T" name="{name}" time="{time}">{body}</testcase>'


def _report(*cases):
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        f'<testsuites><testsuite name="s">{"".join(cases)}</testsuite></testsuites>'
    )


class ParseTests(unittest.TestCase):
    def test_parses_outcomes_and_durations(self):
        xml = _report(
            _case("a", PASSED, "1.5"),
            _case("b", FAILED),
            _case("c", SKIPPED),
            '<testcase name="d"><error/></testcase>',
        )
        self.assertEqual(
            parse_junit_xml(xml),
            [
                CaseResult("pkg.T::a", PASSED, 1.5),
                CaseResult("pkg.T::b", FAILED, 0.1),
                CaseResult("pkg.T::c", SKIPPED, 0.1),
                CaseResult("d", FAILED, 0.0),
            ],
        )

    def test_accepts_single_testsuite_root_and_bytes(self):
        xml = b'<testsuite name="s"><testcase name="x" time="2"/></testsuite>'
        self.assertEqual(parse_junit_xml(xml), [CaseResult("x", PASSED, 2.0)])

    def test_empty_suites(self):
        self.assertEqual(parse_junit_xml("<testsuites/>"), [])
        self.assertEqual(parse_junit_xml('<testsuite tests="0"></testsuite>'), [])

    def test_rejects_entity_payloads(self):
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE r [<!ENTITY x "boom">]>'
            "<testsuites>&x;</testsuites>",
            '<!DOCTYPE testsuites SYSTEM "file:///etc/passwd"><testsuites/>',
            '<!doctype testsuites><testsuites/>',
            '<testsuites><!ENTITY x "y"></testsuites>',
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaises(JunitParseError):
                    parse_junit_xml(payload)

    def test_rejects_malformed_reports(self):
        bad = [
            "<testsuites>",
            "<html/>",
            '<testsuite><testcase time="1"/></testsuite>',
            '<testsuite><testcase name="a" time="-1"/></testsuite>',
            '<testsuite><testcase name="a" time="nan"/></testsuite>',
            '<testsuite><testcase name="a"/><testcase name="a"/></testsuite>',
            b"\xff\xfe<testsuite/>",
        ]
        for document in bad:
            with self.subTest(document=document):
                with self.assertRaises(JunitParseError):
                    parse_junit_xml(document)


class ClassifyTests(unittest.TestCase):
    def test_transitions(self):
        self.assertEqual(classify([PASSED, PASSED]), STABLE_PASS)
        self.assertEqual(classify([FAILED, FAILED]), STABLE_FAIL)
        self.assertEqual(classify([PASSED, PASSED, FAILED, FAILED]), NEWLY_REGRESSED)
        self.assertEqual(classify([PASSED, FAILED, PASSED]), FLAKY)
        self.assertEqual(classify([FAILED, PASSED]), FLAKY)

    def test_skipped_outcomes_are_ignored(self):
        self.assertEqual(classify([PASSED, SKIPPED, FAILED]), NEWLY_REGRESSED)
        self.assertEqual(classify([SKIPPED, PASSED]), STABLE_PASS)
        self.assertIsNone(classify([SKIPPED, SKIPPED]))
        self.assertIsNone(classify([]))

    def test_duration_p95_nearest_rank(self):
        self.assertEqual(duration_p95([]), 0.0)
        self.assertEqual(duration_p95([3.0]), 3.0)
        self.assertEqual(duration_p95([float(n) for n in range(20, 0, -1)]), 19.0)
        self.assertEqual(duration_p95([float(n) for n in range(1, 22)]), 20.0)


class ReportTests(unittest.TestCase):
    def setUp(self):
        self.runs = [
            _report(
                _case("flaky", PASSED, "1"),
                _case("regress", PASSED),
                _case("broken", FAILED),
                _case("ok", PASSED),
                _case("ignored", SKIPPED),
            ),
            _report(
                _case("flaky", FAILED, "3"),
                _case("regress", PASSED),
                _case("broken", FAILED),
                _case("ok", SKIPPED),
                _case("ignored", SKIPPED),
            ),
            _report(
                _case("flaky", PASSED, "2"),
                _case("regress", FAILED),
                _case("broken", FAILED),
                _case("ok", PASSED),
            ),
        ]

    def test_multi_run_aggregation_and_ranking(self):
        report = analyze_reports(self.runs)
        self.assertEqual(report.run_count, 3)
        self.assertEqual(report.skipped_only, ("pkg.T::ignored",))
        self.assertEqual(
            [(s.test_id, s.classification) for s in report.tests],
            [
                ("pkg.T::flaky", FLAKY),
                ("pkg.T::regress", NEWLY_REGRESSED),
                ("pkg.T::broken", STABLE_FAIL),
                ("pkg.T::ok", STABLE_PASS),
            ],
        )
        flaky, regress, broken, ok = report.tests
        self.assertEqual((flaky.passed, flaky.failed, flaky.skipped), (2, 1, 0))
        self.assertEqual(flaky.pass_rate, 0.6667)
        self.assertEqual(flaky.flip_rate, 1.0)
        self.assertEqual(flaky.duration_p95, 3.0)
        self.assertEqual(regress.pass_rate, 0.6667)
        self.assertEqual(regress.flip_rate, 0.5)
        self.assertEqual(broken.pass_rate, 0.0)
        self.assertEqual(ok.history, (PASSED, SKIPPED, PASSED))
        self.assertEqual(ok.pass_rate, 1.0)
        self.assertEqual(ok.skipped, 1)

    def test_failure_count_breaks_flip_rate_ties(self):
        runs = [
            [CaseResult("a", FAILED, 0.0), CaseResult("z", FAILED, 0.0)],
            [CaseResult("a", FAILED, 0.0), CaseResult("z", FAILED, 0.0)],
            [CaseResult("z", FAILED, 0.0)],
        ]
        report = build_report(runs)
        self.assertEqual([s.test_id for s in report.tests], ["z", "a"])

    def test_json_is_deterministic_and_sorted(self):
        first = render_json(analyze_reports(self.runs))
        self.assertEqual(first, render_json(analyze_reports(self.runs)))
        data = json.loads(first)
        self.assertEqual(
            data["classification_counts"],
            {FLAKY: 1, NEWLY_REGRESSED: 1, STABLE_FAIL: 1, STABLE_PASS: 1},
        )
        self.assertEqual(data["tests"][0]["test_id"], "pkg.T::flaky")
        self.assertEqual(list(data), sorted(data))
        self.assertEqual(list(data["tests"][0]), sorted(data["tests"][0]))

    def test_markdown_table(self):
        markdown = render_markdown(analyze_reports(self.runs))
        lines = markdown.splitlines()
        self.assertEqual(lines[0], "# Flaky test triage (3 runs)")
        self.assertEqual(
            lines[4],
            "| 1 | pkg.T::flaky | flaky | 1.0000 | 1 | 2 | 0 | 0.6667 | 3.000 |",
        )
        self.assertIn("- pkg.T::ignored", lines)

    def test_markdown_escapes_pipes(self):
        report = build_report([[CaseResult("a|b", PASSED, 0.0)]])
        self.assertIn("| a\\|b |", render_markdown(report))

    def test_empty_runs(self):
        report = analyze_reports(["<testsuites/>", "<testsuite/>"])
        self.assertEqual(report.tests, ())
        self.assertIn("_No executed tests._", render_markdown(report))
        self.assertEqual(json.loads(render_json(report))["tests"], [])
        self.assertEqual(build_report([]).run_count, 0)


if __name__ == "__main__":
    unittest.main()
