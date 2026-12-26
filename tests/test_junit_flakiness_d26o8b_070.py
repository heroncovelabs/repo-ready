import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d26o8b_070 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    JUnitXMLError,
    TestResult,
    aggregate_runs,
    analyze_reports,
    parse_junit_xml,
    render_json,
    render_markdown,
)


def _case(name, outcome="pass", time="0.1"):
    body = {
        "pass": "",
        "fail": "<failure message='boom'/>",
        "error": "<error/>",
        "skip": "<skipped/>",
    }[outcome]
    return f'<testcase classname="pkg.T" name="{name}" time="{time}">{body}</testcase>'


def _report(*cases):
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        f'<testsuites><testsuite name="s">{"".join(cases)}</testsuite></testsuites>'
    )


class ParseTests(unittest.TestCase):
    def test_parses_outcomes_and_durations(self):
        results = parse_junit_xml(
            _report(
                _case("a"), _case("b", "fail"), _case("c", "error"), _case("d", "skip")
            )
        )
        self.assertEqual(
            results,
            [
                TestResult("pkg.T.a", PASSED, 0.1),
                TestResult("pkg.T.b", FAILED, 0.1),
                TestResult("pkg.T.c", FAILED, 0.1),
                TestResult("pkg.T.d", SKIPPED, 0.1),
            ],
        )

    def test_single_testsuite_root_and_bytes(self):
        doc = b'<testsuite name="s"><testcase name="x"/></testsuite>'
        self.assertEqual(parse_junit_xml(doc), [TestResult("x", PASSED, 0.0)])

    def test_empty_suites(self):
        self.assertEqual(parse_junit_xml("<testsuites/>"), [])
        self.assertEqual(parse_junit_xml('<testsuite name="empty"></testsuite>'), [])
        report = analyze_reports(["<testsuites/>", "<testsuites/>"])
        self.assertEqual(report.tests, ())
        self.assertEqual(report.skipped_only, ())
        self.assertEqual(json.loads(render_json(report))["tests"], [])

    def test_rejects_entity_payloads(self):
        billion_laughs = (
            '<?xml version="1.0"?><!DOCTYPE lolz [<!ENTITY lol "lol">'
            '<!ENTITY lol2 "&lol;&lol;">]><testsuites>&lol2;</testsuites>'
        )
        external = (
            '<!DOCTYPE t [<!ENTITY xxe SYSTEM "file:///etc/passwd">]>'
            "<testsuite>&xxe;</testsuite>"
        )
        for doc in (billion_laughs, external, "<!doctype t><testsuites/>"):
            with self.subTest(doc=doc):
                with self.assertRaises(JUnitXMLError):
                    parse_junit_xml(doc)
        with self.assertRaises(JUnitXMLError):
            parse_junit_xml(billion_laughs.encode())

    def test_rejects_malformed_documents(self):
        malformed = (
            "<testsuites>",
            "<html/>",
            '<testsuite><testcase time="x" name="a"/></testsuite>',
            "<testsuite><testcase/></testsuite>",
        )
        for doc in malformed:
            with self.subTest(doc=doc):
                with self.assertRaises(JUnitXMLError):
                    parse_junit_xml(doc)


class AggregateTests(unittest.TestCase):
    def _stats(self, report):
        return {stats.test_id: stats for stats in report.tests}

    def test_multi_run_transitions(self):
        runs = [
            _report(_case("ok"), _case("broken", "fail"), _case("flip"), _case("reg"),
                    _case("fixed", "fail")),
            _report(_case("ok"), _case("broken", "fail"), _case("flip", "fail"),
                    _case("reg"), _case("fixed")),
            _report(_case("ok"), _case("broken", "fail"), _case("flip"),
                    _case("reg", "fail"), _case("fixed")),
            _report(_case("ok"), _case("broken", "fail"), _case("flip", "fail"),
                    _case("reg", "fail"), _case("fixed")),
        ]
        stats = self._stats(analyze_reports(runs))
        self.assertEqual(stats["pkg.T.ok"].classification, STABLE_PASS)
        self.assertEqual(stats["pkg.T.broken"].classification, STABLE_FAIL)
        self.assertEqual(stats["pkg.T.flip"].classification, FLAKY)
        self.assertEqual(stats["pkg.T.flip"].flips, 3)
        self.assertEqual(stats["pkg.T.reg"].classification, NEWLY_REGRESSED)
        self.assertEqual(stats["pkg.T.reg"].pass_rate, Fraction(1, 2))
        self.assertEqual(stats["pkg.T.fixed"].classification, FLAKY)
        self.assertEqual(stats["pkg.T.fixed"].pass_rate, Fraction(3, 4))

    def test_skipped_and_absent_runs_are_not_executed(self):
        runs = [
            [TestResult("t", PASSED, 1.0), TestResult("s", SKIPPED, 0.0)],
            [TestResult("t", SKIPPED, 0.0), TestResult("s", SKIPPED, 0.0)],
            [],
            [TestResult("t", FAILED, 2.0)],
        ]
        report = aggregate_runs(runs)
        self.assertEqual(report.skipped_only, ("s",))
        (stats,) = report.tests
        self.assertEqual(stats.classification, NEWLY_REGRESSED)
        self.assertEqual(stats.history, (PASSED, SKIPPED, "absent", FAILED))
        self.assertEqual((stats.passed, stats.failed, stats.skipped), (1, 1, 1))
        self.assertEqual(stats.pass_rate, Fraction(1, 2))
        self.assertEqual(stats.duration_p95, 2.0)

    def test_duplicate_case_in_run_takes_failure(self):
        report = aggregate_runs(
            [[TestResult("t", FAILED, 1.0), TestResult("t", PASSED, 1.0)]]
        )
        self.assertEqual(report.tests[0].classification, STABLE_FAIL)

    def test_duration_p95_nearest_rank(self):
        runs = [[TestResult("t", PASSED, float(n))] for n in range(1, 21)]
        self.assertEqual(aggregate_runs(runs).tests[0].duration_p95, 19.0)
        runs = [[TestResult("t", PASSED, float(n))] for n in range(1, 11)]
        self.assertEqual(aggregate_runs(runs).tests[0].duration_p95, 10.0)

    def test_ranking_by_flips_then_failures_then_id(self):
        runs = [
            [TestResult("b", FAILED, 0), TestResult("a", FAILED, 0),
             TestResult("c", PASSED, 0), TestResult("d", PASSED, 0)],
            [TestResult("b", FAILED, 0), TestResult("a", FAILED, 0),
             TestResult("c", FAILED, 0), TestResult("d", PASSED, 0)],
            [TestResult("b", FAILED, 0), TestResult("a", FAILED, 0),
             TestResult("c", PASSED, 0), TestResult("d", PASSED, 0)],
        ]
        report = aggregate_runs(runs)
        self.assertEqual([s.test_id for s in report.tests], ["c", "a", "b", "d"])


class RenderTests(unittest.TestCase):
    def setUp(self):
        self.runs = [
            _report(_case("z"), _case("a", "fail", "1.5"), _case("q", "skip")),
            _report(_case("z"), _case("a", time="0.5"), _case("q", "skip")),
        ]

    def test_json_is_deterministic_and_sorted(self):
        report = analyze_reports(self.runs)
        first = render_json(report)
        self.assertEqual(first, render_json(analyze_reports(list(self.runs))))
        data = json.loads(first)
        self.assertEqual(list(data), sorted(data))
        self.assertEqual(data["run_count"], 2)
        self.assertEqual(data["skipped_only"], ["pkg.T.q"])
        self.assertEqual(data["classification_counts"][FLAKY], 1)
        top = data["tests"][0]
        self.assertEqual(top["test_id"], "pkg.T.a")
        self.assertEqual(top["pass_rate"], "1/2")
        self.assertEqual(top["history"], "FP")
        self.assertEqual(top["duration_p95"], 1.5)

    def test_markdown_table(self):
        markdown = render_markdown(analyze_reports(self.runs))
        lines = markdown.splitlines()
        self.assertEqual(lines[0], "# Flaky test triage (2 runs)")
        self.assertIn("| 1 | `pkg.T.a` | flaky | 1 | 1 | 1/2 (50.00%) | 1.500 | `FP` |", lines)
        self.assertIn("| 2 | `pkg.T.z` | stable_pass | 0 | 0 | 1/1 (100.00%) | 0.100 | `PP` |", lines)
        self.assertIn("- `pkg.T.q`", lines)


if __name__ == "__main__":
    unittest.main()
