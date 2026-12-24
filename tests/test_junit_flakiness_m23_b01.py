import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_m23_b01 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    JUnitXMLError,
    TestResult,
    analyze_junit_runs,
    analyze_runs,
    parse_junit_xml,
    report_to_json,
    report_to_markdown,
)


def junit(*cases: str) -> str:
    body = "".join(cases)
    return f'<?xml version="1.0"?><testsuites><testsuite name="s">{body}</testsuite></testsuites>'


def passed(name: str, time: str = "0.1") -> str:
    return f'<testcase classname="pkg.mod" name="{name}" time="{time}"/>'


def failed(name: str, time: str = "0.1") -> str:
    return f'<testcase classname="pkg.mod" name="{name}" time="{time}"><failure message="x"/></testcase>'


def skipped(name: str) -> str:
    return f'<testcase classname="pkg.mod" name="{name}" time="0"><skipped/></testcase>'


class TestParseJUnitXml(unittest.TestCase):
    def test_parses_outcomes_and_durations(self) -> None:
        xml = junit(
            passed("test_a", "1.5"),
            failed("test_b"),
            '<testcase classname="pkg.mod" name="test_c" time="0.2"><error/></testcase>',
            skipped("test_d"),
        )
        self.assertEqual(
            parse_junit_xml(xml),
            [
                TestResult("pkg.mod::test_a", PASSED, 1.5),
                TestResult("pkg.mod::test_b", FAILED, 0.1),
                TestResult("pkg.mod::test_c", FAILED, 0.2),
                TestResult("pkg.mod::test_d", SKIPPED, 0.0),
            ],
        )

    def test_bare_testsuite_root_and_duplicate_merge(self) -> None:
        xml = '<testsuite><testcase name="t" time="1"/><testcase name="t" time="2"><failure/></testcase></testsuite>'
        self.assertEqual(parse_junit_xml(xml), [TestResult("t", FAILED, 3.0)])

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), [])
        self.assertEqual(parse_junit_xml(junit()), [])

    def test_rejects_entity_payloads(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE lolz [<!ENTITY lol "lol">]>'
            "<testsuites><testsuite><testcase name=\"&lol;\"/></testsuite></testsuites>",
            '<!doctype testsuites SYSTEM "file:///etc/passwd"><testsuites/>',
            "<testsuites><!ENTITY x 'y'></testsuites>",
        ]
        for payload in payloads:
            with self.subTest(payload=payload), self.assertRaises(JUnitXMLError):
                parse_junit_xml(payload)

    def test_rejects_malformed_documents(self) -> None:
        for payload in ["<testsuites>", "<html/>", '<testsuite><testcase name="t" time="abc"/></testsuite>']:
            with self.subTest(payload=payload), self.assertRaises(JUnitXMLError):
                parse_junit_xml(payload)


class TestAnalyzeRuns(unittest.TestCase):
    def test_multi_run_transitions(self) -> None:
        runs = [
            junit(passed("ok"), failed("broken"), passed("regress"), passed("flip"), failed("fixed")),
            junit(passed("ok"), failed("broken"), passed("regress"), failed("flip"), passed("fixed")),
            junit(passed("ok"), failed("broken"), failed("regress"), passed("flip"), passed("fixed")),
        ]
        report = analyze_junit_runs(runs)
        by_id = {stats.test_id.split("::")[1]: stats for stats in report.tests}
        self.assertEqual(report.run_count, 3)
        self.assertEqual(by_id["ok"].classification, STABLE_PASS)
        self.assertEqual(by_id["broken"].classification, STABLE_FAIL)
        self.assertEqual(by_id["regress"].classification, NEWLY_REGRESSED)
        self.assertEqual(by_id["flip"].classification, FLAKY)
        self.assertEqual(by_id["fixed"].classification, FLAKY)
        self.assertEqual(by_id["regress"].pass_rate, Fraction(2, 3))
        self.assertEqual(by_id["flip"].flip_rate, Fraction(1))
        self.assertEqual(
            [stats.test_id.split("::")[1] for stats in report.tests],
            ["flip", "fixed", "regress", "broken", "ok"],
        )

    def test_skipped_runs_are_ignored_for_classification(self) -> None:
        runs = [
            [TestResult("t", PASSED, 1.0), TestResult("s", SKIPPED, 0.0)],
            [TestResult("t", SKIPPED, 0.0), TestResult("s", SKIPPED, 0.0)],
            [TestResult("t", PASSED, 3.0)],
        ]
        report = analyze_runs(runs)
        self.assertEqual(report.skipped_only, ("s",))
        (stats,) = report.tests
        self.assertEqual(stats.classification, STABLE_PASS)
        self.assertEqual((stats.passes, stats.failures, stats.skips), (2, 0, 1))
        self.assertEqual(stats.pass_rate, Fraction(1))
        self.assertEqual(stats.history, (PASSED, SKIPPED, PASSED))

    def test_duration_p95_nearest_rank(self) -> None:
        runs = [[TestResult("t", PASSED, float(seconds))] for seconds in range(20, 0, -1)]
        self.assertEqual(analyze_runs(runs).tests[0].duration_p95, 19.0)
        single = analyze_runs([[TestResult("t", FAILED, 2.5)]])
        self.assertEqual(single.tests[0].duration_p95, 2.5)

    def test_no_runs_or_empty_runs(self) -> None:
        for runs in ([], [[], []]):
            with self.subTest(runs=runs):
                report = analyze_runs(runs)
                self.assertEqual(report.tests, ())
                self.assertEqual(report.skipped_only, ())


class TestRendering(unittest.TestCase):
    def setUp(self) -> None:
        self.report = analyze_runs(
            [
                [TestResult("b", PASSED, 1.0), TestResult("a|x", FAILED, 2.0), TestResult("z", SKIPPED, 0.0)],
                [TestResult("b", FAILED, 1.0), TestResult("a|x", FAILED, 2.0)],
            ]
        )

    def test_json_is_deterministic_and_sorted(self) -> None:
        rendered = report_to_json(self.report)
        self.assertEqual(rendered, report_to_json(self.report))
        data = json.loads(rendered)
        self.assertEqual(rendered, json.dumps(data, indent=2, sort_keys=True) + "\n")
        self.assertEqual([test["test_id"] for test in data["tests"]], ["b", "a|x"])
        self.assertEqual(data["tests"][0]["pass_rate"], "1/2")
        self.assertEqual(data["tests"][0]["history"], "PF")
        self.assertEqual(data["skipped_only"], ["z"])

    def test_markdown_table(self) -> None:
        markdown = report_to_markdown(self.report)
        self.assertIn("| 1 | `b` | newly_regressed | 1/2 | 1 | 1 | 1.000 | PF |", markdown)
        self.assertIn("| 2 | `a\\|x` | stable_fail | 0/2 | 2 | 0 | 2.000 | FF |", markdown)
        self.assertIn("- `z`", markdown)

    def test_markdown_empty_report(self) -> None:
        self.assertIn("_no executed tests_", report_to_markdown(analyze_runs([])))


if __name__ == "__main__":
    unittest.main()
