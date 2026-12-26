import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d25o6a_170 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    JUnitParseError,
    TestResult,
    analyze_junit_runs,
    classify_runs,
    duration_p95,
    parse_junit_xml,
    render_json,
    render_markdown,
)


def report(*cases: str) -> str:
    body = "".join(cases)
    return f'<testsuites><testsuite name="suite">{body}</testsuite></testsuites>'


def passing(name: str, time: str = "0.1") -> str:
    return f'<testcase classname="pkg.T" name="{name}" time="{time}"/>'


def failing(name: str, time: str = "0.1") -> str:
    return f'<testcase classname="pkg.T" name="{name}" time="{time}"><failure message="x"/></testcase>'


def skipped(name: str) -> str:
    return f'<testcase classname="pkg.T" name="{name}" time="0"><skipped/></testcase>'


def by_id(reports):
    return {r.test_id: r for r in reports}


class TestParse(unittest.TestCase):
    def test_outcomes_and_ids(self) -> None:
        xml = report(
            passing("a", "1.5"),
            failing("b"),
            '<testcase classname="pkg.T" name="c"><error/></testcase>',
            skipped("d"),
            '<testcase name="bare"/>',
        )
        self.assertEqual(
            parse_junit_xml(xml),
            [
                TestResult("pkg.T::a", PASSED, 1.5),
                TestResult("pkg.T::b", FAILED, 0.1),
                TestResult("pkg.T::c", FAILED, 0.0),
                TestResult("pkg.T::d", SKIPPED, 0.0),
                TestResult("bare", PASSED, 0.0),
            ],
        )

    def test_single_testsuite_root_and_bytes(self) -> None:
        xml = b'<testsuite name="s"><testcase name="a" time="2"/></testsuite>'
        self.assertEqual(parse_junit_xml(xml), [TestResult("a", PASSED, 2.0)])

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), [])
        self.assertEqual(parse_junit_xml('<testsuite name="s" tests="0"></testsuite>'), [])
        self.assertEqual(classify_runs([[], []]), [])

    def test_rejects_entity_payloads(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE t [<!ENTITY a "aaaa">]><testsuites>&a;</testsuites>',
            '<!DOCTYPE testsuites SYSTEM "file:///etc/passwd"><testsuites/>',
            '<!entity x "y"><testsuites/>',
        ]
        for payload in payloads:
            with self.subTest(payload=payload), self.assertRaises(JUnitParseError):
                parse_junit_xml(payload)

    def test_rejects_malformed_input(self) -> None:
        for payload in ["<testsuites>", "<report/>", '<testsuite><testcase time="1"/></testsuite>',
                        '<testsuite><testcase name="a" time="soon"/></testsuite>']:
            with self.subTest(payload=payload), self.assertRaises(JUnitParseError):
                parse_junit_xml(payload)


class TestClassify(unittest.TestCase):
    def test_multi_run_transitions(self) -> None:
        runs = [
            report(passing("stable"), failing("broken"), passing("regressed"), passing("flaky")),
            report(passing("stable"), failing("broken"), passing("regressed"), failing("flaky")),
            report(passing("stable"), failing("broken"), failing("regressed"), passing("flaky")),
            report(passing("stable"), failing("broken"), failing("regressed"), failing("flaky")),
        ]
        reports = by_id(analyze_junit_runs(runs))
        self.assertEqual(reports["pkg.T::stable"].classification, STABLE_PASS)
        self.assertEqual(reports["pkg.T::broken"].classification, STABLE_FAIL)
        self.assertEqual(reports["pkg.T::regressed"].classification, NEWLY_REGRESSED)
        self.assertEqual(reports["pkg.T::flaky"].classification, FLAKY)
        self.assertEqual(reports["pkg.T::flaky"].flips, 3)
        self.assertEqual(reports["pkg.T::regressed"].history, "PPFF")
        self.assertEqual(reports["pkg.T::regressed"].pass_rate, Fraction(1, 2))

    def test_recovered_after_failure_is_flaky(self) -> None:
        runs = [report(failing("a")), report(passing("a"))]
        self.assertEqual(analyze_junit_runs(runs)[0].classification, FLAKY)

    def test_skipped_and_missing_runs_are_not_executions(self) -> None:
        runs = [
            report(passing("a"), skipped("only_skipped")),
            report(skipped("a"), skipped("only_skipped")),
            report(),
            report(failing("a")),
        ]
        reports = by_id(analyze_junit_runs(runs))
        self.assertNotIn("pkg.T::only_skipped", reports)
        a = reports["pkg.T::a"]
        self.assertEqual((a.passed, a.failed, a.skipped, a.flips), (1, 1, 1, 1))
        self.assertEqual(a.history, "PS-F")
        self.assertEqual(a.classification, NEWLY_REGRESSED)

    def test_exact_pass_rate_and_p95(self) -> None:
        runs = [report(passing("a", str(i))) for i in range(1, 21)]
        runs.append(report(failing("a", "100")))
        a = analyze_junit_runs(runs)[0]
        self.assertEqual(a.pass_rate, Fraction(20, 21))
        self.assertEqual(a.duration_p95, 20.0)
        self.assertEqual(duration_p95([]), 0.0)
        self.assertEqual(duration_p95([3.0]), 3.0)

    def test_duplicate_case_in_run_keeps_worst_outcome(self) -> None:
        reports = classify_runs([[TestResult("t", PASSED, 1.0), TestResult("t", FAILED, 2.0)]])
        self.assertEqual(reports[0].classification, STABLE_FAIL)


class TestRender(unittest.TestCase):
    def setUp(self) -> None:
        runs = [
            report(passing("z_pass"), failing("fail"), passing("flip"), passing("reg")),
            report(passing("z_pass"), failing("fail"), failing("flip"), failing("reg")),
            report(passing("z_pass"), failing("fail"), passing("flip"), failing("reg")),
        ]
        self.reports = analyze_junit_runs(runs)

    def test_ranking_by_flakiness_then_failures(self) -> None:
        self.assertEqual(
            [r.test_id for r in self.reports],
            ["pkg.T::flip", "pkg.T::reg", "pkg.T::fail", "pkg.T::z_pass"],
        )

    def test_json_is_deterministic_and_sorted(self) -> None:
        output = render_json(self.reports)
        self.assertEqual(output, render_json(self.reports))
        data = json.loads(output)
        self.assertEqual(output, json.dumps(data, indent=2, sort_keys=True) + "\n")
        self.assertEqual(
            data["summary"], {FLAKY: 1, NEWLY_REGRESSED: 1, STABLE_FAIL: 1, STABLE_PASS: 1}
        )
        first = data["tests"][0]
        self.assertEqual(first["rank"], 1)
        self.assertEqual(first["pass_rate"], 0.666667)
        self.assertEqual(first["flip_rate"], 1.0)

    def test_markdown_table(self) -> None:
        lines = render_markdown(self.reports).splitlines()
        self.assertTrue(lines[0].startswith("| Rank | Test | Classification |"))
        self.assertEqual(
            lines[2],
            "| 1 | `pkg.T::flip` | flaky | 2/3 (66.7%) | 1 | 0 | 2 | 0.100 | `PFP` |",
        )
        self.assertEqual(len(lines), 6)

    def test_empty_reports(self) -> None:
        self.assertIn("_no executed tests_", render_markdown([]))
        self.assertEqual(json.loads(render_json([]))["tests"], [])


if __name__ == "__main__":
    unittest.main()
