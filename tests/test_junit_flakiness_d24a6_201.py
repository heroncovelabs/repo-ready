import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d24a6_201 import (
    FLAKY,
    NEWLY_REGRESSED,
    STABLE_FAIL,
    STABLE_PASS,
    JUnitParseError,
    TestCaseResult,
    analyze_junit_runs,
    classify_runs,
    parse_junit_xml,
    percentile_95,
    render_json,
    render_markdown,
)


def case(name: str, outcome: str = "pass", time: str = "0.1") -> str:
    body = {
        "pass": "",
        "fail": "<failure message='boom'/>",
        "error": "<error message='crash'/>",
        "skip": "<skipped/>",
    }[outcome]
    return f'<testcase classname="pkg.T" name="{name}" time="{time}">{body}</testcase>'


def suite(*cases: str) -> str:
    body = "".join(cases)
    return f'<?xml version="1.0"?><testsuites><testsuite name="s">{body}</testsuite></testsuites>'


class TestParse(unittest.TestCase):
    def test_outcomes_and_durations(self) -> None:
        results = parse_junit_xml(
            suite(case("a"), case("b", "fail", "1.5"), case("c", "error"), case("d", "skip"))
        )
        self.assertEqual(
            results,
            [
                TestCaseResult("pkg.T::a", "passed", 0.1),
                TestCaseResult("pkg.T::b", "failed", 1.5),
                TestCaseResult("pkg.T::c", "failed", 0.1),
                TestCaseResult("pkg.T::d", "skipped", 0.1),
            ],
        )

    def test_single_testsuite_root_and_bytes(self) -> None:
        xml = b'<testsuite name="s"><testcase name="solo"/></testsuite>'
        self.assertEqual(parse_junit_xml(xml), [TestCaseResult("solo", "passed", 0.0)])

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), [])
        self.assertEqual(parse_junit_xml('<testsuites><testsuite name="e" tests="0"/></testsuites>'), [])

    def test_rejects_entity_payloads(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE t [<!ENTITY x "boom">]><testsuites>&x;</testsuites>',
            '<!doctype testsuites SYSTEM "file:///etc/passwd"><testsuites/>',
            b'<!DOCTYPE t [<!ENTITY a "aaaa"><!ENTITY b "&a;&a;&a;">]><testsuites>&b;</testsuites>',
        ]
        for payload in payloads:
            with self.subTest(payload=payload), self.assertRaises(JUnitParseError):
                parse_junit_xml(payload)

    def test_rejects_malformed_input(self) -> None:
        for payload in ["<testsuites>", "<html/>", b"\xff\xfe<", suite(case("a", time="slow"))]:
            with self.subTest(payload=payload), self.assertRaises(JUnitParseError):
                parse_junit_xml(payload)


class TestClassify(unittest.TestCase):
    def run_history(self, *outcomes: str) -> list[str]:
        return [suite(case("t", outcome)) for outcome in outcomes]

    def classify_one(self, *outcomes: str):
        report = analyze_junit_runs(self.run_history(*outcomes))
        self.assertEqual(len(report.tests), 1)
        return report.tests[0]

    def test_multi_run_transitions(self) -> None:
        expectations = {
            ("pass", "pass", "pass"): STABLE_PASS,
            ("fail", "error", "fail"): STABLE_FAIL,
            ("pass", "pass", "fail", "fail"): NEWLY_REGRESSED,
            ("pass", "fail", "pass"): FLAKY,
            ("fail", "pass"): FLAKY,
            ("pass", "fail", "fail", "pass", "fail"): FLAKY,
        }
        for outcomes, expected in expectations.items():
            with self.subTest(outcomes=outcomes):
                self.assertEqual(self.classify_one(*outcomes).classification, expected)

    def test_exact_rates(self) -> None:
        test = self.classify_one("pass", "fail", "pass")
        self.assertEqual(test.pass_rate, Fraction(2, 3))
        self.assertEqual(test.flip_rate, Fraction(1))
        self.assertEqual(test.to_dict()["pass_rate"], 0.6667)
        self.assertEqual((test.passed, test.failed, test.transitions), (2, 1, 2))

    def test_skipped_runs_are_excluded_from_evidence(self) -> None:
        test = self.classify_one("pass", "skip", "fail", "skip")
        self.assertEqual(test.classification, NEWLY_REGRESSED)
        self.assertEqual(test.pass_rate, Fraction(1, 2))
        self.assertEqual(test.skipped, 2)
        self.assertEqual(test.to_dict()["history"], "PSFS")

    def test_skipped_only_and_absent_tests(self) -> None:
        report = analyze_junit_runs(
            [suite(case("s", "skip"), case("a")), suite(case("s", "skip"))]
        )
        self.assertEqual(report.skipped_only, ("pkg.T::s",))
        self.assertEqual([t.test_id for t in report.tests], ["pkg.T::a"])
        self.assertEqual(report.tests[0].to_dict()["history"], "P-")
        self.assertIn("Skipped in every run: `pkg.T::s`", render_markdown(report))

    def test_empty_runs(self) -> None:
        report = analyze_junit_runs(["<testsuites/>", "<testsuites/>"])
        self.assertEqual(report.tests, ())
        self.assertEqual(json.loads(render_json(report))["run_count"], 2)
        self.assertIn("_no executed tests_", render_markdown(report))
        self.assertEqual(classify_runs([]).run_count, 0)

    def test_duplicate_testcase_keeps_worst_outcome(self) -> None:
        report = analyze_junit_runs([suite(case("t"), case("t", "fail"))])
        self.assertEqual(report.tests[0].classification, STABLE_FAIL)

    def test_duration_p95_nearest_rank(self) -> None:
        self.assertEqual(percentile_95([]), 0.0)
        self.assertEqual(percentile_95([3.0]), 3.0)
        self.assertEqual(percentile_95([float(i) for i in range(1, 21)]), 19.0)
        self.assertEqual(percentile_95([float(i) for i in range(1, 22)]), 20.0)
        runs = [suite(case("t", time=str(i))) for i in range(1, 21)]
        runs.append(suite(case("t", "skip", "99")))
        self.assertEqual(analyze_junit_runs(runs).tests[0].duration_p95, 19.0)


class TestRender(unittest.TestCase):
    def setUp(self) -> None:
        self.runs = [
            suite(case("stable"), case("broken", "fail"), case("flip"), case("regress"), case("x|y")),
            suite(case("x|y"), case("regress"), case("flip", "fail"), case("broken", "fail"), case("stable")),
            suite(case("stable"), case("broken", "fail"), case("flip"), case("regress", "fail"), case("x|y")),
        ]
        self.report = analyze_junit_runs(self.runs)

    def test_ranking_by_flakiness_then_failures(self) -> None:
        self.assertEqual(
            [t.test_id for t in self.report.tests],
            ["pkg.T::flip", "pkg.T::regress", "pkg.T::broken", "pkg.T::stable", "pkg.T::x|y"],
        )

    def test_json_is_deterministic_and_sorted(self) -> None:
        output = render_json(self.report)
        self.assertEqual(output, render_json(analyze_junit_runs(self.runs)))
        data = json.loads(output)
        self.assertEqual(output, json.dumps(data, indent=2, sort_keys=True) + "\n")
        self.assertEqual(
            data["summary"],
            {STABLE_PASS: 2, STABLE_FAIL: 1, FLAKY: 1, NEWLY_REGRESSED: 1},
        )
        self.assertEqual(data["tests"][0]["history"], "PFP")

    def test_markdown_table(self) -> None:
        lines = render_markdown(self.report).splitlines()
        self.assertTrue(lines[0].startswith("| Rank | Test | Classification |"))
        self.assertEqual(
            lines[2], "| 1 | `pkg.T::flip` | flaky | 0.6667 | 1 | 1.0000 | 0.100 | `PFP` |"
        )
        self.assertIn("`pkg.T::x\\|y`", lines[6])


if __name__ == "__main__":
    unittest.main()
