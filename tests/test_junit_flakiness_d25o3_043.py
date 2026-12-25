import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d25o3_043 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    CaseResult,
    JUnitParseError,
    analyze_reports,
    classify_runs,
    parse_junit_xml,
    render_json,
    render_markdown,
)


def report(**cases: str) -> str:
    """Build a JUnit report; each value is 'pass', 'fail', 'error' or 'skip'."""
    bodies = {
        "pass": "",
        "fail": "<failure message='boom'/>",
        "error": "<error message='crash'/>",
        "skip": "<skipped/>",
    }
    rows = "".join(
        f'<testcase classname="pkg" name="{name}" time="0.5">{bodies[kind]}</testcase>'
        for name, kind in cases.items()
    )
    return f'<?xml version="1.0"?><testsuites><testsuite name="s">{rows}</testsuite></testsuites>'


def results(*pairs: tuple[str, float]) -> list[CaseResult]:
    return [CaseResult("t", outcome, duration) for outcome, duration in pairs]


class ParseTest(unittest.TestCase):
    def test_parses_outcomes_and_durations(self) -> None:
        cases = parse_junit_xml(report(b="fail", a="pass", c="skip", d="error"))
        self.assertEqual(
            [(c.test_id, c.outcome, c.duration) for c in cases],
            [
                ("pkg.a", PASSED, 0.5),
                ("pkg.b", FAILED, 0.5),
                ("pkg.c", SKIPPED, 0.5),
                ("pkg.d", FAILED, 0.5),
            ],
        )

    def test_single_testsuite_root_and_missing_classname(self) -> None:
        cases = parse_junit_xml('<testsuite><testcase name="x"/></testsuite>')
        self.assertEqual(cases, [CaseResult("x", PASSED, 0.0)])

    def test_duplicate_case_keeps_most_severe_outcome(self) -> None:
        xml = (
            "<testsuites><testsuite>"
            '<testcase name="x" time="1"/>'
            '<testcase name="x" time="2"><failure/></testcase>'
            '<testcase name="x" time="3"><skipped/></testcase>'
            "</testsuite></testsuites>"
        )
        self.assertEqual(parse_junit_xml(xml), [CaseResult("x", FAILED, 2.0)])

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), [])
        self.assertEqual(parse_junit_xml("<testsuites><testsuite/></testsuites>"), [])

    def test_rejects_entity_payloads(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE t [<!ENTITY x "boom">]>'
            "<testsuites><testsuite name='&x;'/></testsuites>",
            '<!DOCTYPE t SYSTEM "file:///etc/passwd"><testsuites/>',
            "<!doctype testsuites><testsuites/>",
            '<testsuites><!ENTITY x "y"></testsuites>',
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaisesRegex(JUnitParseError, "DOCTYPE/ENTITY"):
                    parse_junit_xml(payload)

    def test_rejects_malformed_reports(self) -> None:
        for payload in [
            "<testsuites>",
            "<html/>",
            "<testsuite><testcase/></testsuite>",
            '<testsuite><testcase name="x" time="abc"/></testsuite>',
            '<testsuite><testcase name="x" time="-1"/></testsuite>',
            '<testsuite><testcase name="x" time="nan"/></testsuite>',
        ]:
            with self.subTest(payload=payload):
                with self.assertRaises(JUnitParseError):
                    parse_junit_xml(payload)


class ClassifyTest(unittest.TestCase):
    def classify(self, *outcomes: str) -> str:
        runs = [results((outcome, 1.0)) for outcome in outcomes]
        return classify_runs(runs).tests[0].classification

    def test_multi_run_transitions(self) -> None:
        self.assertEqual(self.classify(PASSED, PASSED, PASSED), STABLE_PASS)
        self.assertEqual(self.classify(FAILED, FAILED), STABLE_FAIL)
        self.assertEqual(self.classify(PASSED, PASSED, FAILED), NEWLY_REGRESSED)
        self.assertEqual(self.classify(PASSED, FAILED, FAILED), NEWLY_REGRESSED)
        self.assertEqual(self.classify(PASSED, FAILED, PASSED), FLAKY)
        self.assertEqual(self.classify(FAILED, PASSED), FLAKY)
        self.assertEqual(self.classify(FAILED, PASSED, FAILED), FLAKY)

    def test_skipped_runs_do_not_count_as_executions(self) -> None:
        self.assertEqual(self.classify(PASSED, SKIPPED, FAILED), NEWLY_REGRESSED)
        stats = classify_runs(
            [results((PASSED, 1.0)), results((SKIPPED, 0.0)), results((PASSED, 3.0))]
        ).tests[0]
        self.assertEqual(stats.classification, STABLE_PASS)
        self.assertEqual(stats.outcomes, (PASSED, SKIPPED, PASSED))
        self.assertEqual((stats.passed, stats.failed, stats.skipped), (2, 0, 1))
        self.assertEqual(stats.pass_rate, Fraction(1))
        self.assertEqual(stats.duration_p95, 3.0)

    def test_always_skipped_tests_are_never_executed(self) -> None:
        report_ = analyze_reports([report(a="skip", b="pass"), report(a="skip")])
        self.assertEqual(report_.never_executed, ("pkg.a",))
        self.assertEqual([s.test_id for s in report_.tests], ["pkg.b"])

    def test_exact_pass_rate_and_p95(self) -> None:
        outcomes = [PASSED, FAILED, PASSED]
        runs = [results((o, float(i))) for i, o in enumerate(outcomes, start=1)]
        stats = classify_runs(runs).tests[0]
        self.assertEqual(stats.pass_rate, Fraction(2, 3))
        self.assertEqual(stats.flakiness, Fraction(1))
        self.assertEqual(stats.transitions, 2)
        self.assertEqual(stats.duration_p95, 3.0)

        twenty = [results((PASSED, float(i))) for i in range(1, 21)]
        self.assertEqual(classify_runs(twenty).tests[0].duration_p95, 19.0)
        twenty_one = [results((PASSED, float(i))) for i in range(1, 22)]
        self.assertEqual(classify_runs(twenty_one).tests[0].duration_p95, 20.0)

    def test_ranking_by_flakiness_then_failures_then_id(self) -> None:
        reports = [
            report(stable="pass", regress="pass", flip="pass", broken="fail", flop="fail"),
            report(stable="pass", regress="fail", flip="fail", broken="fail", flop="pass"),
            report(stable="pass", regress="fail", flip="pass", broken="fail", flop="fail"),
        ]
        ranked = analyze_reports(reports).tests
        self.assertEqual(
            [s.test_id for s in ranked],
            ["pkg.flop", "pkg.flip", "pkg.regress", "pkg.broken", "pkg.stable"],
        )

    def test_empty_runs(self) -> None:
        empty = analyze_reports(["<testsuites/>", "<testsuites/>"])
        self.assertEqual(empty.run_count, 2)
        self.assertEqual(empty.tests, ())
        self.assertEqual(empty.never_executed, ())
        self.assertIn("_no executed tests_", render_markdown(empty))
        self.assertEqual(classify_runs([]).run_count, 0)


class RenderTest(unittest.TestCase):
    def setUp(self) -> None:
        self.report = analyze_reports(
            [report(a="pass", b="pass", c="skip"), report(a="fail", b="pass", c="skip")]
        )

    def test_json_is_deterministic_and_sorted(self) -> None:
        text = render_json(self.report)
        self.assertEqual(text, render_json(self.report))
        data = json.loads(text)
        self.assertEqual(list(data), sorted(data))
        self.assertEqual(data["run_count"], 2)
        self.assertEqual(
            data["summary"],
            {FLAKY: 0, NEWLY_REGRESSED: 1, STABLE_FAIL: 0, STABLE_PASS: 1},
        )
        self.assertEqual(data["never_executed"], ["pkg.c"])
        first = data["tests"][0]
        self.assertEqual(first["test_id"], "pkg.a")
        self.assertEqual(first["pass_rate"], "1/2")
        self.assertEqual(first["outcomes"], [PASSED, FAILED])

    def test_markdown_table(self) -> None:
        lines = render_markdown(self.report).splitlines()
        self.assertEqual(lines[0], "# Flaky test triage (2 runs)")
        self.assertEqual(
            lines[4], "| 1 | `pkg.a` | newly_regressed | 1/2 (50.0%) | 1 | 1 | 0.500 |"
        )
        self.assertEqual(
            lines[5], "| 2 | `pkg.b` | stable_pass | 2/2 (100.0%) | 0 | 0 | 0.500 |"
        )
        self.assertIn("- `pkg.c`", lines)

    def test_markdown_escapes_pipes(self) -> None:
        stats = classify_runs([[CaseResult("a|b", PASSED, 0.0)]])
        self.assertIn("`a\\|b`", render_markdown(stats))


if __name__ == "__main__":
    unittest.main()
