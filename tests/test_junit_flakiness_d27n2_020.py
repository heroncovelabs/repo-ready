import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d27n2_020 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    CaseResult,
    JunitReportError,
    classify_runs,
    parse_junit_report,
    render_json,
    render_markdown,
)


def report(*cases: str) -> str:
    body = "".join(cases)
    return f'<testsuites><testsuite name="s">{body}</testsuite></testsuites>'


def case(name: str, outcome: str = PASSED, time: str = "1.0") -> str:
    child = {PASSED: "", FAILED: "<failure message='x'/>", SKIPPED: "<skipped/>"}
    return f'<testcase classname="pkg" name="{name}" time="{time}">{child[outcome]}</testcase>'


def runs_for(*outcome_rows: dict[str, str]) -> list[list[CaseResult]]:
    return [
        parse_junit_report(report(*(case(name, outcome) for name, outcome in row.items())))
        for row in outcome_rows
    ]


def by_id(results):
    return {r.test_id: r for r in results}


class TestParse(unittest.TestCase):
    def test_outcomes_and_ids(self) -> None:
        results = parse_junit_report(
            report(
                case("ok"),
                case("bad", FAILED, "2.5"),
                case("skip", SKIPPED),
                '<testcase name="err"><error/></testcase>',
            )
        )
        self.assertEqual(
            [(r.test_id, r.outcome, r.duration_s) for r in results],
            [
                ("pkg::ok", PASSED, 1.0),
                ("pkg::bad", FAILED, 2.5),
                ("pkg::skip", SKIPPED, 1.0),
                ("err", FAILED, 0.0),
            ],
        )

    def test_single_testsuite_root(self) -> None:
        results = parse_junit_report(f"<testsuite>{case('a')}</testsuite>")
        self.assertEqual([r.test_id for r in results], ["pkg::a"])

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_report("<testsuites/>"), [])
        self.assertEqual(parse_junit_report(report()), [])
        self.assertEqual(classify_runs([[], []]), [])
        self.assertEqual(classify_runs([]), [])

    def test_rejects_entity_payloads(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE t [<!ENTITY x "boom">]>'
            "<testsuites><testsuite name='&x;'/></testsuites>",
            '<!DOCTYPE t SYSTEM "file:///etc/passwd"><testsuites/>',
            "<testsuites><!-- c --></testsuites><!ENTITY y 'z'>",
            "<!-- lead --><!doctype t><testsuites/>",
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaises(JunitReportError):
                    parse_junit_report(payload)

    def test_rejects_malformed(self) -> None:
        for payload in [
            "<testsuites>",
            "<html/>",
            report('<testcase classname="pkg"/>'),
            report(case("a", time="soon")),
            report(case("a", time="-1")),
        ]:
            with self.subTest(payload=payload):
                with self.assertRaises(JunitReportError):
                    parse_junit_report(payload)


class TestClassify(unittest.TestCase):
    def test_multi_run_transitions(self) -> None:
        runs = runs_for(
            {"steady": PASSED, "broken": FAILED, "regress": PASSED, "flip": PASSED, "fixed": FAILED},
            {"steady": PASSED, "broken": FAILED, "regress": PASSED, "flip": FAILED, "fixed": PASSED},
            {"steady": PASSED, "broken": FAILED, "regress": FAILED, "flip": PASSED, "fixed": PASSED},
            {"steady": PASSED, "broken": FAILED, "regress": FAILED, "flip": FAILED, "fixed": PASSED},
        )
        results = by_id(classify_runs(runs))
        self.assertEqual(
            {test_id: r.category for test_id, r in results.items()},
            {
                "pkg::steady": STABLE_PASS,
                "pkg::broken": STABLE_FAIL,
                "pkg::regress": NEWLY_REGRESSED,
                "pkg::flip": FLAKY,
                "pkg::fixed": FLAKY,
            },
        )
        self.assertEqual(results["pkg::flip"].transitions, 3)
        self.assertEqual(results["pkg::flip"].pass_rate, Fraction(1, 2))
        self.assertEqual(results["pkg::regress"].pass_rate, Fraction(1, 2))
        self.assertEqual(results["pkg::fixed"].pass_rate, Fraction(3, 4))

    def test_regression_resurfaces_as_flaky(self) -> None:
        runs = runs_for({"t": PASSED}, {"t": FAILED}, {"t": PASSED}, {"t": FAILED})
        self.assertEqual(classify_runs(runs)[0].category, FLAKY)

    def test_skipped_and_absent_runs_are_ignored(self) -> None:
        runs = runs_for(
            {"t": PASSED, "only_skipped": SKIPPED},
            {"t": SKIPPED, "only_skipped": SKIPPED},
            {"only_skipped": SKIPPED},
            {"t": PASSED},
        )
        [result] = classify_runs(runs)
        self.assertEqual(result.test_id, "pkg::t")
        self.assertEqual(result.category, STABLE_PASS)
        self.assertEqual((result.executed, result.skipped), (2, 1))
        self.assertEqual(result.pass_rate, Fraction(1))

    def test_skips_do_not_break_regression(self) -> None:
        runs = runs_for({"t": PASSED}, {"t": SKIPPED}, {"t": FAILED})
        [result] = classify_runs(runs)
        self.assertEqual((result.category, result.transitions), (NEWLY_REGRESSED, 1))

    def test_repeated_case_in_run_takes_worst_outcome(self) -> None:
        run = parse_junit_report(report(case("t"), case("t", FAILED, "0.5")))
        [result] = classify_runs([run])
        self.assertEqual((result.category, result.executed), (STABLE_FAIL, 1))

    def test_duration_p95_nearest_rank(self) -> None:
        runs = [
            parse_junit_report(report(case("t", time=str(seconds))))
            for seconds in range(20, 0, -1)
        ]
        self.assertEqual(classify_runs(runs)[0].duration_p95_s, 19.0)
        self.assertEqual(classify_runs(runs[:3])[0].duration_p95_s, 20.0)


class TestRender(unittest.TestCase):
    def setUp(self) -> None:
        runs = runs_for(
            {"a|b": PASSED, "broken": FAILED, "flip": PASSED, "regress": PASSED},
            {"a|b": PASSED, "broken": FAILED, "flip": FAILED, "regress": FAILED},
            {"a|b": PASSED, "broken": FAILED, "flip": PASSED, "regress": FAILED},
        )
        self.results = classify_runs(runs)

    def test_ranked_by_flakiness_then_failures(self) -> None:
        self.assertEqual(
            [r.test_id for r in self.results],
            ["pkg::flip", "pkg::regress", "pkg::broken", "pkg::a|b"],
        )

    def test_json_is_deterministic(self) -> None:
        text = render_json(self.results)
        self.assertEqual(text, render_json(list(reversed(self.results))))
        payload = json.loads(text)
        self.assertEqual(
            payload["tests"][0],
            {
                "category": FLAKY,
                "duration_p95_s": 1.0,
                "executed": 3,
                "failed": 1,
                "pass_rate": "2/3",
                "passed": 2,
                "skipped": 0,
                "test_id": "pkg::flip",
                "transitions": 2,
            },
        )
        self.assertEqual(json.loads(render_json([])), {"tests": []})

    def test_markdown_table(self) -> None:
        lines = render_markdown(self.results).splitlines()
        self.assertEqual(len(lines), 6)
        self.assertEqual(lines[2], "| 1 | `pkg::flip` | flaky | 2 | 1 | 2/3 | 1.000 |")
        self.assertEqual(lines[5], "| 4 | `pkg::a\\|b` | stable_pass | 0 | 0 | 1/1 | 1.000 |")
        self.assertEqual(render_markdown(list(reversed(self.results))), "\n".join(lines) + "\n")
        self.assertIn("_no executed tests_", render_markdown([]))


if __name__ == "__main__":
    unittest.main()
