import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d25o6b_195 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    CaseResult,
    JUnitParseError,
    UnsafeXMLError,
    aggregate_runs,
    analyze_junit_runs,
    parse_junit_xml,
    render_json,
    render_markdown,
)


def junit(*cases: str) -> str:
    return '<testsuites><testsuite name="s">' + "".join(cases) + "</testsuite></testsuites>"


def case(name: str, outcome: str = PASSED, time: str = "0.1") -> str:
    body = {PASSED: "", FAILED: "<failure message='boom'/>", SKIPPED: "<skipped/>"}[outcome]
    return f'<testcase classname="pkg.mod" name="{name}" time="{time}">{body}</testcase>'


def run(**outcomes: str) -> list[CaseResult]:
    return [CaseResult(f"pkg::{name}", outcome, 1.0) for name, outcome in outcomes.items()]


class ParseTests(unittest.TestCase):
    def test_parses_outcomes_and_durations(self) -> None:
        document = junit(
            case("ok", PASSED, "0.5"),
            case("bad", FAILED),
            case("skip", SKIPPED),
            '<testcase classname="pkg.mod" name="err"><error/></testcase>',
        )
        self.assertEqual(
            parse_junit_xml(document),
            [
                CaseResult("pkg.mod::ok", PASSED, 0.5),
                CaseResult("pkg.mod::bad", FAILED, 0.1),
                CaseResult("pkg.mod::skip", SKIPPED, 0.1),
                CaseResult("pkg.mod::err", FAILED, 0.0),
            ],
        )

    def test_accepts_bare_testsuite_root_and_bytes(self) -> None:
        document = b'<testsuite name="s"><testcase name="t" time="2"/></testsuite>'
        self.assertEqual(parse_junit_xml(document), [CaseResult("t", PASSED, 2.0)])

    def test_empty_suites_yield_no_results(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), [])
        self.assertEqual(parse_junit_xml(junit()), [])

    def test_rejects_entity_payloads(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE lolz [<!ENTITY lol "lol">]>'
            "<testsuites><testsuite><testcase name='&lol;'/></testsuite></testsuites>",
            '<!DOCTYPE testsuites SYSTEM "file:///etc/passwd"><testsuites/>',
            "<!doctype testsuites><testsuites/>",
            b"<!ENTITY x 'y'><testsuites/>",
        ]
        for payload in payloads:
            with self.subTest(payload=payload), self.assertRaises(UnsafeXMLError):
                parse_junit_xml(payload)

    def test_rejects_malformed_documents(self) -> None:
        for payload in ["<testsuites>", "<report/>", junit("<testcase/>"),
                        junit(case("t", time="abc")), b"\xff\xfe<testsuites/>"]:
            with self.subTest(payload=payload), self.assertRaises(JUnitParseError):
                parse_junit_xml(payload)


class AggregateTests(unittest.TestCase):
    def test_multi_run_transitions(self) -> None:
        report = aggregate_runs(
            [
                run(steady=PASSED, broken=FAILED, regressed=PASSED, flaky=PASSED, recovered=FAILED),
                run(steady=PASSED, broken=FAILED, regressed=PASSED, flaky=FAILED, recovered=FAILED),
                run(steady=PASSED, broken=FAILED, regressed=FAILED, flaky=PASSED, recovered=PASSED),
            ]
        )
        statuses = {s.test_id: s.status for s in report.tests}
        self.assertEqual(
            statuses,
            {
                "pkg::steady": STABLE_PASS,
                "pkg::broken": STABLE_FAIL,
                "pkg::regressed": NEWLY_REGRESSED,
                "pkg::flaky": FLAKY,
                "pkg::recovered": FLAKY,
            },
        )
        flaky = next(s for s in report.tests if s.test_id == "pkg::flaky")
        self.assertEqual(flaky.pass_rate, Fraction(2, 3))
        self.assertEqual(flaky.flips, 2)

    def test_ranking_by_flips_then_failures_then_id(self) -> None:
        report = aggregate_runs(
            [
                run(a=PASSED, b=FAILED, c=PASSED, d=FAILED),
                run(a=PASSED, b=FAILED, c=FAILED, d=PASSED),
                run(a=PASSED, b=FAILED, c=PASSED, d=PASSED),
            ]
        )
        self.assertEqual(
            [s.test_id for s in report.tests], ["pkg::c", "pkg::d", "pkg::b", "pkg::a"]
        )

    def test_skipped_runs_are_ignored_for_classification(self) -> None:
        report = aggregate_runs(
            [
                run(t=PASSED, gone=SKIPPED),
                run(t=SKIPPED, gone=SKIPPED),
                run(t=FAILED, gone=SKIPPED),
            ]
        )
        self.assertEqual(report.skipped_only, ("pkg::gone",))
        (summary,) = report.tests
        self.assertEqual(summary.status, NEWLY_REGRESSED)
        self.assertEqual(summary.skips, 1)
        self.assertEqual(summary.pass_rate, Fraction(1, 2))
        self.assertEqual(summary.history, (PASSED, SKIPPED, FAILED))

    def test_duration_p95_uses_nearest_rank_over_executed_runs(self) -> None:
        runs = [[CaseResult("t", PASSED, float(i))] for i in range(1, 21)]
        runs.append([CaseResult("t", SKIPPED, 999.0)])
        (summary,) = aggregate_runs(runs).tests
        self.assertEqual(summary.duration_p95, 19.0)

    def test_duplicate_test_in_one_run_keeps_worst_outcome(self) -> None:
        report = aggregate_runs([[CaseResult("t", PASSED, 1.0), CaseResult("t", FAILED, 2.0)]])
        self.assertEqual(report.tests[0].status, STABLE_FAIL)

    def test_empty_runs(self) -> None:
        report = aggregate_runs([parse_junit_xml("<testsuites/>")])
        self.assertEqual(report.tests, ())
        self.assertEqual(json.loads(render_json(report))["run_count"], 1)
        self.assertIn("_no executed tests_", render_markdown(report))


class RenderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.report = analyze_junit_runs(
            [
                junit(case("a"), case("b|c", FAILED, "0.25")),
                junit(case("a", FAILED), case("b|c", FAILED, "0.5")),
            ]
        )

    def test_json_is_sorted_and_exact(self) -> None:
        output = render_json(self.report)
        self.assertEqual(output, render_json(analyze_junit_runs([
            junit(case("a"), case("b|c", FAILED, "0.25")),
            junit(case("a", FAILED), case("b|c", FAILED, "0.5")),
        ])))
        data = json.loads(output)
        self.assertEqual(output, json.dumps(data, indent=2, sort_keys=True) + "\n")
        self.assertEqual(
            data["status_counts"],
            {STABLE_PASS: 0, STABLE_FAIL: 1, FLAKY: 0, NEWLY_REGRESSED: 1},
        )
        first = data["tests"][0]
        self.assertEqual(first["test_id"], "pkg.mod::a")
        self.assertEqual(first["pass_rate"], 0.5)
        self.assertEqual(first["pass_rate_exact"], "1/2")
        self.assertEqual(data["tests"][1]["duration_p95"], 0.5)

    def test_markdown_table(self) -> None:
        lines = render_markdown(self.report).splitlines()
        self.assertEqual(lines[0], "| Rank | Test | Status | Pass rate | Failures | Flips | p95 (s) |")
        self.assertEqual(lines[2], "| 1 | `pkg.mod::a` | newly_regressed | 1/2 | 1 | 1 | 0.100 |")
        self.assertEqual(lines[3], "| 2 | `pkg.mod::b\\|c` | stable_fail | 0/2 | 2 | 0 | 0.500 |")


if __name__ == "__main__":
    unittest.main()
