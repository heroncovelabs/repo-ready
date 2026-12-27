import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d27o10c_081 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    CaseResult,
    aggregate_runs,
    analyze_runs,
    parse_junit_run,
    report_to_json,
    report_to_markdown,
)


def _run(**outcomes: str) -> str:
    """Build a JUnit report where each keyword maps a test name to P, F, E or S."""
    cases = []
    for name, code in outcomes.items():
        body = {
            "P": "",
            "F": "<failure message='boom'/>",
            "E": "<error/>",
            "S": "<skipped/>",
        }[code]
        cases.append(f'<testcase classname="pkg" name="{name}" time="1.5">{body}</testcase>')
    return f"<testsuites><testsuite name='s'>{''.join(cases)}</testsuite></testsuites>"


def _by_id(report):
    return {stats.identifier: stats for stats in report.tests}


class ParseJunitRunTests(unittest.TestCase):
    def test_parses_statuses_and_durations_in_document_order(self) -> None:
        xml = """<?xml version="1.0" encoding="UTF-8"?>
        <testsuites>
          <testsuite name="a">
            <testcase classname="m.A" name="ok" time="0.25"/>
            <testcase classname="m.A" name="bad"><failure>trace</failure></testcase>
            <testcase name="err" time=""><error/></testcase>
            <testcase classname="m.A" name="skip"><skipped/></testcase>
          </testsuite>
        </testsuites>"""
        self.assertEqual(
            parse_junit_run(xml),
            (
                CaseResult("m.A.ok", PASSED, 0.25),
                CaseResult("m.A.bad", FAILED, None),
                CaseResult("err", FAILED, None),
                CaseResult("m.A.skip", SKIPPED, None),
            ),
        )

    def test_bare_testsuite_root_and_namespaces(self) -> None:
        xml = '<testsuite xmlns="urn:x"><testcase name="t"/></testsuite>'
        self.assertEqual(parse_junit_run(xml), (CaseResult("t", PASSED, None),))

    def test_empty_suites_yield_no_cases(self) -> None:
        self.assertEqual(parse_junit_run("<testsuites/>"), ())
        self.assertEqual(parse_junit_run('<testsuite tests="0"></testsuite>'), ())

    def test_rejects_doctype_and_entity_declarations(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE t [<!ENTITY x "y">]><testsuites>&x;</testsuites>',
            '<!DOCTYPE testsuites SYSTEM "file:///etc/passwd"><testsuites/>',
            '<testsuites><testcase name="t"><system-out><![CDATA[<!ENTITY a "b">]]>'
            "</system-out></testcase></testsuites>",
            "<!doctype testsuites><testsuites/>",
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaisesRegex(ValueError, "DOCTYPE or ENTITY"):
                    parse_junit_run(payload)

    def test_rejects_malformed_and_invalid_input(self) -> None:
        with self.assertRaisesRegex(ValueError, "malformed"):
            parse_junit_run("<testsuites><testcase></testsuites>")
        with self.assertRaisesRegex(ValueError, "root"):
            parse_junit_run("<report/>")
        with self.assertRaisesRegex(ValueError, "empty"):
            parse_junit_run("  ")
        with self.assertRaisesRegex(ValueError, "time"):
            parse_junit_run('<testsuite><testcase name="t" time="-1"/></testsuite>')
        with self.assertRaisesRegex(ValueError, "time"):
            parse_junit_run('<testsuite><testcase name="t" time="soon"/></testsuite>')
        with self.assertRaises(TypeError):
            parse_junit_run(b"<testsuites/>")  # type: ignore[arg-type]


class ClassificationTests(unittest.TestCase):
    def test_multi_run_transitions(self) -> None:
        report = analyze_runs(
            [
                _run(steady="P", broken="F", regress="P", flip="P", recover="F"),
                _run(steady="P", broken="E", regress="P", flip="F", recover="P"),
                _run(steady="P", broken="F", regress="F", flip="P", recover="P"),
                _run(steady="P", broken="F", regress="F", flip="F", recover="P"),
            ]
        )
        stats = _by_id(report)
        self.assertEqual(stats["pkg.steady"].classification, STABLE_PASS)
        self.assertEqual(stats["pkg.broken"].classification, STABLE_FAIL)
        self.assertEqual(stats["pkg.regress"].classification, NEWLY_REGRESSED)
        self.assertEqual(stats["pkg.flip"].classification, FLAKY)
        self.assertEqual(stats["pkg.recover"].classification, FLAKY)
        self.assertEqual(stats["pkg.flip"].flips, 3)
        self.assertEqual(stats["pkg.regress"].flips, 1)
        self.assertEqual(stats["pkg.regress"].pass_rate, Fraction(1, 2))
        self.assertEqual(stats["pkg.recover"].pass_rate, Fraction(3, 4))
        self.assertEqual(stats["pkg.steady"].history, (PASSED,) * 4)

    def test_ranking_by_flips_then_failures_then_identifier(self) -> None:
        report = analyze_runs(
            [
                _run(b="P", a="P", flip="P", broken="F"),
                _run(b="P", a="P", flip="F", broken="F"),
                _run(b="P", a="P", flip="P", broken="F"),
            ]
        )
        self.assertEqual(
            [stats.identifier for stats in report.tests],
            ["pkg.flip", "pkg.broken", "pkg.a", "pkg.b"],
        )

    def test_skipped_and_absent_runs_are_ignored(self) -> None:
        report = analyze_runs(
            [
                _run(t="P", ghost="S"),
                _run(t="S", ghost="S"),
                _run(ghost="S"),
                _run(t="F"),
            ]
        )
        (stats,) = report.tests
        self.assertEqual(stats.classification, NEWLY_REGRESSED)
        self.assertEqual(stats.history, (PASSED, SKIPPED, None, FAILED))
        self.assertEqual((stats.passed, stats.failed, stats.skipped), (1, 1, 1))
        self.assertEqual(stats.pass_rate, Fraction(1, 2))
        self.assertEqual(report.never_executed, ("pkg.ghost",))

    def test_duplicate_cases_in_one_run_use_worst_outcome(self) -> None:
        report = aggregate_runs(
            [
                [CaseResult("t", PASSED, 1.0), CaseResult("t", FAILED, 2.0)],
                [CaseResult("t", PASSED, 3.0)],
            ]
        )
        (stats,) = report.tests
        self.assertEqual(stats.history, (FAILED, PASSED))
        self.assertEqual(stats.duration_p95, 3.0)

    def test_duration_p95_uses_nearest_rank_of_executed_runs(self) -> None:
        runs = [[CaseResult("t", PASSED, float(seconds))] for seconds in range(1, 21)]
        runs.append([CaseResult("t", SKIPPED, 999.0)])
        runs.append([CaseResult("t", PASSED, None)])
        (stats,) = aggregate_runs(runs).tests
        self.assertEqual(stats.duration_p95, 19.0)

        (untimed,) = aggregate_runs([[CaseResult("t", PASSED, None)]]).tests
        self.assertIsNone(untimed.duration_p95)

    def test_empty_inputs(self) -> None:
        report = analyze_runs(["<testsuites/>", "<testsuite/>"])
        self.assertEqual(report.run_count, 2)
        self.assertEqual(report.tests, ())
        self.assertEqual(report.never_executed, ())
        self.assertEqual(analyze_runs([]).run_count, 0)


class RenderingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.report = analyze_runs(
            [
                _run(steady="P", flip="P", ghost="S"),
                _run(steady="P", flip="F", ghost="S"),
                _run(steady="P", flip="P"),
            ]
        )

    def test_json_is_deterministic_and_ranked(self) -> None:
        text = report_to_json(self.report)
        self.assertEqual(text, report_to_json(self.report))
        payload = json.loads(text)
        self.assertEqual(
            payload["summary"],
            {FLAKY: 1, NEWLY_REGRESSED: 0, STABLE_FAIL: 0, STABLE_PASS: 1},
        )
        self.assertEqual(payload["never_executed"], ["pkg.ghost"])
        first = payload["tests"][0]
        self.assertEqual(
            first,
            {
                "classification": FLAKY,
                "duration_p95": 1.5,
                "failed": 1,
                "flips": 2,
                "history": "PFP",
                "identifier": "pkg.flip",
                "pass_rate": "2/3",
                "pass_rate_percent": 66.67,
                "passed": 2,
                "rank": 1,
                "skipped": 0,
            },
        )
        self.assertEqual(payload["tests"][1]["identifier"], "pkg.steady")
        self.assertEqual(payload["tests"][1]["pass_rate"], "1/1")
        self.assertEqual(text, json.dumps(payload, indent=2, sort_keys=True) + "\n")

    def test_markdown_table(self) -> None:
        self.assertEqual(
            report_to_markdown(self.report),
            "# Flaky test triage\n"
            "\n"
            "Runs analyzed: 3\n"
            "\n"
            "| Rank | Test | Classification | Pass rate | Failed | Flips | p95 (s) | History |\n"
            "|---:|---|---|---:|---:|---:|---:|---|\n"
            "| 1 | pkg.flip | flaky | 2/3 (66.67%) | 1 | 2 | 1.500 | PFP |\n"
            "| 2 | pkg.steady | stable_pass | 1/1 (100.00%) | 0 | 0 | 1.500 | PPP |\n"
            "\n"
            "Never executed: pkg.ghost\n",
        )

    def test_markdown_escapes_pipes_and_handles_missing_durations(self) -> None:
        report = aggregate_runs([[CaseResult("a|b", PASSED, None)]])
        self.assertIn("| 1 | a\\|b | stable_pass | 1/1 (100.00%) | 0 | 0 | n/a | P |",
                      report_to_markdown(report))


if __name__ == "__main__":
    unittest.main()
