import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d24e1_176 import (
    FAILED,
    PASSED,
    SKIPPED,
    analyze_runs,
    parse_junit_run,
    render_json,
    render_markdown,
)


def run(*cases: str) -> str:
    """Build a JUnit report from ``(name, outcome[, time])`` case specs."""
    body = []
    for spec in cases:
        name, outcome, *time = spec.split(":")
        time_attr = f' time="{time[0]}"' if time else ""
        child = {"pass": "", "fail": "<failure/>", "error": "<error/>", "skip": "<skipped/>"}[
            outcome
        ]
        body.append(f'<testcase classname="pkg" name="{name}"{time_attr}>{child}</testcase>')
    return f'<testsuites><testsuite name="unit">{"".join(body)}</testsuite></testsuites>'


def by_id(entries):
    return {entry.test_id: entry for entry in entries}


class ParseJunitRunTests(unittest.TestCase):
    def test_outcomes_durations_and_namespaces(self) -> None:
        xml_text = (
            '<?xml version="1.0"?>'
            '<testsuite xmlns="urn:junit" name="unit">'
            '<testcase classname="pkg" name="ok" time="0.5"/>'
            '<testcase classname="pkg" name="bad"><error message="boom"/></testcase>'
            '<testcase name="skip"><skipped/></testcase>'
            "</testsuite>"
        )
        results = parse_junit_run(xml_text)
        self.assertEqual(results["pkg.ok"].outcome, PASSED)
        self.assertEqual(results["pkg.ok"].duration, 0.5)
        self.assertEqual(results["pkg.bad"].outcome, FAILED)
        self.assertIsNone(results["pkg.bad"].duration)
        self.assertEqual(results["skip"].outcome, SKIPPED)

    def test_empty_suites_yield_no_results(self) -> None:
        self.assertEqual(parse_junit_run("<testsuites/>"), {})
        self.assertEqual(parse_junit_run('<testsuite name="empty" tests="0"></testsuite>'), {})
        self.assertEqual(analyze_runs(["<testsuites/>", "<testsuites/>"]), ())

    def test_repeated_case_takes_worst_outcome_and_sums_time(self) -> None:
        results = parse_junit_run(run("t:pass:1", "t:fail:2"))
        self.assertEqual(results["pkg.t"].outcome, FAILED)
        self.assertEqual(results["pkg.t"].duration, 3.0)

    def test_rejects_entity_and_doctype_payloads(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE t [<!ENTITY a "aaaa">]>'
            "<testsuites><testsuite name='&a;'/></testsuites>",
            '<!DOCTYPE testsuites SYSTEM "file:///etc/passwd"><testsuites/>',
            "<!-- c --><!doctype testsuites><testsuites/>",
            '<testsuites><!ENTITY x "y"></testsuites>',
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaisesRegex(ValueError, "DOCTYPE or ENTITY"):
                    parse_junit_run(payload)

    def test_rejects_invalid_documents(self) -> None:
        for payload in ["", "<testsuites>", "<report/>"]:
            with self.subTest(payload=payload):
                with self.assertRaises(ValueError):
                    parse_junit_run(payload)
        with self.assertRaisesRegex(ValueError, "time"):
            parse_junit_run(run("t:pass:-1"))
        with self.assertRaises(TypeError):
            parse_junit_run(b"<testsuites/>")


class AnalyzeRunsTests(unittest.TestCase):
    def test_multi_run_transitions(self) -> None:
        entries = by_id(
            analyze_runs(
                [
                    run("stable:pass", "broken:fail", "regress:pass", "flaky:pass", "fixed:fail"),
                    run("stable:pass", "broken:fail", "regress:pass", "flaky:fail", "fixed:pass"),
                    run("stable:pass", "broken:fail", "regress:fail", "flaky:pass", "fixed:pass"),
                    run("stable:pass", "broken:error", "regress:fail", "flaky:fail", "fixed:pass"),
                ]
            )
        )
        self.assertEqual(entries["pkg.stable"].classification, "stable_pass")
        self.assertEqual(entries["pkg.broken"].classification, "stable_fail")
        self.assertEqual(entries["pkg.regress"].classification, "newly_regressed")
        self.assertEqual(entries["pkg.flaky"].classification, "flaky")
        self.assertEqual(entries["pkg.fixed"].classification, "flaky")
        self.assertEqual(entries["pkg.flaky"].flips, 3)
        self.assertEqual(entries["pkg.regress"].flips, 1)
        self.assertEqual(entries["pkg.flaky"].pass_rate, Fraction(1, 2))
        self.assertEqual(entries["pkg.fixed"].pass_rate, Fraction(3, 4))
        self.assertEqual(entries["pkg.broken"].pass_rate, Fraction(0))

    def test_skipped_and_absent_runs_are_ignored(self) -> None:
        entries = by_id(
            analyze_runs(
                [
                    run("a:pass", "s:skip"),
                    run("a:skip", "s:skip"),
                    run("a:fail"),
                    run("a:skip", "late:pass"),
                ]
            )
        )
        a = entries["pkg.a"]
        self.assertEqual(a.history, (PASSED, SKIPPED, FAILED, SKIPPED))
        self.assertEqual(a.classification, "newly_regressed")
        self.assertEqual((a.passes, a.failures, a.skips), (1, 1, 2))
        self.assertEqual(a.pass_rate, Fraction(1, 2))

        never = entries["pkg.s"]
        self.assertEqual(never.classification, "skipped")
        self.assertIsNone(never.pass_rate)
        self.assertEqual(never.history, (SKIPPED, SKIPPED, None, None))

        late = entries["pkg.late"]
        self.assertEqual(late.history, (None, None, None, PASSED))
        self.assertEqual(late.classification, "stable_pass")

    def test_duration_p95_uses_nearest_rank_over_executed_runs(self) -> None:
        runs = [run(f"t:pass:{seconds}") for seconds in range(1, 21)]
        runs.append(run("t:skip:999"))
        self.assertEqual(analyze_runs(runs)[0].duration_p95, 19.0)
        self.assertEqual(analyze_runs([run("t:pass:0.25")])[0].duration_p95, 0.25)
        self.assertIsNone(analyze_runs([run("t:pass")])[0].duration_p95)

    def test_ranked_by_flips_then_failures_then_id(self) -> None:
        entries = analyze_runs(
            [
                run("b:fail", "a:fail", "c:pass", "d:pass"),
                run("b:fail", "a:fail", "c:fail", "d:pass"),
                run("b:fail", "a:fail", "c:pass", "d:pass"),
            ]
        )
        self.assertEqual([e.test_id for e in entries], ["pkg.c", "pkg.a", "pkg.b", "pkg.d"])

    def test_rejects_bare_string(self) -> None:
        with self.assertRaises(TypeError):
            analyze_runs("<testsuites/>")


class RenderTests(unittest.TestCase):
    RUNS = [run("x:pass:1", "y|z:fail"), run("x:fail:3", "y|z:fail")]

    def test_json_is_deterministic_and_sorted(self) -> None:
        entries = analyze_runs(self.RUNS)
        text = render_json(entries)
        self.assertEqual(text, render_json(tuple(reversed(entries))))
        payload = json.loads(text)
        self.assertEqual(text, json.dumps(payload, indent=2, sort_keys=True) + "\n")
        self.assertEqual(
            payload["tests"][0],
            {
                "classification": "newly_regressed",
                "duration_p95": 3.0,
                "failures": 1,
                "flips": 1,
                "history": "PF",
                "passes": 1,
                "pass_rate": "1/2",
                "skips": 0,
                "test_id": "pkg.x",
            },
        )
        self.assertEqual(payload["tests"][1]["pass_rate"], "0/2")

    def test_markdown_table(self) -> None:
        text = render_markdown(analyze_runs(self.RUNS))
        lines = text.splitlines()
        self.assertEqual(len(lines), 4)
        self.assertEqual(
            lines[2],
            "| 1 | pkg.x | newly_regressed | 1/2 (50.0%) | 1 | 1 | 3.000 | `PF` |",
        )
        self.assertEqual(
            lines[3], "| 2 | pkg.y\\|z | stable_fail | 0/2 (0.0%) | 2 | 0 | n/a | `FF` |"
        )

    def test_empty_reports_render_header_only(self) -> None:
        self.assertEqual(render_json(()), '{\n  "tests": []\n}\n')
        self.assertEqual(len(render_markdown(()).splitlines()), 2)


if __name__ == "__main__":
    unittest.main()
