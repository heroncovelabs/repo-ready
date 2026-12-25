import json
import unittest
from decimal import Decimal
from fractions import Fraction

from repo_ready.junit_flakiness_d24e1_373 import (
    FAILED,
    FLAKY,
    NEVER_EXECUTED,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    analyze_runs,
    parse_junit_run,
    report_to_json,
    report_to_markdown,
)

_OUTCOME_CHILD = {
    "P": "",
    "F": "<failure message='boom'/>",
    "E": "<error/>",
    "S": "<skipped/>",
}


def _run(cases: dict[str, str], times: dict[str, str] | None = None) -> str:
    """Build a JUnit report: ``{"name": "P" | "F" | "E" | "S"}``."""
    times = times or {}
    body = "".join(
        f'<testcase classname="pkg.Mod" name="{name}" time="{times.get(name, "0.1")}">'
        f"{_OUTCOME_CHILD[outcome]}</testcase>"
        for name, outcome in cases.items()
    )
    return f'<testsuites><testsuite name="s">{body}</testsuite></testsuites>'


def _by_id(report):
    return {test.identifier: test for test in report.tests}


class TestParseJunitRun(unittest.TestCase):
    def test_statuses_and_durations(self) -> None:
        xml = _run({"a": "P", "b": "F", "c": "E", "d": "S"}, {"a": "1.25"})
        results = parse_junit_run(xml)
        self.assertEqual(
            [(r.identifier, r.status) for r in results],
            [
                ("pkg.Mod.a", PASSED),
                ("pkg.Mod.b", FAILED),
                ("pkg.Mod.c", FAILED),
                ("pkg.Mod.d", SKIPPED),
            ],
        )
        self.assertEqual(results[0].duration, Decimal("1.25"))

    def test_single_testsuite_root_and_namespace(self) -> None:
        xml = '<testsuite xmlns="urn:x"><testcase name="t"><skipped/></testcase></testsuite>'
        (result,) = parse_junit_run(xml)
        self.assertEqual((result.identifier, result.status), ("t", SKIPPED))
        self.assertEqual(result.duration, Decimal(0))

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_run("<testsuites/>"), ())
        self.assertEqual(
            parse_junit_run('<testsuites><testsuite name="empty" tests="0"/></testsuites>'),
            (),
        )

    def test_rejects_doctype_and_entities(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE testsuites [<!ENTITY x "y">]>'
            "<testsuites>&x;</testsuites>",
            '<!DOCTYPE testsuites SYSTEM "file:///etc/passwd"><testsuites/>',
            '<testsuites><!-- <!ENTITY sneaky "1"> --></testsuites>',
            "<!doctype testsuites><testsuites/>",
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaises(ValueError) as ctx:
                    parse_junit_run(payload)
                self.assertIn("DOCTYPE or ENTITY", str(ctx.exception))

    def test_rejects_malformed_and_wrong_root(self) -> None:
        for payload in ["", "<testsuites>", "<report/>"]:
            with self.subTest(payload=payload):
                with self.assertRaises(ValueError):
                    parse_junit_run(payload)

    def test_rejects_invalid_time(self) -> None:
        for time in ["abc", "-1", "NaN", "Infinity"]:
            with self.subTest(time=time):
                with self.assertRaises(ValueError):
                    parse_junit_run(_run({"a": "P"}, {"a": time}))

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            parse_junit_run(b"<testsuites/>")  # type: ignore[arg-type]


class TestAnalyzeRuns(unittest.TestCase):
    def test_multi_run_transitions(self) -> None:
        runs = [
            _run({"stable": "P", "broken": "F", "regress": "P", "flaky": "P", "fixed": "F"}),
            _run({"stable": "P", "broken": "E", "regress": "P", "flaky": "F", "fixed": "P"}),
            _run({"stable": "P", "broken": "F", "regress": "F", "flaky": "P", "fixed": "P"}),
        ]
        tests = _by_id(analyze_runs(runs))
        self.assertEqual(tests["pkg.Mod.stable"].classification, STABLE_PASS)
        self.assertEqual(tests["pkg.Mod.broken"].classification, STABLE_FAIL)
        self.assertEqual(tests["pkg.Mod.regress"].classification, NEWLY_REGRESSED)
        self.assertEqual(tests["pkg.Mod.flaky"].classification, FLAKY)
        self.assertEqual(tests["pkg.Mod.fixed"].classification, FLAKY)
        self.assertEqual(tests["pkg.Mod.flaky"].flips, 2)
        self.assertEqual(tests["pkg.Mod.regress"].flips, 1)
        self.assertEqual(tests["pkg.Mod.regress"].pass_rate, Fraction(2, 3))
        self.assertEqual(tests["pkg.Mod.broken"].pass_rate, Fraction(0))

    def test_regression_that_recovers_is_flaky(self) -> None:
        runs = [_run({"t": o}) for o in "PFFP"]
        (test,) = analyze_runs(runs).tests
        self.assertEqual(test.classification, FLAKY)

    def test_skipped_and_absent_runs_are_ignored(self) -> None:
        runs = [
            _run({"t": "P", "never": "S"}),
            _run({"t": "S", "never": "S"}),
            _run({"never": "S"}),
            _run({"t": "F", "never": "S"}),
        ]
        tests = _by_id(analyze_runs(runs))
        t = tests["pkg.Mod.t"]
        self.assertEqual(t.history, (PASSED, SKIPPED, None, FAILED))
        self.assertEqual((t.passes, t.failures, t.skips, t.executions), (1, 1, 1, 2))
        self.assertEqual(t.pass_rate, Fraction(1, 2))
        self.assertEqual(t.classification, NEWLY_REGRESSED)

        never = tests["pkg.Mod.never"]
        self.assertEqual(never.classification, NEVER_EXECUTED)
        self.assertIsNone(never.pass_rate)
        self.assertIsNone(never.duration_p95)
        self.assertEqual(never.skips, 4)

    def test_duration_p95_nearest_rank(self) -> None:
        runs = [_run({"t": "P"}, {"t": str(i)}) for i in range(20, 0, -1)]
        runs.append(_run({"t": "S"}, {"t": "999"}))  # skipped: excluded
        (test,) = analyze_runs(runs).tests
        self.assertEqual(test.duration_p95, Decimal(19))

        (single,) = analyze_runs([_run({"t": "P"}, {"t": "0.3"})]).tests
        self.assertEqual(single.duration_p95, Decimal("0.3"))

    def test_duplicate_case_in_one_run_failure_wins(self) -> None:
        xml = (
            "<testsuite>"
            '<testcase name="t" time="1"/>'
            '<testcase name="t" time="2"><failure/></testcase>'
            "</testsuite>"
        )
        (test,) = analyze_runs([xml]).tests
        self.assertEqual(test.history, (FAILED,))
        self.assertEqual(test.duration_p95, Decimal(2))

    def test_empty_inputs(self) -> None:
        self.assertEqual(analyze_runs([]).tests, ())
        report = analyze_runs(["<testsuites/>", "<testsuite/>"])
        self.assertEqual((report.run_count, report.tests), (2, ()))

    def test_ranking_by_flips_then_failures_then_identifier(self) -> None:
        runs = [
            _run({"z_ok": "P", "a_ok": "P", "fail": "F", "regress": "P", "flaky": "P"}),
            _run({"z_ok": "P", "a_ok": "P", "fail": "F", "regress": "F", "flaky": "F"}),
            _run({"z_ok": "P", "a_ok": "P", "fail": "F", "regress": "F", "flaky": "P"}),
        ]
        order = [t.identifier for t in analyze_runs(runs).tests]
        self.assertEqual(
            order,
            ["pkg.Mod.flaky", "pkg.Mod.regress", "pkg.Mod.fail", "pkg.Mod.a_ok", "pkg.Mod.z_ok"],
        )

    def test_error_propagates_from_any_run(self) -> None:
        with self.assertRaises(ValueError):
            analyze_runs([_run({"t": "P"}), "<!DOCTYPE x><testsuites/>"])


class TestRendering(unittest.TestCase):
    def setUp(self) -> None:
        self.runs = [
            _run({"b|pipe": "P", "a": "P", "never": "S"}, {"a": "0.5"}),
            _run({"b|pipe": "F", "a": "P", "never": "S"}, {"a": "1.5"}),
        ]

    def test_json_is_deterministic_and_exact(self) -> None:
        text = report_to_json(analyze_runs(self.runs))
        self.assertEqual(text, report_to_json(analyze_runs(list(self.runs))))
        payload = json.loads(text)
        self.assertEqual(payload["run_count"], 2)
        self.assertEqual(
            [t["identifier"] for t in payload["tests"]],
            ["pkg.Mod.b|pipe", "pkg.Mod.a", "pkg.Mod.never"],
        )
        first = payload["tests"][0]
        self.assertEqual(first["classification"], NEWLY_REGRESSED)
        self.assertEqual(first["pass_rate"], "1/2")
        self.assertEqual(first["history"], [PASSED, FAILED])
        self.assertEqual(payload["tests"][1]["duration_p95_s"], "1.5")
        self.assertIsNone(payload["tests"][2]["pass_rate"])
        self.assertEqual(list(first), sorted(first))

    def test_markdown_table(self) -> None:
        markdown = report_to_markdown(analyze_runs(self.runs))
        lines = markdown.splitlines()
        self.assertEqual(lines[0], "## Flaky test triage (2 runs)")
        self.assertEqual(
            lines[4],
            "| pkg.Mod.b\\|pipe | newly_regressed | PF | 1/2 (50.00%) | 1 | 1 | 0.1 |",
        )
        self.assertEqual(
            lines[5], "| pkg.Mod.a | stable_pass | PP | 2/2 (100.00%) | 0 | 0 | 1.5 |"
        )
        self.assertEqual(lines[6], "| pkg.Mod.never | skipped | SS | n/a | 0 | 0 | n/a |")

    def test_markdown_empty_report(self) -> None:
        markdown = report_to_markdown(analyze_runs([]))
        self.assertIn("| _no tests_ |", markdown)


if __name__ == "__main__":
    unittest.main()
