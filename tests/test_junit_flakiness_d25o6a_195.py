import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d25o6a_195 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    CaseResult,
    analyze_junit_runs,
    parse_junit_run,
    render_json,
    render_markdown,
)


def _report(cases: dict[str, str], times: dict[str, str] | None = None) -> str:
    """Build a JUnit document; each case maps to "pass", "fail", "error" or "skip"."""
    times = times or {}
    body = []
    for name, outcome in cases.items():
        child = {
            "pass": "",
            "fail": "<failure message='boom'/>",
            "error": "<error/>",
            "skip": "<skipped/>",
        }[outcome]
        time = times.get(name, "1.0")
        body.append(f'<testcase classname="pkg" name="{name}" time="{time}">{child}</testcase>')
    return f'<testsuites><testsuite name="s">{"".join(body)}</testsuite></testsuites>'


class ParseJunitRunTests(unittest.TestCase):
    def test_parses_statuses_and_durations(self) -> None:
        xml = _report(
            {"a": "pass", "b": "fail", "c": "error", "d": "skip"}, {"a": "0.25"}
        )
        self.assertEqual(
            parse_junit_run(xml),
            {
                "pkg.a": CaseResult(PASSED, 0.25),
                "pkg.b": CaseResult(FAILED, 1.0),
                "pkg.c": CaseResult(FAILED, 1.0),
                "pkg.d": CaseResult(SKIPPED, 1.0),
            },
        )

    def test_single_testsuite_root_and_namespaces(self) -> None:
        xml = (
            '<testsuite xmlns="urn:x"><testcase name="t"/></testsuite>'
        )
        self.assertEqual(parse_junit_run(xml), {"t": CaseResult(PASSED, 0.0)})

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_run("<testsuites/>"), {})
        self.assertEqual(parse_junit_run('<testsuite name="s" tests="0"></testsuite>'), {})

    def test_repeated_case_in_one_run_is_merged(self) -> None:
        xml = (
            "<testsuite>"
            '<testcase name="t" time="1"/>'
            '<testcase name="t" time="2"><failure/></testcase>'
            "</testsuite>"
        )
        self.assertEqual(parse_junit_run(xml), {"t": CaseResult(FAILED, 3.0)})

    def test_rejects_doctype_and_entities(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE x [<!ENTITY a "b">]><testsuites/>',
            '<!doctype testsuites SYSTEM "file:///etc/passwd"><testsuites/>',
            "<testsuites><!ENTITY a 'b'></testsuites>",
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaisesRegex(ValueError, "DOCTYPE or ENTITY"):
                    parse_junit_run(payload)

    def test_rejects_malformed_and_unexpected_input(self) -> None:
        for payload in ["", "<testsuites>", "<html/>", '<testsuite><testcase time="x"/></testsuite>']:
            with self.subTest(payload=payload):
                with self.assertRaises(ValueError):
                    parse_junit_run(payload)
        with self.assertRaises(TypeError):
            parse_junit_run(b"<testsuites/>")  # type: ignore[arg-type]


class ClassificationTests(unittest.TestCase):
    def _by_id(self, runs: list[dict[str, str]]):
        report = analyze_junit_runs([_report(run) for run in runs])
        return report, {test.identifier: test for test in report.tests}

    def test_multi_run_transitions(self) -> None:
        report, tests = self._by_id(
            [
                {"ok": "pass", "broken": "fail", "flip": "pass", "regressed": "pass", "fixed": "fail"},
                {"ok": "pass", "broken": "fail", "flip": "fail", "regressed": "pass", "fixed": "pass"},
                {"ok": "pass", "broken": "fail", "flip": "pass", "regressed": "fail", "fixed": "pass"},
            ]
        )
        self.assertEqual(report.run_count, 3)
        self.assertEqual(tests["pkg.ok"].classification, STABLE_PASS)
        self.assertEqual(tests["pkg.broken"].classification, STABLE_FAIL)
        self.assertEqual(tests["pkg.flip"].classification, FLAKY)
        self.assertEqual(tests["pkg.flip"].transitions, 2)
        self.assertEqual(tests["pkg.regressed"].classification, NEWLY_REGRESSED)
        self.assertEqual(tests["pkg.fixed"].classification, FLAKY)
        self.assertEqual(tests["pkg.flip"].pass_rate, Fraction(2, 3))
        self.assertEqual(tests["pkg.broken"].pass_rate, Fraction(0))

    def test_regression_spanning_several_failing_runs(self) -> None:
        _, tests = self._by_id([{"t": "pass"}, {"t": "fail"}, {"t": "fail"}])
        self.assertEqual(tests["pkg.t"].classification, NEWLY_REGRESSED)

    def test_skipped_and_missing_runs_are_ignored_for_classification(self) -> None:
        report, tests = self._by_id(
            [
                {"t": "pass", "never": "skip"},
                {"t": "skip", "never": "skip"},
                {"never": "skip"},
                {"t": "pass"},
            ]
        )
        test = tests["pkg.t"]
        self.assertEqual(test.classification, STABLE_PASS)
        self.assertEqual(test.history, (PASSED, SKIPPED, None, PASSED))
        self.assertEqual((test.passed, test.failed, test.skipped), (2, 0, 1))
        self.assertEqual(test.pass_rate, Fraction(1))
        self.assertEqual(report.skipped_only, ("pkg.never",))
        self.assertNotIn("pkg.never", tests)

    def test_duration_p95_nearest_rank_over_executed_runs(self) -> None:
        durations = [str(n) for n in range(1, 21)]
        runs = [_report({"t": "pass"}, {"t": d}) for d in durations]
        runs.append(_report({"t": "skip"}, {"t": "999"}))
        test = analyze_junit_runs(runs).tests[0]
        self.assertEqual(test.duration_p95, 19.0)

    def test_empty_runs(self) -> None:
        report = analyze_junit_runs(["<testsuites/>", "<testsuite/>"])
        self.assertEqual((report.run_count, report.tests, report.skipped_only), (2, (), ()))
        self.assertIn("_no executed tests_", render_markdown(report))
        self.assertEqual(json.loads(render_json(report))["tests"], [])


class RenderingTests(unittest.TestCase):
    RUNS = [
        _report({"b": "pass", "a": "fail", "c": "fail", "z": "pass"}),
        _report({"b": "fail", "a": "pass", "c": "fail", "z": "pass"}),
        _report({"b": "pass", "a": "fail", "c": "fail", "z": "pass"}),
    ]

    def test_ranking_by_flakiness_then_failures(self) -> None:
        report = analyze_junit_runs(self.RUNS)
        self.assertEqual(
            [test.identifier for test in report.tests],
            ["pkg.a", "pkg.b", "pkg.c", "pkg.z"],
        )

    def test_json_is_deterministic_and_sorted(self) -> None:
        first = render_json(analyze_junit_runs(self.RUNS))
        reordered = [
            _report({"z": "pass", "c": "fail", "a": "fail", "b": "pass"}),
            _report({"z": "pass", "c": "fail", "a": "pass", "b": "fail"}),
            _report({"z": "pass", "c": "fail", "a": "fail", "b": "pass"}),
        ]
        self.assertEqual(first, render_json(analyze_junit_runs(reordered)))
        payload = json.loads(first)
        self.assertEqual(list(payload), sorted(payload))
        self.assertEqual(
            payload["tests"][0],
            {
                "classification": FLAKY,
                "duration_p95": 1.0,
                "failed": 2,
                "history": "FPF",
                "id": "pkg.a",
                "pass_rate": "1/3",
                "passed": 1,
                "skipped": 0,
                "transitions": 2,
            },
        )

    def test_markdown_table(self) -> None:
        markdown = render_markdown(analyze_junit_runs(self.RUNS))
        lines = markdown.splitlines()
        self.assertEqual(lines[0], "# Flaky test triage (3 runs)")
        self.assertEqual(
            lines[4], "| 1 | pkg.a | flaky | 2 | 2 | 1/3 | 1.000 | `FPF` |"
        )
        self.assertEqual(lines[-1], "| 4 | pkg.z | stable_pass | 0 | 0 | 3/3 | 1.000 | `PPP` |")

    def test_markdown_escapes_pipes(self) -> None:
        report = analyze_junit_runs(['<testsuite><testcase name="a|b"/></testsuite>'])
        self.assertIn("| a\\|b |", render_markdown(report))


if __name__ == "__main__":
    unittest.main()
