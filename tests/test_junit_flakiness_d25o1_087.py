import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d25o1_087 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    CaseResult,
    analyze_junit_runs,
    parse_junit_xml,
    report_to_json,
    report_to_markdown,
)


def _report(cases: dict[str, str]) -> str:
    """Build a JUnit report; outcome is ``pass``, ``fail``, ``error`` or ``skip``."""
    bodies = {"pass": "", "fail": "<failure/>", "error": "<error/>", "skip": "<skipped/>"}
    testcases = "".join(
        f'<testcase classname="suite" name="{name}" time="1.0">{bodies[outcome]}</testcase>'
        for name, outcome in cases.items()
    )
    return f'<testsuites><testsuite name="s">{testcases}</testsuite></testsuites>'


class ParseJunitXmlTest(unittest.TestCase):
    def test_parses_outcomes_and_durations(self) -> None:
        xml = (
            '<testsuite name="s">'
            '<testcase classname="a.B" name="ok" time="0.5"/>'
            '<testcase classname="a.B" name="bad" time="1.25"><failure message="x"/></testcase>'
            '<testcase name="err"><error/></testcase>'
            '<testcase classname="a.B" name="skip"><skipped/></testcase>'
            "</testsuite>"
        )
        self.assertEqual(
            parse_junit_xml(xml),
            (
                CaseResult("a.B.ok", PASSED, 0.5),
                CaseResult("a.B.bad", FAILED, 1.25),
                CaseResult("err", FAILED, None),
                CaseResult("a.B.skip", SKIPPED, None),
            ),
        )

    def test_empty_suites_yield_no_cases(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), ())
        self.assertEqual(parse_junit_xml('<testsuite name="s" tests="0"></testsuite>'), ())

    def test_rejects_doctype_and_entity_declarations(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE t [<!ENTITY x "boom">]><testsuites>&x;</testsuites>',
            '<!DOCTYPE testsuites SYSTEM "file:///etc/passwd"><testsuites/>',
            "<testsuites><!-- --><!entity x 'y'></testsuites>",
        ]
        for payload in payloads:
            with self.subTest(payload=payload), self.assertRaises(ValueError) as ctx:
                parse_junit_xml(payload)
            self.assertNotIn("boom", str(ctx.exception))

    def test_rejects_malformed_and_unexpected_input(self) -> None:
        for payload in ["", "<testsuites>", "<html/>", '<testsuite><testcase time="-1"/></testsuite>']:
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                parse_junit_xml(payload)
        with self.assertRaises(TypeError):
            parse_junit_xml(b"<testsuites/>")  # type: ignore[arg-type]


class ClassifyRunsTest(unittest.TestCase):
    def test_multi_run_transitions(self) -> None:
        runs = [
            _report({"stable": "pass", "broken": "fail", "regress": "pass", "flaky": "pass"}),
            _report({"stable": "pass", "broken": "error", "regress": "pass", "flaky": "fail"}),
            _report({"stable": "pass", "broken": "fail", "regress": "fail", "flaky": "pass"}),
        ]
        tests = {t.identifier: t for t in analyze_junit_runs(runs).tests}

        self.assertEqual(tests["suite.stable"].classification, STABLE_PASS)
        self.assertEqual(tests["suite.broken"].classification, STABLE_FAIL)
        self.assertEqual(tests["suite.regress"].classification, NEWLY_REGRESSED)
        self.assertEqual(tests["suite.flaky"].classification, FLAKY)
        self.assertEqual(tests["suite.regress"].pass_rate, Fraction(2, 3))
        self.assertEqual(tests["suite.flaky"].flip_rate, Fraction(1))
        self.assertEqual(tests["suite.regress"].flip_rate, Fraction(1, 2))

    def test_recovery_after_failure_is_flaky(self) -> None:
        runs = [_report({"t": "fail"}), _report({"t": "pass"})]
        self.assertEqual(analyze_junit_runs(runs).tests[0].classification, FLAKY)

    def test_skipped_and_absent_runs_are_ignored(self) -> None:
        runs = [
            _report({"t": "pass", "never": "skip"}),
            _report({"t": "skip", "never": "skip"}),
            _report({}),
            _report({"t": "fail"}),
        ]
        report = analyze_junit_runs(runs)
        (test,) = report.tests
        self.assertEqual(report.run_count, 4)
        self.assertEqual(test.history, (PASSED, SKIPPED, None, FAILED))
        self.assertEqual((test.passed, test.failed, test.skipped), (1, 1, 1))
        self.assertEqual(test.classification, NEWLY_REGRESSED)
        self.assertEqual(report.unexecuted_tests, ("suite.never",))

    def test_empty_runs(self) -> None:
        report = analyze_junit_runs(["<testsuites/>", "<testsuite/>"])
        self.assertEqual((report.run_count, report.tests, report.unexecuted_tests), (2, (), ()))
        self.assertEqual(analyze_junit_runs([]).run_count, 0)

    def test_duration_p95_nearest_rank(self) -> None:
        runs = [
            f'<testsuite><testcase name="t" time="{seconds}"/></testsuite>'
            for seconds in range(1, 21)
        ]
        self.assertEqual(analyze_junit_runs(runs).tests[0].duration_p95, 19.0)
        no_time = analyze_junit_runs(['<testsuite><testcase name="t"/></testsuite>'])
        self.assertIsNone(no_time.tests[0].duration_p95)

    def test_ranked_by_flip_rate_then_failures(self) -> None:
        runs = [
            _report({"a": "pass", "b": "fail", "c": "pass", "d": "pass"}),
            _report({"a": "fail", "b": "fail", "c": "pass", "d": "pass"}),
            _report({"a": "pass", "b": "fail", "c": "pass", "d": "fail"}),
        ]
        ranked = [t.identifier for t in analyze_junit_runs(runs).tests]
        self.assertEqual(ranked, ["suite.a", "suite.d", "suite.b", "suite.c"])


class RenderTest(unittest.TestCase):
    RUNS = [
        _report({"z|pipe": "pass", "a": "pass"}),
        _report({"z|pipe": "fail", "a": "pass"}),
    ]

    def test_json_is_deterministic_and_exact(self) -> None:
        first = report_to_json(analyze_junit_runs(self.RUNS))
        self.assertEqual(first, report_to_json(analyze_junit_runs(list(self.RUNS))))
        data = json.loads(first)
        self.assertEqual(first, json.dumps(data, indent=2, sort_keys=True) + "\n")
        self.assertEqual(
            data["tests"][0],
            {
                "classification": NEWLY_REGRESSED,
                "duration_p95": 1.0,
                "failed": 1,
                "flip_rate": "1/1",
                "history": "PF",
                "id": "suite.z|pipe",
                "pass_rate": "1/2",
                "passed": 1,
                "skipped": 0,
            },
        )
        self.assertEqual(data["tests"][1]["id"], "suite.a")

    def test_markdown_table(self) -> None:
        lines = report_to_markdown(analyze_junit_runs(self.RUNS)).splitlines()
        self.assertEqual(
            lines[2],
            "| 1 | suite.z\\|pipe | newly_regressed | 1/2 (50.00%) | 1/1 | 1 | 1.000 | `PF` |",
        )
        self.assertEqual(
            lines[3],
            "| 2 | suite.a | stable_pass | 1/1 (100.00%) | 0/1 | 0 | 1.000 | `PP` |",
        )


if __name__ == "__main__":
    unittest.main()
