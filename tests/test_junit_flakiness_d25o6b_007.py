import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d25o6b_007 import (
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

PASS, FAIL, SKIP = "pass", "fail", "skip"


def junit(cases: dict[str, str], time: str = "1.0") -> str:
    """Build a JUnit document from ``{test name: pass|fail|skip}``."""
    bodies = {PASS: "", FAIL: "<failure>boom</failure>", SKIP: "<skipped/>"}
    testcases = "".join(
        f'<testcase classname="pkg" name="{name}" time="{time}">'
        f"{bodies[outcome]}</testcase>"
        for name, outcome in cases.items()
    )
    return f"<testsuites><testsuite name='unit'>{testcases}</testsuite></testsuites>"


class ParseJunitRunTest(unittest.TestCase):
    def test_parses_outcomes_and_durations(self) -> None:
        xml = (
            '<?xml version="1.0"?>'
            '<testsuites xmlns="urn:x"><testsuite name="s">'
            '<testcase classname="a" name="ok" time="0.5"/>'
            '<testcase classname="a" name="bad"><error type="E"/></testcase>'
            '<testcase name="skip"><skipped/></testcase>'
            "</testsuite></testsuites>"
        )
        self.assertEqual(
            parse_junit_run(xml),
            (
                CaseResult("a.ok", PASSED, 0.5),
                CaseResult("a.bad", FAILED, None),
                CaseResult("skip", SKIPPED, None),
            ),
        )

    def test_bare_testsuite_root_is_accepted(self) -> None:
        xml = '<testsuite><testcase classname="a" name="t"/></testsuite>'
        self.assertEqual(parse_junit_run(xml), (CaseResult("a.t", PASSED, None),))

    def test_empty_suites_yield_no_cases(self) -> None:
        self.assertEqual(parse_junit_run("<testsuites/>"), ())
        self.assertEqual(
            parse_junit_run("<testsuites><testsuite name='s'/></testsuites>"), ()
        )

    def test_rejects_internal_entity_payload(self) -> None:
        xml = (
            '<?xml version="1.0"?>'
            '<!DOCTYPE lolz [<!ENTITY lol "lol"><!ENTITY lol2 "&lol;&lol;">]>'
            '<testsuites><testsuite name="&lol2;"/></testsuites>'
        )
        with self.assertRaisesRegex(ValueError, "DOCTYPE or ENTITY"):
            parse_junit_run(xml)

    def test_rejects_external_entity_and_late_declarations(self) -> None:
        payloads = [
            '<!doctype t [<!ENTITY x SYSTEM "file:///etc/passwd">]><t>&x;</t>',
            "<testsuites><!ENTITY x 'y'></testsuites>",
        ]
        for xml in payloads:
            with self.subTest(xml=xml), self.assertRaises(ValueError):
                parse_junit_run(xml)

    def test_rejects_malformed_or_foreign_documents(self) -> None:
        for xml in ["", "<testsuites>", "<html/>"]:
            with self.subTest(xml=xml), self.assertRaises(ValueError):
                parse_junit_run(xml)
        with self.assertRaises(TypeError):
            parse_junit_run(b"<testsuites/>")  # type: ignore[arg-type]

    def test_rejects_invalid_time(self) -> None:
        for time in ["abc", "-1", "nan", "inf"]:
            with self.subTest(time=time), self.assertRaises(ValueError):
                parse_junit_run(junit({"t": PASS}, time=time))


class ClassifyRunsTest(unittest.TestCase):
    def classify(self, *runs: dict[str, str]) -> dict[str, str]:
        report = analyze_junit_runs([junit(run) for run in runs])
        return {test.identifier: test.classification for test in report.tests}

    def test_multi_run_transitions(self) -> None:
        result = self.classify(
            {"steady": PASS, "broken": FAIL, "regress": PASS, "flip": PASS, "fixed": FAIL},
            {"steady": PASS, "broken": FAIL, "regress": PASS, "flip": FAIL, "fixed": PASS},
            {"steady": PASS, "broken": FAIL, "regress": FAIL, "flip": PASS, "fixed": PASS},
        )
        self.assertEqual(
            result,
            {
                "pkg.steady": STABLE_PASS,
                "pkg.broken": STABLE_FAIL,
                "pkg.regress": NEWLY_REGRESSED,
                "pkg.flip": FLAKY,
                "pkg.fixed": FLAKY,
            },
        )

    def test_regression_after_recovery_is_flaky(self) -> None:
        result = self.classify({"t": PASS}, {"t": FAIL}, {"t": PASS}, {"t": FAIL})
        self.assertEqual(result, {"pkg.t": FLAKY})

    def test_skipped_runs_are_ignored_for_classification(self) -> None:
        report = analyze_junit_runs(
            [
                junit({"t": PASS, "never": SKIP}),
                junit({"t": SKIP, "never": SKIP}),
                junit({"t": FAIL}),
            ]
        )
        (test,) = report.tests
        self.assertEqual(test.classification, NEWLY_REGRESSED)
        self.assertEqual((test.passed, test.failed, test.skipped), (1, 1, 1))
        self.assertEqual(test.flips, 1)
        self.assertEqual(report.never_executed, ("pkg.never",))

    def test_exact_pass_rate_and_p95(self) -> None:
        runs = [junit({"t": FAIL if i % 3 == 0 else PASS}, time=f"{i}.0") for i in range(1, 21)]
        (test,) = analyze_junit_runs(runs).tests
        self.assertEqual(test.pass_rate, Fraction(14, 20))
        # Nearest rank: ceil(0.95 * 20) = 19th of 1.0 .. 20.0.
        self.assertEqual(test.duration_p95, 19.0)

    def test_duplicate_case_within_run_keeps_failure(self) -> None:
        xml = (
            "<testsuite>"
            '<testcase classname="pkg" name="t"/>'
            '<testcase classname="pkg" name="t"><failure/></testcase>'
            "</testsuite>"
        )
        (test,) = analyze_junit_runs([xml]).tests
        self.assertEqual(test.classification, STABLE_FAIL)

    def test_empty_runs_produce_empty_report(self) -> None:
        report = analyze_junit_runs(["<testsuites/>", "<testsuite/>"])
        self.assertEqual((report.run_count, report.tests, report.never_executed), (2, (), ()))
        self.assertEqual(analyze_junit_runs([]).run_count, 0)


class RenderTest(unittest.TestCase):
    RUNS = [
        junit({"b_fail": FAIL, "a_pass": PASS, "flaky": PASS, "flappy": FAIL}),
        junit({"b_fail": FAIL, "a_pass": PASS, "flaky": FAIL, "flappy": PASS}),
        junit({"b_fail": FAIL, "a_pass": PASS, "flaky": PASS, "flappy": PASS}),
    ]

    def test_ranked_by_flips_then_failures_then_name(self) -> None:
        report = analyze_junit_runs(self.RUNS)
        self.assertEqual(
            [test.identifier for test in report.tests],
            ["pkg.flaky", "pkg.flappy", "pkg.b_fail", "pkg.a_pass"],
        )

    def test_json_is_deterministic_and_sorted(self) -> None:
        output = render_json(analyze_junit_runs(self.RUNS))
        self.assertEqual(output, render_json(analyze_junit_runs(list(self.RUNS))))
        data = json.loads(output)
        self.assertEqual(output, json.dumps(data, indent=2, sort_keys=True) + "\n")
        self.assertEqual(
            data["summary"],
            {FLAKY: 2, NEWLY_REGRESSED: 0, STABLE_FAIL: 1, STABLE_PASS: 1},
        )
        self.assertEqual(
            data["tests"][0],
            {
                "classification": FLAKY,
                "duration_p95": 1.0,
                "failed": 1,
                "flips": 2,
                "identifier": "pkg.flaky",
                "pass_rate": "2/3",
                "passed": 2,
                "skipped": 0,
            },
        )

    def test_markdown_table(self) -> None:
        output = render_markdown(analyze_junit_runs(self.RUNS))
        lines = output.splitlines()
        self.assertEqual(lines[0], "# Flaky test triage (3 runs)")
        self.assertEqual(
            lines[4], "| 1 | pkg.flaky | flaky | 66.67% (2/3) | 1 | 2 | 1.000 |"
        )
        self.assertEqual(
            lines[7], "| 4 | pkg.a_pass | stable_pass | 100.00% (1/1) | 0 | 0 | 1.000 |"
        )

    def test_markdown_escapes_pipes_and_handles_empty_report(self) -> None:
        xml = '<testsuite><testcase name="a|b"/><testcase name="s"><skipped/></testcase></testsuite>'
        output = render_markdown(analyze_junit_runs([xml]))
        self.assertIn("| 1 | a\\|b | stable_pass |", output)
        self.assertIn("Never executed: s", output)
        self.assertIn("_no executed tests_", render_markdown(analyze_junit_runs([])))


if __name__ == "__main__":
    unittest.main()
