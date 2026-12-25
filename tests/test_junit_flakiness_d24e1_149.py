import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d24e1_149 import (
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


def _run(**outcomes: str) -> str:
    """Build a JUnit document; values are ``status[:time]``."""
    cases = []
    for name, spec in outcomes.items():
        status, _, time = spec.partition(":")
        time_attr = f' time="{time}"' if time else ""
        body = {"pass": "", "fail": "<failure/>", "error": "<error/>", "skip": "<skipped/>"}
        cases.append(f'<testcase classname="pkg" name="{name}"{time_attr}>{body[status]}</testcase>')
    return f'<testsuites><testsuite name="s">{"".join(cases)}</testsuite></testsuites>'


class ParseJunitRunTests(unittest.TestCase):
    def test_parses_statuses_and_durations(self) -> None:
        results = parse_junit_run(_run(b="fail:0.5", a="pass:1.25", c="skip", d="error"))
        self.assertEqual(
            results,
            (
                CaseResult("pkg.a", PASSED, 1.25),
                CaseResult("pkg.b", FAILED, 0.5),
                CaseResult("pkg.c", SKIPPED, None),
                CaseResult("pkg.d", FAILED, None),
            ),
        )

    def test_repeated_case_in_one_run_keeps_worst_outcome(self) -> None:
        xml = (
            '<testsuite><testcase name="t" time="1"/>'
            '<testcase name="t" time="2"><failure/></testcase></testsuite>'
        )
        self.assertEqual(parse_junit_run(xml), (CaseResult("t", FAILED, 2.0),))

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_run("<testsuites/>"), ())
        self.assertEqual(parse_junit_run('<testsuite name="s" tests="0"></testsuite>'), ())

    def test_rejects_entity_payloads(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE t [<!ENTITY x "boom">]><testsuites>&x;</testsuites>',
            '<!DOCTYPE t SYSTEM "file:///etc/passwd"><testsuites/>',
            '<testsuites><!ENTITY x "y"></testsuites>',
            "<!doctype testsuites><testsuites/>",
        ]
        for payload in payloads:
            with self.subTest(payload=payload), self.assertRaisesRegex(ValueError, "DOCTYPE or ENTITY"):
                parse_junit_run(payload)

    def test_rejects_undefined_entity_and_malformed_xml(self) -> None:
        for payload in ("<testsuites>&x;</testsuites>", "<testsuites>", ""):
            with self.subTest(payload=payload), self.assertRaisesRegex(ValueError, "malformed"):
                parse_junit_run(payload)

    def test_rejects_unexpected_root_and_bad_time(self) -> None:
        with self.assertRaisesRegex(ValueError, "root"):
            parse_junit_run("<html/>")
        with self.assertRaisesRegex(ValueError, "time"):
            parse_junit_run('<testsuite><testcase name="t" time="-1"/></testsuite>')

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            parse_junit_run(b"<testsuites/>")  # type: ignore[arg-type]


class ClassifyRunsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.report = analyze_junit_runs(
            [
                _run(steady="pass:1", broken="fail:2", flaky="pass:1", regress="pass:3", ghost="skip"),
                _run(steady="pass:2", broken="fail:2", flaky="fail:4", regress="pass:3", ghost="skip"),
                _run(steady="skip", broken="fail:2", flaky="pass:2", regress="fail:9", late="fail"),
                _run(steady="pass:3", broken="fail:2", flaky="fail:5", regress="fail:8"),
            ]
        )
        self.by_name = {test.identifier: test for test in self.report.tests}

    def test_multi_run_transitions(self) -> None:
        classes = {name: test.classification for name, test in self.by_name.items()}
        self.assertEqual(
            classes,
            {
                "pkg.steady": STABLE_PASS,
                "pkg.broken": STABLE_FAIL,
                "pkg.flaky": FLAKY,
                "pkg.regress": NEWLY_REGRESSED,
                "pkg.late": STABLE_FAIL,
            },
        )
        self.assertEqual(self.by_name["pkg.flaky"].history, "PFPF")
        self.assertEqual(self.by_name["pkg.flaky"].flips, 3)
        self.assertEqual(self.by_name["pkg.regress"].flips, 1)
        self.assertEqual(self.by_name["pkg.late"].history, "..F.")

    def test_recovery_after_failure_is_flaky(self) -> None:
        report = analyze_junit_runs([_run(t="fail"), _run(t="pass")])
        self.assertEqual(report.tests[0].classification, FLAKY)

    def test_skipped_runs_are_not_executions(self) -> None:
        steady = self.by_name["pkg.steady"]
        self.assertEqual((steady.passes, steady.failures, steady.skips), (3, 0, 1))
        self.assertEqual(steady.history, "PPSP")
        self.assertEqual(steady.pass_rate, Fraction(1))
        self.assertEqual(self.report.never_executed, ("pkg.ghost",))

    def test_exact_pass_rates_and_p95(self) -> None:
        self.assertEqual(self.by_name["pkg.flaky"].pass_rate, Fraction(1, 2))
        self.assertEqual(self.by_name["pkg.steady"].duration_p95, 3.0)
        self.assertEqual(self.by_name["pkg.regress"].duration_p95, 9.0)
        self.assertIsNone(self.by_name["pkg.late"].duration_p95)

        report = analyze_junit_runs([_run(t=f"pass:{n}") for n in range(1, 21)] + [_run(t="fail")])
        test = report.tests[0]
        self.assertEqual(test.pass_rate, Fraction(20, 21))
        self.assertEqual(test.duration_p95, 19.0)  # nearest rank 19 of 20 durations

    def test_ranked_by_flips_then_failures(self) -> None:
        self.assertEqual(
            [test.identifier for test in self.report.tests],
            ["pkg.flaky", "pkg.regress", "pkg.broken", "pkg.late", "pkg.steady"],
        )

    def test_no_runs(self) -> None:
        report = analyze_junit_runs([])
        self.assertEqual((report.run_count, report.tests, report.never_executed), (0, (), ()))


class RenderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.runs = [_run(a="pass:1", b="pass"), _run(a="fail:2", b="pass"), _run(a="pass:1", b="fail")]

    def test_json_is_deterministic_and_sorted(self) -> None:
        output = render_json(analyze_junit_runs(self.runs))
        self.assertEqual(output, render_json(analyze_junit_runs(self.runs)))
        payload = json.loads(output)
        self.assertEqual(list(payload), sorted(payload))
        self.assertEqual(payload["run_count"], 3)
        self.assertEqual(
            payload["tests"][0],
            {
                "classification": FLAKY,
                "duration_p95": 2.0,
                "executions": 3,
                "failures": 1,
                "flips": 2,
                "history": "PFP",
                "identifier": "pkg.a",
                "pass_rate": "2/3",
                "passes": 2,
                "skips": 0,
            },
        )
        self.assertEqual(payload["tests"][1]["classification"], NEWLY_REGRESSED)

    def test_markdown_table(self) -> None:
        output = render_markdown(analyze_junit_runs(self.runs + [_run(c="skip")]))
        lines = output.splitlines()
        self.assertEqual(lines[0], "# Flaky test triage (4 runs)")
        self.assertEqual(lines[4], "| 1 | pkg.a | flaky | 2/3 (66.67%) | 1 | 2 | 2 | `PFP.` |")
        self.assertEqual(lines[5], "| 2 | pkg.b | newly_regressed | 2/3 (66.67%) | 1 | 1 | - | `PPF.` |")
        self.assertIn("- pkg.c", lines)

    def test_markdown_escapes_pipes_and_handles_empty(self) -> None:
        report = analyze_junit_runs(['<testsuite><testcase name="a|b"/></testsuite>'])
        self.assertIn("| a\\|b |", render_markdown(report))
        self.assertIn("_no executed tests_", render_markdown(analyze_junit_runs(["<testsuites/>"])))


if __name__ == "__main__":
    unittest.main()
