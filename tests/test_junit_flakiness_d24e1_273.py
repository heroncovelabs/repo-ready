import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d24e1_273 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    analyze_runs,
    parse_junit_xml,
    to_json,
    to_markdown,
)


def _report(**cases: str) -> str:
    """Build a JUnit report from ``name=status`` or ``name=status:time``."""
    bodies = {PASSED: "", FAILED: "<failure/>", SKIPPED: "<skipped/>", "error": "<error/>"}
    testcases = []
    for name, spec in cases.items():
        status, _, time = spec.partition(":")
        testcases.append(
            f'<testcase classname="pkg" name="{name}" time="{time or 0}">'
            f"{bodies[status]}</testcase>"
        )
    return f'<testsuites><testsuite name="s">{"".join(testcases)}</testsuite></testsuites>'


class ParseJunitXmlTest(unittest.TestCase):
    def test_parses_statuses_and_durations(self) -> None:
        cases = parse_junit_xml(
            _report(a="passed:0.5", b="failed:1", c="skipped", d="error")
        )
        self.assertEqual(
            [(case.identifier, case.status, case.duration) for case in cases],
            [
                ("pkg.a", PASSED, 0.5),
                ("pkg.b", FAILED, 1.0),
                ("pkg.c", SKIPPED, 0.0),
                ("pkg.d", FAILED, 0.0),
            ],
        )

    def test_empty_suites_yield_no_cases(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), ())
        self.assertEqual(parse_junit_xml('<testsuite name="s" tests="0"></testsuite>'), ())

    def test_rejects_doctype_and_entity_payloads(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE t [<!ENTITY x "boom">]>'
            "<testsuites><testsuite name='&x;'/></testsuites>",
            '<!DOCTYPE testsuites SYSTEM "file:///etc/passwd"><testsuites/>',
            "<testsuites><!-- <!ENTITY x 'y'> --></testsuites>",
            "<!doctype testsuites><testsuites/>",
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaisesRegex(ValueError, "DOCTYPE or ENTITY"):
                    parse_junit_xml(payload)

    def test_rejects_malformed_and_foreign_documents(self) -> None:
        for payload in ["", "<testsuites>", "<html/>"]:
            with self.subTest(payload=payload):
                with self.assertRaises(ValueError):
                    parse_junit_xml(payload)
        with self.assertRaises(ValueError):
            parse_junit_xml(_report(a="passed:nan"))
        with self.assertRaises(TypeError):
            parse_junit_xml(b"<testsuites/>")  # type: ignore[arg-type]


class AnalyzeRunsTest(unittest.TestCase):
    def test_multi_run_transitions_classify_tests(self) -> None:
        runs = [
            _report(steady="passed", broken="failed", regress="passed", flip="passed"),
            _report(steady="passed", broken="failed", regress="passed", flip="failed"),
            _report(steady="passed", broken="failed", regress="failed", flip="passed"),
        ]
        report = analyze_runs(runs)
        by_id = {test.identifier: test for test in report.tests}

        self.assertEqual(by_id["pkg.steady"].classification, STABLE_PASS)
        self.assertEqual(by_id["pkg.broken"].classification, STABLE_FAIL)
        self.assertEqual(by_id["pkg.regress"].classification, NEWLY_REGRESSED)
        self.assertEqual(by_id["pkg.flip"].classification, FLAKY)
        self.assertEqual(by_id["pkg.flip"].history, "PFP")
        self.assertEqual(by_id["pkg.flip"].transitions, 2)
        self.assertEqual(by_id["pkg.flip"].pass_rate, Fraction(2, 3))
        self.assertEqual(by_id["pkg.regress"].pass_rate, Fraction(2, 3))
        self.assertEqual(
            [test.identifier for test in report.tests],
            ["pkg.flip", "pkg.regress", "pkg.broken", "pkg.steady"],
        )

    def test_recovery_after_failure_is_flaky(self) -> None:
        report = analyze_runs([_report(a="failed"), _report(a="passed")])
        self.assertEqual(report.tests[0].classification, FLAKY)

    def test_skipped_runs_are_ignored_and_skip_only_tests_unexecuted(self) -> None:
        runs = [
            _report(a="passed", s="skipped"),
            _report(a="skipped", s="skipped"),
            _report(a="failed"),
        ]
        report = analyze_runs(runs)
        (test,) = report.tests
        self.assertEqual(test.history, "PSF")
        self.assertEqual((test.passes, test.failures, test.skips), (1, 1, 1))
        self.assertEqual(test.pass_rate, Fraction(1, 2))
        self.assertEqual(test.classification, NEWLY_REGRESSED)
        self.assertEqual(report.unexecuted, ("pkg.s",))

    def test_duration_p95_uses_nearest_rank(self) -> None:
        runs = [_report(a=f"passed:{seconds}") for seconds in range(1, 21)]
        self.assertEqual(analyze_runs(runs).tests[0].duration_p95, 19.0)
        single = analyze_runs([_report(a="passed:0.25")])
        self.assertEqual(single.tests[0].duration_p95, 0.25)

    def test_empty_inputs(self) -> None:
        for runs in ([], ["<testsuites/>", "<testsuite name='s'/>"]):
            with self.subTest(runs=runs):
                report = analyze_runs(runs)
                self.assertEqual((report.tests, report.unexecuted), ((), ()))
        with self.assertRaises(TypeError):
            analyze_runs("<testsuites/>")

    def test_entity_payload_rejects_whole_analysis(self) -> None:
        evil = '<!DOCTYPE t [<!ENTITY x "x">]><testsuites/>'
        with self.assertRaises(ValueError):
            analyze_runs([_report(a="passed"), evil])


class RenderingTest(unittest.TestCase):
    def setUp(self) -> None:
        self.report = analyze_runs(
            [
                _report(b="passed:1", a="failed:2", c="skipped"),
                _report(b="failed:3", a="failed:4", c="skipped"),
            ]
        )

    def test_json_is_sorted_and_deterministic(self) -> None:
        text = to_json(self.report)
        self.assertEqual(text, to_json(self.report))
        payload = json.loads(text)
        self.assertEqual(list(payload), sorted(payload))
        self.assertEqual(payload["run_count"], 2)
        self.assertEqual(payload["unexecuted"], ["pkg.c"])
        self.assertEqual(
            payload["tests"][0],
            {
                "classification": NEWLY_REGRESSED,
                "duration_p95": 3.0,
                "failures": 1,
                "flip_rate": 1.0,
                "history": "PF",
                "identifier": "pkg.b",
                "pass_rate": 0.5,
                "pass_rate_exact": "1/2",
                "passes": 1,
                "skips": 0,
                "transitions": 1,
            },
        )
        self.assertEqual(payload["tests"][1]["identifier"], "pkg.a")

    def test_markdown_table_is_ranked(self) -> None:
        self.assertEqual(
            to_markdown(self.report),
            "# Flaky test triage (2 runs)\n"
            "\n"
            "| Rank | Test | Classification | Pass rate | Failures "
            "| Transitions | History | p95 (s) |\n"
            "| ---: | --- | --- | ---: | ---: | ---: | --- | ---: |\n"
            "| 1 | pkg.b | newly_regressed | 50.00% (1/2) | 1 | 1 | PF | 3.000 |\n"
            "| 2 | pkg.a | stable_fail | 0.00% (0/2) | 2 | 0 | FF | 4.000 |\n"
            "\n"
            "Unexecuted (skipped or absent in every run):\n"
            "\n"
            "- pkg.c\n",
        )

    def test_markdown_for_empty_report(self) -> None:
        self.assertEqual(
            to_markdown(analyze_runs([])),
            "# Flaky test triage (0 runs)\n\n_No executed tests._\n",
        )


if __name__ == "__main__":
    unittest.main()
