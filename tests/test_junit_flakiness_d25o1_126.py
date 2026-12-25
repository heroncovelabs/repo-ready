import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d25o1_126 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    JUnitFlakinessError,
    RunOutcome,
    analyze_junit_runs,
    parse_junit_run,
    render_json,
    render_markdown,
)


def _case(name, status, time="0.1"):
    body = {
        PASSED: "",
        FAILED: "<failure message='boom'>trace</failure>",
        SKIPPED: "<skipped/>",
    }[status]
    return f'<testcase classname="pkg" name="{name}" time="{time}">{body}</testcase>'


def _report(*cases):
    return (
        '<?xml version="1.0"?><testsuites><testsuite name="unit">'
        + "".join(cases)
        + "</testsuite></testsuites>"
    )


def _by_id(report):
    return {test.identifier: test for test in report.tests}


class ParseJUnitRunTests(unittest.TestCase):
    def test_parses_statuses_and_durations(self) -> None:
        xml = _report(
            _case("ok", PASSED, "0.5"),
            _case("bad", FAILED),
            '<testcase classname="pkg" name="err"><error type="E"/></testcase>',
            _case("skip", SKIPPED),
        )
        self.assertEqual(
            parse_junit_run(xml),
            {
                "pkg.ok": RunOutcome(PASSED, 0.5),
                "pkg.bad": RunOutcome(FAILED, 0.1),
                "pkg.err": RunOutcome(FAILED, 0.0),
                "pkg.skip": RunOutcome(SKIPPED, 0.1),
            },
        )

    def test_single_testsuite_root_and_bytes(self) -> None:
        xml = b'<testsuite name="s"><testcase name="t" time="1"/></testsuite>'
        self.assertEqual(parse_junit_run(xml), {"t": RunOutcome(PASSED, 1.0)})

    def test_duplicate_cases_failure_wins_and_durations_sum(self) -> None:
        xml = _report(_case("t", PASSED, "1"), _case("t", FAILED, "2"))
        self.assertEqual(parse_junit_run(xml), {"pkg.t": RunOutcome(FAILED, 3.0)})

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_run("<testsuites/>"), {})
        self.assertEqual(parse_junit_run('<testsuite name="s" tests="0"/>'), {})

    def test_rejects_entity_payloads(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE x [<!ENTITY a "aaaa">]>'
            "<testsuites>&a;</testsuites>",
            '<!DOCTYPE testsuites SYSTEM "file:///etc/passwd"><testsuites/>',
            "<testsuites><!ENTITY a 'x'></testsuites>",
            "<!doctype testsuites><testsuites/>",
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaises(JUnitFlakinessError):
                    parse_junit_run(payload)

    def test_rejects_malformed_documents(self) -> None:
        for payload in ["<testsuites>", "<html/>", _report(_case("t", PASSED, "abc"))]:
            with self.subTest(payload=payload):
                with self.assertRaises(JUnitFlakinessError):
                    parse_junit_run(payload)


class ClassificationTests(unittest.TestCase):
    def setUp(self) -> None:
        runs = [
            _report(
                _case("steady", PASSED, "1"),
                _case("broken", FAILED),
                _case("flip", PASSED),
                _case("regress", PASSED),
                _case("fixed", FAILED),
                _case("skippy", PASSED, "2"),
                _case("never", SKIPPED),
            ),
            _report(
                _case("steady", PASSED, "3"),
                _case("broken", FAILED),
                _case("flip", FAILED),
                _case("regress", PASSED),
                _case("fixed", PASSED),
                _case("skippy", SKIPPED),
                _case("never", SKIPPED),
            ),
            _report(
                _case("steady", PASSED, "2"),
                _case("broken", FAILED),
                _case("flip", PASSED),
                _case("regress", FAILED),
                _case("fixed", PASSED),
                _case("skippy", FAILED, "4"),
            ),
        ]
        self.report = analyze_junit_runs(runs)
        self.tests = _by_id(self.report)

    def test_multi_run_transitions(self) -> None:
        expected = {
            "pkg.steady": (STABLE_PASS, 0),
            "pkg.broken": (STABLE_FAIL, 0),
            "pkg.flip": (FLAKY, 2),
            "pkg.regress": (NEWLY_REGRESSED, 1),
            "pkg.fixed": (FLAKY, 1),
            "pkg.skippy": (NEWLY_REGRESSED, 1),
        }
        actual = {
            name: (test.classification, test.transitions)
            for name, test in self.tests.items()
        }
        self.assertEqual(actual, expected)

    def test_exact_pass_rates_and_p95(self) -> None:
        self.assertEqual(self.tests["pkg.flip"].pass_rate, Fraction(2, 3))
        self.assertEqual(self.tests["pkg.broken"].pass_rate, Fraction(0))
        self.assertEqual(self.tests["pkg.steady"].pass_rate, Fraction(1))
        self.assertEqual(self.tests["pkg.steady"].duration_p95, 3.0)

    def test_skipped_outcomes_are_excluded(self) -> None:
        skippy = self.tests["pkg.skippy"]
        self.assertEqual(skippy.history, (PASSED, SKIPPED, FAILED))
        self.assertEqual((skippy.passed, skippy.failed, skippy.skipped), (1, 1, 1))
        self.assertEqual(skippy.pass_rate, Fraction(1, 2))
        self.assertEqual(skippy.duration_p95, 4.0)
        self.assertEqual(self.report.never_executed, ("pkg.never",))
        self.assertNotIn("pkg.never", self.tests)

    def test_absent_runs_are_ignored(self) -> None:
        report = analyze_junit_runs(
            [_report(_case("t", PASSED)), _report(), _report(_case("t", PASSED))]
        )
        (test,) = report.tests
        self.assertEqual(test.history, (PASSED, None, PASSED))
        self.assertEqual(test.classification, STABLE_PASS)

    def test_ranking_by_flakiness_then_failures(self) -> None:
        self.assertEqual(
            [test.identifier for test in self.report.tests],
            [
                "pkg.flip",
                "pkg.fixed",
                "pkg.regress",
                "pkg.skippy",
                "pkg.broken",
                "pkg.steady",
            ],
        )

    def test_nearest_rank_p95_over_twenty_runs(self) -> None:
        runs = [_report(_case("t", PASSED, str(i))) for i in range(1, 21)]
        (test,) = analyze_junit_runs(runs).tests
        self.assertEqual(test.duration_p95, 19.0)

    def test_empty_suites_produce_empty_report(self) -> None:
        report = analyze_junit_runs(["<testsuites/>", "<testsuite name='s'/>"])
        self.assertEqual((report.run_count, report.tests), (2, ()))
        self.assertEqual(json.loads(render_json(report))["tests"], [])
        self.assertIn("_no executed tests_", render_markdown(report))


class RenderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.report = analyze_junit_runs(
            [
                _report(_case("a|b", PASSED), _case("z", FAILED)),
                _report(_case("a|b", FAILED), _case("z", FAILED)),
            ]
        )

    def test_json_is_sorted_and_deterministic(self) -> None:
        text = render_json(self.report)
        self.assertEqual(text, render_json(self.report))
        payload = json.loads(text)
        self.assertEqual(list(payload), sorted(payload))
        self.assertEqual(
            payload["tests"][0],
            {
                "classification": NEWLY_REGRESSED,
                "duration_p95": 0.1,
                "failed": 1,
                "history": "PF",
                "identifier": "pkg.a|b",
                "pass_rate": "1/2",
                "passed": 1,
                "skipped": 0,
                "transitions": 1,
            },
        )
        self.assertEqual(payload["tests"][1]["identifier"], "pkg.z")

    def test_markdown_table(self) -> None:
        lines = render_markdown(self.report).splitlines()
        self.assertEqual(lines[0], "## Flaky test triage (2 runs)")
        self.assertEqual(
            lines[4],
            "| 1 | pkg.a\\|b | newly_regressed | `PF` | 1 | 1 | 1/2 (50.00%) | 0.100 |",
        )
        self.assertEqual(
            lines[5],
            "| 2 | pkg.z | stable_fail | `FF` | 0 | 2 | 0/1 (0.00%) | 0.100 |",
        )


if __name__ == "__main__":
    unittest.main()
