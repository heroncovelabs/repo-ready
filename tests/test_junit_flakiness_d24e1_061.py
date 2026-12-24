import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d24e1_061 import (
    FAILED,
    FLAKY,
    MISSING,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    CaseResult,
    aggregate_runs,
    classify_junit_runs,
    parse_junit_run,
    render_json,
    render_markdown,
)


def _report(*cases: str) -> str:
    """Build a JUnit report from ``name:status[:time]`` specs."""
    body = []
    for spec in cases:
        name, status, *time = spec.split(":")
        time_attr = f' time="{time[0]}"' if time else ""
        child = {"pass": "", "fail": "<failure/>", "skip": "<skipped/>"}[status]
        body.append(f'<testcase classname="pkg" name="{name}"{time_attr}>{child}</testcase>')
    return f'<testsuites><testsuite name="s">{"".join(body)}</testsuite></testsuites>'


class TestParseJunitRun(unittest.TestCase):
    def test_parses_statuses_durations_and_namespaces(self) -> None:
        xml = (
            '<?xml version="1.0"?>'
            '<testsuite xmlns="urn:x">'
            '<testcase classname="a" name="ok" time="0.5"/>'
            '<testcase classname="a" name="bad"><error/></testcase>'
            '<testcase name="skip"><skipped/></testcase>'
            "</testsuite>"
        )
        self.assertEqual(
            parse_junit_run(xml),
            (
                CaseResult("a.ok", PASSED, 0.5),
                CaseResult("a.bad", FAILED, 0.0),
                CaseResult("skip", SKIPPED, 0.0),
            ),
        )

    def test_empty_suites_yield_no_cases(self) -> None:
        self.assertEqual(parse_junit_run("<testsuites/>"), ())
        self.assertEqual(parse_junit_run('<testsuite tests="0"></testsuite>'), ())

    def test_rejects_doctype_and_entity_payloads(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE t [<!ENTITY x "boom">]>'
            "<testsuites>&x;</testsuites>",
            '<!doctype testsuites SYSTEM "file:///etc/passwd"><testsuites/>',
            '<testsuites><!ENTITY x "y"></testsuites>',
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaisesRegex(ValueError, "DOCTYPE or ENTITY"):
                    parse_junit_run(payload)

    def test_rejects_invalid_input(self) -> None:
        for bad in ["", "   ", "<testsuites>", "<html/>"]:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    parse_junit_run(bad)
        with self.assertRaisesRegex(ValueError, "invalid time"):
            parse_junit_run('<testsuite><testcase name="t" time="-1"/></testsuite>')
        with self.assertRaises(TypeError):
            parse_junit_run(b"<testsuites/>")  # type: ignore[arg-type]


class TestAggregateRuns(unittest.TestCase):
    def test_multi_run_transitions(self) -> None:
        report = classify_junit_runs(
            [
                _report("steady:pass", "broken:fail", "regress:pass", "flip:pass"),
                _report("steady:pass", "broken:fail", "regress:pass", "flip:fail"),
                _report("steady:pass", "broken:fail", "regress:fail", "flip:pass"),
                _report("steady:pass", "broken:fail", "regress:fail", "flip:fail"),
            ]
        )
        by_name = {test.identifier: test for test in report.tests}
        self.assertEqual(by_name["pkg.steady"].classification, STABLE_PASS)
        self.assertEqual(by_name["pkg.broken"].classification, STABLE_FAIL)
        self.assertEqual(by_name["pkg.regress"].classification, NEWLY_REGRESSED)
        self.assertEqual(by_name["pkg.flip"].classification, FLAKY)

        flip = by_name["pkg.flip"]
        self.assertEqual(flip.pass_rate, Fraction(1, 2))
        self.assertEqual(flip.flakiness, Fraction(1))
        self.assertEqual(by_name["pkg.regress"].flakiness, Fraction(1, 3))
        self.assertEqual(
            [test.identifier for test in report.tests],
            ["pkg.flip", "pkg.regress", "pkg.broken", "pkg.steady"],
        )

    def test_recovery_after_failure_is_flaky(self) -> None:
        report = classify_junit_runs([_report("t:fail"), _report("t:pass")])
        self.assertEqual(report.tests[0].classification, FLAKY)

    def test_skipped_and_missing_runs_do_not_count(self) -> None:
        report = classify_junit_runs(
            [
                _report("t:pass", "never:skip"),
                _report("t:skip", "never:skip"),
                _report("never:skip"),
                _report("t:fail"),
            ]
        )
        self.assertEqual(report.skipped_only, ("pkg.never",))
        (test,) = report.tests
        self.assertEqual(test.classification, NEWLY_REGRESSED)
        self.assertEqual((test.passed, test.failed, test.skipped), (1, 1, 1))
        self.assertEqual(test.pass_rate, Fraction(1, 2))
        self.assertEqual(test.history, (PASSED, SKIPPED, MISSING, FAILED))

    def test_duration_p95_nearest_rank(self) -> None:
        runs = [_report(f"t:pass:{seconds}") for seconds in range(1, 21)]
        runs.append(_report("t:skip:999"))
        (test,) = classify_junit_runs(runs).tests
        self.assertEqual(test.duration_p95, 19.0)

    def test_repeated_case_in_run_takes_worst_status(self) -> None:
        run = [CaseResult("t", PASSED, 1.0), CaseResult("t", FAILED, 2.0)]
        (test,) = aggregate_runs([run]).tests
        self.assertEqual(test.classification, STABLE_FAIL)
        self.assertEqual(test.duration_p95, 3.0)

    def test_empty_runs(self) -> None:
        report = classify_junit_runs(["<testsuites/>", "<testsuite/>"])
        self.assertEqual((report.run_count, report.tests, report.skipped_only), (2, (), ()))
        self.assertEqual(aggregate_runs([]).run_count, 0)


class TestRendering(unittest.TestCase):
    def setUp(self) -> None:
        self.report = classify_junit_runs(
            [
                _report("a|b:pass:0.25", "z:pass", "s:skip"),
                _report("a|b:fail:0.5", "z:pass"),
            ]
        )

    def test_json_is_deterministic_and_ranked(self) -> None:
        text = render_json(self.report)
        self.assertEqual(text, render_json(self.report))
        payload = json.loads(text)
        self.assertEqual(payload["run_count"], 2)
        self.assertEqual(payload["skipped_only"], ["pkg.s"])
        first = payload["tests"][0]
        self.assertEqual(first["identifier"], "pkg.a|b")
        self.assertEqual(first["rank"], 1)
        self.assertEqual(first["pass_rate"], "1/2")
        self.assertEqual(first["duration_p95"], 0.5)
        self.assertEqual(first["history"], [PASSED, FAILED])
        self.assertEqual(text, json.dumps(payload, indent=2, sort_keys=True) + "\n")

    def test_markdown_table(self) -> None:
        self.assertEqual(
            render_markdown(self.report),
            "## Flaky test triage (2 runs)\n"
            "\n"
            "| Rank | Test | Classification | Pass rate | Failures | Flakiness "
            "| p95 (s) | History |\n"
            "| ---: | --- | --- | ---: | ---: | ---: | ---: | --- |\n"
            "| 1 | pkg.a\\|b | newly_regressed | 1/2 | 1 | 1/1 | 0.500 | `PF` |\n"
            "| 2 | pkg.z | stable_pass | 1/1 | 0 | 0/1 | 0.000 | `PP` |\n"
            "\n"
            "Skipped in every run:\n"
            "\n"
            "- pkg.s\n",
        )


if __name__ == "__main__":
    unittest.main()
