import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d27o9b_170 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    NOT_RUN,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    JUnitXmlError,
    TestResult,
    aggregate_runs,
    analyze_junit_runs,
    parse_junit_xml,
    render_json,
    render_markdown,
)


def _report(**cases: str) -> str:
    """Build a JUnit XML run; each kwarg maps a test name to 'P', 'F', 'E' or 'S'."""
    bodies = {"P": "", "F": "<failure/>", "E": "<error/>", "S": "<skipped/>"}
    testcases = "".join(
        f'<testcase classname="m" name="{name}" time="1.0">{bodies[code]}</testcase>'
        for name, code in cases.items()
    )
    return f"<testsuites><testsuite name='s'>{testcases}</testsuite></testsuites>"


class ParseJUnitXmlTest(unittest.TestCase):
    def test_parses_statuses_durations_and_namespaces(self) -> None:
        xml = (
            '<?xml version="1.0"?>'
            '<testsuites xmlns="urn:x"><testsuite name="a">'
            '<testcase classname="pkg.A" name="ok" time="0.5"/>'
            '<testcase classname="pkg.A" name="bad"><failure message="x"/></testcase>'
            '<testcase name="err" time="2"><error/></testcase>'
            '<testcase classname="pkg.A" name="skip"><skipped/></testcase>'
            "</testsuite></testsuites>"
        )
        self.assertEqual(
            parse_junit_xml(xml),
            (
                TestResult("pkg.A.ok", PASSED, 0.5),
                TestResult("pkg.A.bad", FAILED, None),
                TestResult("err", FAILED, 2.0),
                TestResult("pkg.A.skip", SKIPPED, None),
            ),
        )

    def test_single_testsuite_root_is_accepted(self) -> None:
        xml = '<testsuite name="s"><testcase name="t"/></testsuite>'
        self.assertEqual(parse_junit_xml(xml), (TestResult("t", PASSED, None),))

    def test_empty_suites_yield_no_results(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), ())
        self.assertEqual(
            parse_junit_xml('<testsuites><testsuite tests="0"/></testsuites>'), ()
        )

    def test_rejects_doctype_and_entity_payloads(self) -> None:
        payloads = [
            '<!DOCTYPE t [<!ENTITY x "boom">]><testsuites>&x;</testsuites>',
            '<?xml version="1.0"?>\n<!doctype testsuites SYSTEM "file:///etc/passwd">'
            "<testsuites/>",
            '<testsuites><!-- <!ENTITY y "z"> --></testsuites>',
            '<!DOCTYPE a [<!ENTITY a "aaaa"><!ENTITY b "&a;&a;&a;">]><a>&b;</a>',
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaises(JUnitXmlError) as ctx:
                    parse_junit_xml(payload)
                self.assertNotIn("passwd", str(ctx.exception))

    def test_rejects_malformed_and_unexpected_documents(self) -> None:
        payloads = [
            "",
            "<testsuites>",
            "<html/>",
            '<testsuite><testcase time="x"/></testsuite>',
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaises(JUnitXmlError):
                    parse_junit_xml(payload)

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            parse_junit_xml(b"<testsuites/>")  # type: ignore[arg-type]


class AggregateRunsTest(unittest.TestCase):
    def test_multi_run_transitions(self) -> None:
        runs = [
            _report(stable="P", broken="F", flaky="P", regressed="P", recovered="F"),
            _report(stable="P", broken="E", flaky="F", regressed="P", recovered="P"),
            _report(stable="P", broken="F", flaky="P", regressed="F", recovered="P"),
            _report(stable="P", broken="F", flaky="F", regressed="F", recovered="P"),
        ]
        report = analyze_junit_runs(runs)
        by_id = {t.test_id: t for t in report.tests}

        self.assertEqual(by_id["m.stable"].classification, STABLE_PASS)
        self.assertEqual(by_id["m.broken"].classification, STABLE_FAIL)
        self.assertEqual(by_id["m.flaky"].classification, FLAKY)
        self.assertEqual(by_id["m.regressed"].classification, NEWLY_REGRESSED)
        # A fail-then-pass recovery is a mix, not a regression.
        self.assertEqual(by_id["m.recovered"].classification, FLAKY)

        flaky = by_id["m.flaky"]
        self.assertEqual(flaky.pass_rate, Fraction(1, 2))
        self.assertEqual(flaky.flips, 3)
        self.assertEqual(flaky.flakiness, Fraction(1))
        self.assertEqual(by_id["m.regressed"].pass_rate, Fraction(1, 2))
        self.assertEqual(by_id["m.recovered"].pass_rate, Fraction(3, 4))

        self.assertEqual(
            [t.test_id for t in report.tests],
            ["m.flaky", "m.regressed", "m.recovered", "m.broken", "m.stable"],
        )
        self.assertEqual(
            report.counts(),
            {FLAKY: 2, NEWLY_REGRESSED: 1, STABLE_FAIL: 1, STABLE_PASS: 1, NOT_RUN: 0},
        )

    def test_skipped_runs_are_excluded_from_rates(self) -> None:
        runs = [_report(t="P", s="S"), _report(t="S", s="S"), _report(t="F", s="S")]
        by_id = {t.test_id: t for t in analyze_junit_runs(runs).tests}

        t = by_id["m.t"]
        self.assertEqual(t.outcomes, (PASSED, SKIPPED, FAILED))
        self.assertEqual((t.passes, t.failures, t.skips), (1, 1, 1))
        self.assertEqual(t.classification, NEWLY_REGRESSED)
        self.assertEqual(t.pass_rate, Fraction(1, 2))

        s = by_id["m.s"]
        self.assertEqual(s.classification, NOT_RUN)
        self.assertIsNone(s.pass_rate)
        self.assertIsNone(s.duration_p95)

    def test_missing_runs_and_empty_suites(self) -> None:
        report = analyze_junit_runs(["<testsuites/>", _report(t="P"), "<testsuites/>"])
        self.assertEqual(report.run_count, 3)
        (test,) = report.tests
        self.assertEqual(test.outcomes, (None, PASSED, None))
        self.assertEqual(test.classification, STABLE_PASS)

        empty = analyze_junit_runs(["<testsuites/>"])
        self.assertEqual(empty.tests, ())
        self.assertEqual(json.loads(render_json(empty))["tests"], [])
        self.assertIn("_no tests_", render_markdown(empty))

    def test_duration_p95_nearest_rank(self) -> None:
        runs = [[TestResult("t", PASSED, float(i))] for i in range(1, 21)]
        runs.append([TestResult("t", SKIPPED, 999.0)])
        (test,) = aggregate_runs(runs).tests
        self.assertEqual(test.duration_p95, 19.0)

    def test_duplicate_cases_in_one_run_take_worst_status(self) -> None:
        run = [TestResult("t", PASSED, 1.0), TestResult("t", FAILED, 3.0)]
        (test,) = aggregate_runs([run]).tests
        self.assertEqual(test.outcomes, (FAILED,))
        self.assertEqual(test.duration_p95, 3.0)


class RenderTest(unittest.TestCase):
    def setUp(self) -> None:
        self.runs = [
            _report(b="P", a="F", c="P"),
            _report(c="F", a="F", b="F"),
            _report(a="F", b="P", c="F"),
        ]

    def test_json_is_deterministic_and_ranked(self) -> None:
        report = analyze_junit_runs(self.runs)
        text = render_json(report)
        self.assertEqual(text, render_json(analyze_junit_runs(self.runs)))
        data = json.loads(text)
        self.assertEqual(text, json.dumps(data, indent=2, sort_keys=True) + "\n")
        self.assertEqual(
            [(t["rank"], t["test_id"], t["classification"]) for t in data["tests"]],
            [(1, "m.b", FLAKY), (2, "m.c", NEWLY_REGRESSED), (3, "m.a", STABLE_FAIL)],
        )
        self.assertEqual(data["tests"][0]["pass_rate"], 0.6667)
        self.assertEqual(data["tests"][0]["outcomes"], [PASSED, FAILED, PASSED])
        self.assertEqual(data["tests"][0]["duration_p95"], 1.0)

    def test_markdown_table(self) -> None:
        markdown = render_markdown(analyze_junit_runs(self.runs))
        lines = markdown.splitlines()
        self.assertEqual(lines[0], "# Flaky test triage (3 runs)")
        self.assertEqual(
            lines[4], "| 1 | m.b | flaky | 0.6667 | 1 | 1.0000 | 1.000 | `PFP` |"
        )
        self.assertEqual(
            lines[5],
            "| 2 | m.c | newly_regressed | 0.3333 | 2 | 0.5000 | 1.000 | `PFF` |",
        )
        self.assertEqual(
            lines[6], "| 3 | m.a | stable_fail | 0.0000 | 3 | 0.0000 | 1.000 | `FFF` |"
        )

    def test_markdown_escapes_pipes(self) -> None:
        report = aggregate_runs([[TestResult("a|b", PASSED, None)]])
        self.assertIn("| a\\|b |", render_markdown(report))


if __name__ == "__main__":
    unittest.main()
