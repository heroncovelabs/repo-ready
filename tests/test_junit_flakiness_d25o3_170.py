import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d25o3_170 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    analyze_junit_runs,
    parse_junit_run,
    report_to_json,
    report_to_markdown,
)


def junit(**cases: str) -> str:
    """Build a report; each keyword maps a test name to P, F, E or S."""
    bodies = {
        "P": "",
        "F": '<failure message="assert">token=hunter2</failure>',
        "E": "<error>boom</error>",
        "S": "<skipped/>",
    }
    testcases = "".join(
        f'<testcase classname="pkg" name="{name}" time="1.5">{bodies[code]}</testcase>'
        for name, code in cases.items()
    )
    return f'<?xml version="1.0"?><testsuites><testsuite name="unit">{testcases}</testsuite></testsuites>'


def by_id(report):
    return {test.identifier: test for test in report.tests}


class ParseJunitRunTest(unittest.TestCase):
    def test_statuses_and_durations(self) -> None:
        results = parse_junit_run(junit(ok="P", bad="F", err="E", skip="S"))
        self.assertEqual(
            {key: value.status for key, value in results.items()},
            {"pkg.ok": PASSED, "pkg.bad": FAILED, "pkg.err": FAILED, "pkg.skip": SKIPPED},
        )
        self.assertEqual(results["pkg.ok"].duration, 1.5)

    def test_bare_testsuite_root_and_namespaces(self) -> None:
        xml = '<testsuite xmlns="urn:x"><testcase name="t"><skipped/></testcase></testsuite>'
        self.assertEqual(parse_junit_run(xml)["t"].status, SKIPPED)

    def test_repeated_case_keeps_worst_status_and_sums_time(self) -> None:
        xml = (
            "<testsuite>"
            '<testcase classname="c" name="t" time="1"><failure/></testcase>'
            '<testcase classname="c" name="t" time="2"/>'
            "</testsuite>"
        )
        case = parse_junit_run(xml)["c.t"]
        self.assertEqual((case.status, case.duration), (FAILED, 3.0))

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_run("<testsuites/>"), {})
        self.assertEqual(parse_junit_run('<testsuite tests="0"></testsuite>'), {})

    def test_rejects_entity_and_doctype_payloads(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE t [<!ENTITY a "aaaa">]><testsuites>&a;</testsuites>',
            '<!DOCTYPE testsuites SYSTEM "file:///etc/passwd"><testsuites/>',
            '<!doctype testsuites><testsuites/>',
            "<testsuites><![CDATA[<!ENTITY x 'y'>]]></testsuites>",
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaisesRegex(ValueError, "DOCTYPE or ENTITY"):
                    parse_junit_run(payload)

    def test_rejects_malformed_input_without_echoing_content(self) -> None:
        for payload in ["", "<testsuites><testcase name='hunter2'>", "<html/>"]:
            with self.subTest(payload=payload):
                with self.assertRaises(ValueError) as ctx:
                    parse_junit_run(payload)
                self.assertNotIn("hunter2", str(ctx.exception))

    def test_rejects_invalid_time(self) -> None:
        for time in ["abc", "-1", "nan", "inf"]:
            with self.subTest(time=time):
                with self.assertRaises(ValueError):
                    parse_junit_run(f'<testsuite><testcase name="t" time="{time}"/></testsuite>')

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            parse_junit_run(b"<testsuites/>")  # type: ignore[arg-type]


class ClassifyRunsTest(unittest.TestCase):
    def setUp(self) -> None:
        self.report = analyze_junit_runs(
            [
                junit(steady="P", broken="F", regress="P", flip="P", fixed="F", skip="S"),
                junit(steady="P", broken="E", regress="P", flip="F", fixed="P", skip="S"),
                junit(steady="P", broken="F", regress="F", flip="P", fixed="P", skip="S"),
                junit(steady="S", broken="F", regress="F", flip="F", fixed="P"),
            ]
        )
        self.tests = by_id(self.report)

    def test_multi_run_transitions(self) -> None:
        classifications = {key: test.classification for key, test in self.tests.items()}
        self.assertEqual(
            classifications,
            {
                "pkg.steady": STABLE_PASS,
                "pkg.broken": STABLE_FAIL,
                "pkg.regress": NEWLY_REGRESSED,
                "pkg.flip": FLAKY,
                "pkg.fixed": FLAKY,
            },
        )

    def test_exact_pass_rates_and_flakiness(self) -> None:
        self.assertEqual(self.tests["pkg.flip"].pass_rate, Fraction(1, 2))
        self.assertEqual(self.tests["pkg.flip"].flakiness, Fraction(1))
        self.assertEqual(self.tests["pkg.regress"].flakiness, Fraction(1, 3))
        self.assertEqual(self.tests["pkg.fixed"].pass_rate, Fraction(3, 4))
        self.assertEqual(self.tests["pkg.broken"].pass_rate, Fraction(0))

    def test_skipped_runs_carry_no_signal(self) -> None:
        steady = self.tests["pkg.steady"]
        self.assertEqual((steady.passed, steady.skipped), (3, 1))
        self.assertEqual(steady.pass_rate, Fraction(1))
        self.assertEqual(steady.history, (PASSED, PASSED, PASSED, SKIPPED))
        self.assertEqual(self.report.unexecuted, ("pkg.skip",))
        self.assertNotIn("pkg.skip", self.tests)

    def test_absent_runs_and_regression_after_skip(self) -> None:
        report = analyze_junit_runs([junit(t="P"), junit(), junit(t="S"), junit(t="F")])
        test = report.tests[0]
        self.assertEqual(test.history, (PASSED, "absent", SKIPPED, FAILED))
        self.assertEqual(test.classification, NEWLY_REGRESSED)

    def test_ranking_by_flakiness_then_failures(self) -> None:
        ranked = [test.identifier for test in self.report.tests]
        self.assertEqual(
            ranked,
            ["pkg.flip", "pkg.regress", "pkg.fixed", "pkg.broken", "pkg.steady"],
        )

    def test_duration_p95_nearest_rank(self) -> None:
        runs = [
            f'<testsuite><testcase name="t" time="{seconds}"/></testsuite>'
            for seconds in range(20, 0, -1)
        ]
        self.assertEqual(analyze_junit_runs(runs).tests[0].duration_p95, 19.0)
        single = analyze_junit_runs(['<testsuite><testcase name="t" time="0.25"/></testsuite>'])
        self.assertEqual(single.tests[0].duration_p95, 0.25)

    def test_no_runs_and_empty_suites(self) -> None:
        for runs in ([], ["<testsuites/>", "<testsuite/>"]):
            with self.subTest(runs=runs):
                report = analyze_junit_runs(runs)
                self.assertEqual((report.tests, report.unexecuted), ((), ()))
                self.assertEqual(json.loads(report_to_json(report))["tests"], [])


class RenderTest(unittest.TestCase):
    def setUp(self) -> None:
        self.runs = [junit(a="P", b="F"), junit(a="F", b="F"), junit(a="P", b="F")]

    def test_json_is_deterministic_and_sorted(self) -> None:
        first = report_to_json(analyze_junit_runs(self.runs))
        self.assertEqual(first, report_to_json(analyze_junit_runs(self.runs)))
        payload = json.loads(first)
        self.assertEqual(payload["run_count"], 3)
        self.assertEqual(
            payload["tests"][0],
            {
                "classification": FLAKY,
                "duration_p95": 1.5,
                "failed": 1,
                "flakiness": "1/1",
                "history": [PASSED, FAILED, PASSED],
                "identifier": "pkg.a",
                "pass_rate": "2/3",
                "passed": 2,
                "skipped": 0,
            },
        )
        self.assertEqual(payload["tests"][1]["identifier"], "pkg.b")
        self.assertEqual(first, json.dumps(payload, indent=2, sort_keys=True) + "\n")

    def test_markdown_table(self) -> None:
        markdown = report_to_markdown(analyze_junit_runs(self.runs + [junit(c="S")]))
        lines = markdown.splitlines()
        self.assertEqual(lines[0], "# Flaky test triage (4 runs)")
        self.assertEqual(
            lines[4], "| 1 | pkg.a | flaky | 2/3 (66.7%) | 1/1 | 1 | 1.500 | P F P - |"
        )
        self.assertEqual(
            lines[5], "| 2 | pkg.b | stable_fail | 0/1 (0.0%) | 0/1 | 3 | 1.500 | F F F - |"
        )
        self.assertEqual(lines[-1], "Never executed: pkg.c")

    def test_markdown_escapes_pipes(self) -> None:
        report = analyze_junit_runs(['<testsuite><testcase name="a|b"/></testsuite>'])
        self.assertIn("| a\\|b |", report_to_markdown(report))


if __name__ == "__main__":
    unittest.main()
