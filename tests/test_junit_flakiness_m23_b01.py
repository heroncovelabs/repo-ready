import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_m23_b01 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    JUnitXMLError,
    TestResult,
    classify_junit_runs,
    classify_runs,
    parse_junit_xml,
    render_json,
    render_markdown,
)


def junit(*cases: str) -> str:
    body = "\n".join(cases)
    return (
        '<?xml version="1.0"?>\n'
        f'<testsuites><testsuite name="unit">{body}</testsuite></testsuites>'
    )


def ok(name: str, time: str = "0.1") -> str:
    return f'<testcase classname="pkg" name="{name}" time="{time}"/>'


def fail(name: str, time: str = "0.1") -> str:
    return (
        f'<testcase classname="pkg" name="{name}" time="{time}">'
        '<failure message="x"/></testcase>'
    )


def skip(name: str) -> str:
    return f'<testcase classname="pkg" name="{name}"><skipped/></testcase>'


class ParseTests(unittest.TestCase):
    def test_parses_outcomes_and_durations(self) -> None:
        text = junit(
            ok("a", "0.25"),
            fail("b"),
            '<testcase classname="pkg" name="c"><error type="E"/></testcase>',
            skip("d"),
        )
        self.assertEqual(
            parse_junit_xml(text),
            [
                TestResult("pkg::a", PASSED, 0.25),
                TestResult("pkg::b", FAILED, 0.1),
                TestResult("pkg::c", FAILED, 0.0),
                TestResult("pkg::d", SKIPPED, 0.0),
            ],
        )

    def test_accepts_bare_testsuite_root(self) -> None:
        text = '<testsuite name="s"><testcase name="t" time="1"/></testsuite>'
        self.assertEqual(parse_junit_xml(text), [TestResult("t", PASSED, 1.0)])

    def test_empty_suite_yields_no_results(self) -> None:
        self.assertEqual(parse_junit_xml(junit()), [])
        self.assertEqual(parse_junit_xml("<testsuites/>"), [])

    def test_rejects_entity_payload(self) -> None:
        payload = (
            '<?xml version="1.0"?>\n'
            '<!DOCTYPE lolz [<!ENTITY lol "lol"><!ENTITY lol2 "&lol;&lol;">]>\n'
            '<testsuites><testsuite><testcase name="&lol2;"/></testsuite></testsuites>'
        )
        with self.assertRaisesRegex(JUnitXMLError, "DOCTYPE and ENTITY"):
            parse_junit_xml(payload)

    def test_rejects_lowercase_doctype(self) -> None:
        with self.assertRaises(JUnitXMLError):
            parse_junit_xml('<!doctype testsuites SYSTEM "file:///etc/passwd"><testsuites/>')

    def test_rejects_malformed_xml_and_wrong_root(self) -> None:
        with self.assertRaises(JUnitXMLError):
            parse_junit_xml("<testsuites><testsuite>")
        with self.assertRaises(JUnitXMLError):
            parse_junit_xml("<html/>")


class ClassifyTests(unittest.TestCase):
    def test_multi_run_transitions(self) -> None:
        runs = [
            junit(ok("stable"), fail("broken"), ok("regressed"), ok("flaky"), fail("recovered")),
            junit(ok("stable"), fail("broken"), ok("regressed"), fail("flaky"), fail("recovered")),
            junit(ok("stable"), fail("broken"), fail("regressed"), ok("flaky"), ok("recovered")),
            junit(ok("stable"), fail("broken"), fail("regressed"), fail("flaky"), ok("recovered")),
        ]
        report = classify_junit_runs(runs)
        by_id = {test.test_id: test for test in report.tests}

        self.assertEqual(report.run_count, 4)
        self.assertEqual(by_id["pkg::stable"].status, STABLE_PASS)
        self.assertEqual(by_id["pkg::broken"].status, STABLE_FAIL)
        self.assertEqual(by_id["pkg::regressed"].status, NEWLY_REGRESSED)
        self.assertEqual(by_id["pkg::flaky"].status, FLAKY)
        self.assertEqual(by_id["pkg::recovered"].status, FLAKY)
        self.assertEqual(by_id["pkg::flaky"].flips, 3)
        self.assertEqual(by_id["pkg::regressed"].pass_rate, Fraction(1, 2))
        self.assertEqual(by_id["pkg::broken"].pass_rate, Fraction(0))
        self.assertEqual(
            [test.test_id for test in report.tests],
            ["pkg::flaky", "pkg::recovered", "pkg::regressed", "pkg::broken", "pkg::stable"],
        )

    def test_regression_must_persist_to_latest_run(self) -> None:
        report = classify_junit_runs([junit(ok("t")), junit(fail("t")), junit(ok("t"))])
        self.assertEqual(report.tests[0].status, FLAKY)

    def test_skipped_runs_are_excluded(self) -> None:
        runs = [
            junit(ok("t"), skip("never")),
            junit(skip("t"), skip("never")),
            junit(fail("t")),
        ]
        report = classify_junit_runs(runs)
        (test,) = report.tests
        self.assertEqual(test.status, NEWLY_REGRESSED)
        self.assertEqual(test.runs, 2)
        self.assertEqual(test.pass_rate, Fraction(1, 2))
        self.assertEqual(report.skipped_only, ("pkg::never",))

    def test_duplicate_case_in_run_uses_worst_outcome(self) -> None:
        report = classify_junit_runs([junit(ok("t", "1"), fail("t", "2"))])
        self.assertEqual(report.tests[0].outcomes, (FAILED,))
        self.assertEqual(report.tests[0].duration_p95, 2.0)

    def test_duration_p95_nearest_rank(self) -> None:
        runs = [[TestResult("t", PASSED, float(seconds))] for seconds in range(1, 21)]
        self.assertEqual(classify_runs(runs).tests[0].duration_p95, 19.0)
        runs = [[TestResult("t", PASSED, seconds)] for seconds in (3.0, 1.0, 2.0)]
        self.assertEqual(classify_runs(runs).tests[0].duration_p95, 3.0)

    def test_empty_runs(self) -> None:
        report = classify_junit_runs([junit(), "<testsuites/>"])
        self.assertEqual(report.run_count, 2)
        self.assertEqual(report.tests, ())
        self.assertEqual(report.skipped_only, ())


class RenderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.runs = [
            junit(ok("b", "0.5"), ok("a"), fail("c")),
            junit(fail("b", "1.5"), ok("a"), fail("c")),
            junit(ok("b", "1.0"), ok("a"), fail("c"), skip("s")),
        ]

    def test_json_is_deterministic_and_ranked(self) -> None:
        output = render_json(classify_junit_runs(self.runs))
        self.assertEqual(output, render_json(classify_junit_runs(list(self.runs))))
        data = json.loads(output)
        self.assertEqual(list(data), sorted(data))
        self.assertEqual([t["test_id"] for t in data["tests"]], ["pkg::b", "pkg::c", "pkg::a"])
        first = data["tests"][0]
        self.assertEqual(first["rank"], 1)
        self.assertEqual(first["status"], FLAKY)
        self.assertEqual(first["pass_rate"], "2/3")
        self.assertEqual(first["duration_p95"], 1.5)
        self.assertEqual(first["outcomes"], [PASSED, FAILED, PASSED])
        self.assertEqual(
            data["status_counts"],
            {FLAKY: 1, NEWLY_REGRESSED: 0, STABLE_FAIL: 1, STABLE_PASS: 1},
        )
        self.assertEqual(data["skipped_only"], ["pkg::s"])

    def test_markdown_table(self) -> None:
        output = render_markdown(classify_junit_runs(self.runs))
        lines = output.splitlines()
        self.assertEqual(lines[0], "## Flaky test triage (3 runs)")
        self.assertEqual(lines[4], "| 1 | `pkg::b` | flaky | 2/3 | 1 | 2 | 1.500 |")
        self.assertEqual(lines[5], "| 2 | `pkg::c` | stable_fail | 0/3 | 3 | 0 | 0.100 |")
        self.assertEqual(lines[6], "| 3 | `pkg::a` | stable_pass | 3/3 | 0 | 0 | 0.100 |")
        self.assertIn("Skipped in every run: `pkg::s`", output)

    def test_markdown_escapes_pipes_and_handles_empty(self) -> None:
        report = classify_runs([[TestResult("a|b", PASSED, 0.0)]])
        self.assertIn("`a\\|b`", render_markdown(report))
        self.assertIn("_no executed tests_", render_markdown(classify_runs([])))


if __name__ == "__main__":
    unittest.main()
