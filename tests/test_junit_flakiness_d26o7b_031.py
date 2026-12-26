import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d26o7b_031 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    JUnitParseError,
    TestCaseResult,
    aggregate_runs,
    analyze_junit_runs,
    duration_p95,
    parse_junit_xml,
    render_json,
    render_markdown,
)


def run_xml(**cases: tuple[str, float]) -> str:
    """Build a JUnit document where each kwarg is ``name=(outcome, seconds)``."""
    body = []
    for name, (outcome, seconds) in cases.items():
        child = {PASSED: "", FAILED: "<failure message='boom'/>", SKIPPED: "<skipped/>"}[outcome]
        body.append(f'<testcase classname="pkg.mod" name="{name}" time="{seconds}">{child}</testcase>')
    return f'<testsuites><testsuite name="s">{"".join(body)}</testsuite></testsuites>'


class TestParseJUnitXml(unittest.TestCase):
    def test_parses_outcomes_and_durations(self) -> None:
        xml = """<testsuites>
          <testsuite name="a">
            <testcase classname="pkg.A" name="test_ok" time="0.5"/>
            <testcase classname="pkg.A" name="test_fail" time="1.25"><failure/></testcase>
            <testcase classname="pkg.A" name="test_err" time="2"><error/></testcase>
            <testcase classname="pkg.A" name="test_skip"><skipped/></testcase>
          </testsuite>
        </testsuites>"""
        self.assertEqual(
            parse_junit_xml(xml),
            [
                TestCaseResult("pkg.A::test_err", FAILED, 2.0),
                TestCaseResult("pkg.A::test_fail", FAILED, 1.25),
                TestCaseResult("pkg.A::test_ok", PASSED, 0.5),
                TestCaseResult("pkg.A::test_skip", SKIPPED, 0.0),
            ],
        )

    def test_bare_testsuite_root_and_bytes(self) -> None:
        xml = b'<testsuite name="s"><testcase name="t" time="1"/></testsuite>'
        self.assertEqual(parse_junit_xml(xml), [TestCaseResult("t", PASSED, 1.0)])

    def test_rerun_within_one_run_keeps_worst_outcome(self) -> None:
        xml = """<testsuite>
          <testcase name="t" time="1"><failure/></testcase>
          <testcase name="t" time="2"/>
        </testsuite>"""
        self.assertEqual(parse_junit_xml(xml), [TestCaseResult("t", FAILED, 1.0)])

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), [])
        self.assertEqual(parse_junit_xml('<testsuite name="s" tests="0"></testsuite>'), [])

    def test_rejects_entity_payloads(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE lolz [<!ENTITY lol "lol">]>'
            "<testsuites><testsuite><testcase name='&lol;'/></testsuite></testsuites>",
            '<!DOCTYPE testsuites SYSTEM "file:///etc/passwd"><testsuites/>',
            "<!doctype testsuites><testsuites/>",
            '<testsuites><!ENTITY x "y"></testsuites>',
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaises(JUnitParseError):
                    parse_junit_xml(payload)
                with self.assertRaises(JUnitParseError):
                    parse_junit_xml(payload.encode())
                with self.assertRaises(JUnitParseError):
                    parse_junit_xml(payload.encode("utf-16"))

    def test_rejects_malformed_documents(self) -> None:
        for payload in (
            "<testsuites>",
            "<report/>",
            "<testsuite><testcase/></testsuite>",
            '<testsuite><testcase name="t" time="slow"/></testsuite>',
            '<testsuite><testcase name="t" time="-1"/></testsuite>',
        ):
            with self.subTest(payload=payload):
                with self.assertRaises(JUnitParseError):
                    parse_junit_xml(payload)


class TestAggregateRuns(unittest.TestCase):
    def setUp(self) -> None:
        self.runs = [
            run_xml(stable=(PASSED, 1), broken=(FAILED, 1), regress=(PASSED, 1),
                    flaky=(PASSED, 1), skipper=(SKIPPED, 0), sometimes=(PASSED, 1)),
            run_xml(stable=(PASSED, 2), broken=(FAILED, 2), regress=(PASSED, 2),
                    flaky=(FAILED, 3), skipper=(SKIPPED, 0), sometimes=(SKIPPED, 0)),
            run_xml(stable=(PASSED, 3), broken=(FAILED, 3), regress=(FAILED, 3),
                    flaky=(PASSED, 2), skipper=(SKIPPED, 0), sometimes=(FAILED, 4)),
            run_xml(stable=(PASSED, 4), broken=(FAILED, 4), regress=(FAILED, 9),
                    flaky=(FAILED, 1), skipper=(SKIPPED, 0)),
        ]
        self.report = analyze_junit_runs(self.runs)
        self.by_id = {test.test_id.split("::")[1]: test for test in self.report.tests}

    def test_classifies_multi_run_transitions(self) -> None:
        self.assertEqual(self.by_id["stable"].classification, STABLE_PASS)
        self.assertEqual(self.by_id["broken"].classification, STABLE_FAIL)
        self.assertEqual(self.by_id["regress"].classification, NEWLY_REGRESSED)
        self.assertEqual(self.by_id["flaky"].classification, FLAKY)
        # A skipped run in between does not hide the pass -> fail transition.
        self.assertEqual(self.by_id["sometimes"].classification, NEWLY_REGRESSED)

    def test_recovery_after_failure_is_flaky(self) -> None:
        report = analyze_junit_runs([run_xml(t=(FAILED, 1)), run_xml(t=(PASSED, 1))])
        self.assertEqual(report.tests[0].classification, FLAKY)

    def test_exact_pass_rates_and_p95(self) -> None:
        flaky = self.by_id["flaky"]
        self.assertEqual(flaky.pass_rate, Fraction(1, 2))
        self.assertEqual(flaky.flips, 3)
        self.assertEqual(flaky.flip_rate, Fraction(1))
        self.assertEqual(flaky.duration_p95, 3.0)
        regress = self.by_id["regress"]
        self.assertEqual(regress.pass_rate, Fraction(1, 2))
        self.assertEqual(regress.duration_p95, 9.0)
        self.assertEqual(self.by_id["sometimes"].pass_rate, Fraction(1, 2))

    def test_skipped_tests(self) -> None:
        self.assertEqual(self.report.skipped_only, ("pkg.mod::skipper",))
        self.assertNotIn("skipper", self.by_id)
        sometimes = self.by_id["sometimes"]
        self.assertEqual(sometimes.skips, 1)
        self.assertEqual(sometimes.outcomes, (PASSED, FAILED))

    def test_ranked_by_flakiness_then_failures(self) -> None:
        self.assertEqual(
            [test.test_id.split("::")[1] for test in self.report.tests],
            ["flaky", "sometimes", "regress", "broken", "stable"],
        )

    def test_empty_inputs(self) -> None:
        for report in (aggregate_runs([]), analyze_junit_runs(["<testsuites/>"] * 2)):
            self.assertEqual(report.tests, ())
            self.assertEqual(report.skipped_only, ())
        self.assertIn("No executed tests found.", render_markdown(aggregate_runs([])))

    def test_duration_p95_nearest_rank(self) -> None:
        self.assertEqual(duration_p95([]), 0.0)
        self.assertEqual(duration_p95([5.0]), 5.0)
        self.assertEqual(duration_p95([float(n) for n in range(20, 0, -1)]), 19.0)
        self.assertEqual(duration_p95([float(n) for n in range(1, 22)]), 20.0)


class TestRendering(unittest.TestCase):
    def setUp(self) -> None:
        self.runs = [
            run_xml(a=(PASSED, 1), b=(FAILED, 2)),
            run_xml(a=(FAILED, 1), b=(FAILED, 2)),
        ]

    def test_json_is_deterministic_and_sorted(self) -> None:
        first = render_json(analyze_junit_runs(self.runs))
        second = render_json(analyze_junit_runs(list(self.runs)))
        self.assertEqual(first, second)
        data = json.loads(first)
        self.assertEqual(first, json.dumps(data, indent=2, sort_keys=True) + "\n")
        self.assertEqual(data["run_count"], 2)
        self.assertEqual(
            data["counts"], {FLAKY: 0, NEWLY_REGRESSED: 1, STABLE_FAIL: 1, STABLE_PASS: 0}
        )
        self.assertEqual(data["tests"][0]["test_id"], "pkg.mod::a")
        self.assertEqual(data["tests"][0]["pass_rate"], "1/2")
        self.assertEqual(data["tests"][1]["pass_rate"], "0/1")

    def test_markdown_table(self) -> None:
        markdown = render_markdown(analyze_junit_runs(self.runs))
        self.assertEqual(
            markdown,
            "## Flaky test triage (2 runs)\n"
            "\n"
            "| Rank | Test | Status | Pass rate | Failures | Flips | p95 (s) |\n"
            "| ---: | --- | --- | ---: | ---: | ---: | ---: |\n"
            "| 1 | `pkg.mod::a` | newly_regressed | 1/2 | 1 | 1 | 1.000 |\n"
            "| 2 | `pkg.mod::b` | stable_fail | 0/2 | 2 | 0 | 2.000 |\n",
        )

    def test_markdown_escapes_cells_and_lists_skipped(self) -> None:
        xml = '<testsuite><testcase name="t|x" time="1"/><testcase name="s"><skipped/></testcase></testsuite>'
        markdown = render_markdown(analyze_junit_runs([xml]))
        self.assertIn("`t\\|x`", markdown)
        self.assertIn("Skipped in every run:\n\n- `s`\n", markdown)


if __name__ == "__main__":
    unittest.main()
