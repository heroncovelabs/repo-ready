import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d27o9b_167 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    JunitXmlError,
    TestResult,
    TestSummary,
    analyze_junit_runs,
    classify_runs,
    parse_junit_xml,
    render_json,
    render_markdown,
)


def _report(**outcomes: str) -> str:
    """Build a JUnit report with one testcase per keyword (``name=outcome``)."""
    bodies = {PASSED: "", FAILED: "<failure message='boom'/>", SKIPPED: "<skipped/>"}
    cases = "".join(
        f'<testcase classname="pkg" name="{name}" time="1.0">{bodies[outcome]}</testcase>'
        for name, outcome in outcomes.items()
    )
    return f'<?xml version="1.0"?><testsuites><testsuite name="s">{cases}</testsuite></testsuites>'


class TestParse(unittest.TestCase):
    def test_parses_outcomes_and_durations(self) -> None:
        xml = (
            "<testsuites><testsuite name='a'>"
            "<testcase classname='m' name='ok' time='0.5'/>"
            "<testcase classname='m' name='bad' time='1.25'><failure/></testcase>"
            "<testcase name='err'><error/></testcase>"
            "<testcase classname='m' name='skip'><skipped/></testcase>"
            "</testsuite></testsuites>"
        )
        self.assertEqual(
            parse_junit_xml(xml.encode("utf-8")),
            [
                TestResult("m::ok", PASSED, 0.5),
                TestResult("m::bad", FAILED, 1.25),
                TestResult("err", FAILED, 0.0),
                TestResult("m::skip", SKIPPED, 0.0),
            ],
        )

    def test_single_testsuite_root(self) -> None:
        xml = "<testsuite><testcase classname='m' name='t'/></testsuite>"
        self.assertEqual(parse_junit_xml(xml), [TestResult("m::t", PASSED, 0.0)])

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), [])
        self.assertEqual(parse_junit_xml("<testsuite tests='0'></testsuite>"), [])
        self.assertEqual(analyze_junit_runs(["<testsuites/>", "<testsuites/>"]), [])
        self.assertEqual(json.loads(render_json([])), [])
        self.assertEqual(len(render_markdown([]).splitlines()), 2)

    def test_rejects_entity_payloads(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE lolz [<!ENTITY lol "lol">]>'
            "<testsuites><testsuite name='&lol;'/></testsuites>",
            "<!doctype testsuites><testsuites/>",
            b'<!DOCTYPE x SYSTEM "file:///etc/passwd"><testsuites/>',
            "<testsuites><!ENTITY x 'y'></testsuites>",
        ]
        for payload in payloads:
            with self.subTest(payload=payload), self.assertRaises(JunitXmlError):
                parse_junit_xml(payload)

    def test_rejects_malformed_input(self) -> None:
        payloads = [
            "<testsuites>",
            "<html/>",
            "<testsuite><testcase time='x' name='t'/></testsuite>",
            "<testsuite><testcase/></testsuite>",
            b"\xff\xfe<testsuites/>",
        ]
        for payload in payloads:
            with self.subTest(payload=payload), self.assertRaises(JunitXmlError):
                parse_junit_xml(payload)


class TestClassify(unittest.TestCase):
    def _by_id(self, runs: list[str]) -> dict[str, TestSummary]:
        return {s.test_id: s for s in analyze_junit_runs(runs)}

    def test_multi_run_transitions(self) -> None:
        runs = [
            _report(steady=PASSED, broken=FAILED, regress=PASSED, flip=PASSED, fixed=FAILED),
            _report(steady=PASSED, broken=FAILED, regress=PASSED, flip=FAILED, fixed=FAILED),
            _report(steady=PASSED, broken=FAILED, regress=FAILED, flip=PASSED, fixed=PASSED),
            _report(steady=PASSED, broken=FAILED, regress=FAILED, flip=FAILED, fixed=PASSED),
        ]
        by_id = self._by_id(runs)
        self.assertEqual(by_id["pkg::steady"].classification, STABLE_PASS)
        self.assertEqual(by_id["pkg::broken"].classification, STABLE_FAIL)
        self.assertEqual(by_id["pkg::regress"].classification, NEWLY_REGRESSED)
        self.assertEqual(by_id["pkg::flip"].classification, FLAKY)
        self.assertEqual(by_id["pkg::fixed"].classification, FLAKY)
        self.assertEqual(by_id["pkg::flip"].pass_rate, Fraction(1, 2))
        self.assertEqual(by_id["pkg::flip"].flakiness, Fraction(1))
        self.assertEqual(by_id["pkg::regress"].flakiness, Fraction(1, 3))
        self.assertEqual(by_id["pkg::steady"].pass_rate, Fraction(1))
        self.assertEqual(by_id["pkg::broken"].pass_rate, Fraction(0))

    def test_skipped_runs_do_not_affect_classification(self) -> None:
        runs = [
            _report(t=PASSED, never=SKIPPED),
            _report(t=SKIPPED, never=SKIPPED),
            _report(t=PASSED, never=SKIPPED),
        ]
        by_id = self._by_id(runs)
        self.assertNotIn("pkg::never", by_id)
        summary = by_id["pkg::t"]
        self.assertEqual(summary.classification, STABLE_PASS)
        self.assertEqual((summary.passes, summary.failures, summary.skips), (2, 0, 1))
        self.assertEqual(summary.outcomes, (PASSED, PASSED))

    def test_missing_test_in_a_run_is_ignored(self) -> None:
        by_id = self._by_id([_report(a=PASSED), _report(b=PASSED), _report(a=FAILED)])
        self.assertEqual(by_id["pkg::a"].classification, NEWLY_REGRESSED)
        self.assertEqual(by_id["pkg::b"].classification, STABLE_PASS)

    def test_duration_p95_nearest_rank(self) -> None:
        runs = [[TestResult("t", PASSED, float(i))] for i in range(1, 21)]
        runs.append([TestResult("t", SKIPPED, 999.0)])
        (summary,) = classify_runs(runs)
        self.assertEqual(summary.duration_p95, 19.0)
        (single,) = classify_runs([[TestResult("t", FAILED, 2.5)]])
        self.assertEqual(single.duration_p95, 2.5)
        self.assertEqual(single.flakiness, Fraction(0))


class TestRender(unittest.TestCase):
    RUNS = [
        _report(z_stable=PASSED, broken=FAILED, flip=PASSED, regress=PASSED, a_broken=FAILED),
        _report(z_stable=PASSED, broken=FAILED, flip=FAILED, regress=PASSED, a_broken=FAILED),
        _report(z_stable=PASSED, broken=PASSED, flip=PASSED, regress=FAILED, a_broken=FAILED),
    ]

    def setUp(self) -> None:
        self.summaries = analyze_junit_runs(self.RUNS)

    def test_ranked_by_flakiness_then_failures_then_id(self) -> None:
        self.assertEqual(
            [s.test_id for s in self.summaries],
            ["pkg::flip", "pkg::broken", "pkg::regress", "pkg::a_broken", "pkg::z_stable"],
        )

    def test_json_is_deterministic_and_sorted(self) -> None:
        output = render_json(self.summaries)
        self.assertEqual(output, render_json(analyze_junit_runs(self.RUNS)))
        data = json.loads(output)
        self.assertEqual(list(data[0]), sorted(data[0]))
        self.assertEqual(
            data[0],
            {
                "classification": FLAKY,
                "duration_p95": 1.0,
                "failures": 1,
                "flakiness": "1/1",
                "outcomes": [PASSED, FAILED, PASSED],
                "pass_rate": "2/3",
                "passes": 2,
                "skips": 0,
                "test_id": "pkg::flip",
            },
        )

    def test_markdown_table(self) -> None:
        lines = render_markdown(self.summaries).splitlines()
        self.assertEqual(
            lines[0], "| Test | Classification | Pass rate | Flakiness | Failures | Skips | p95 (s) |"
        )
        self.assertEqual(lines[2], "| pkg::flip | flaky | 66.67% | 1.00 | 1 | 0 | 1.000 |")
        self.assertEqual(lines[-1], "| pkg::z_stable | stable_pass | 100.00% | 0.00 | 0 | 0 | 1.000 |")
        self.assertEqual(len(lines), 7)

    def test_markdown_escapes_pipes(self) -> None:
        (summary,) = classify_runs([[TestResult("a|b", PASSED, 0.0)]])
        self.assertIn("| a\\|b |", render_markdown([summary]))


if __name__ == "__main__":
    unittest.main()
