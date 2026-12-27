import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d27o10c_017 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    analyze_reports,
    parse_junit_run,
    render_json,
    render_markdown,
)


def _report(**cases: str) -> str:
    """Build a JUnit report; each keyword maps a test name to 'p', 'f', 'e' or 's'."""
    bodies = {"p": "", "f": "<failure/>", "e": "<error/>", "s": "<skipped/>"}
    testcases = "".join(
        f'<testcase classname="pkg" name="{name}" time="1.0">{bodies[code]}</testcase>'
        for name, code in cases.items()
    )
    return f'<testsuites><testsuite name="s">{testcases}</testsuite></testsuites>'


def _by_name(report):
    return {item.identifier: item for item in report}


class ParseJunitRunTest(unittest.TestCase):
    def test_parses_statuses_and_durations(self) -> None:
        xml = (
            '<testsuite name="s">'
            '<testcase classname="a" name="ok" time="0.5"/>'
            '<testcase classname="a" name="bad"><failure message="x"/></testcase>'
            '<testcase classname="a" name="err"><error/></testcase>'
            '<testcase name="skip"><skipped/></testcase>'
            "</testsuite>"
        )
        cases = parse_junit_run(xml)
        self.assertEqual(
            [(c.identifier, c.status, c.duration) for c in cases],
            [
                ("a.ok", PASSED, 0.5),
                ("a.bad", FAILED, 0.0),
                ("a.err", FAILED, 0.0),
                ("skip", SKIPPED, 0.0),
            ],
        )

    def test_empty_suites_yield_no_cases(self) -> None:
        self.assertEqual(parse_junit_run("<testsuites/>"), ())
        self.assertEqual(parse_junit_run('<testsuite name="empty"></testsuite>'), ())
        self.assertEqual(analyze_reports(["<testsuites/>", "<testsuites/>"]), [])

    def test_rejects_doctype_and_entities(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE t [<!ENTITY x "boom">]>'
            "<testsuites>&x;</testsuites>",
            '<!DOCTYPE testsuites SYSTEM "file:///etc/passwd"><testsuites/>',
            '<testsuites><!ENTITY x "y"></testsuites>',
            "<!doctype testsuites><testsuites/>",
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaisesRegex(ValueError, "DOCTYPE or ENTITY"):
                    parse_junit_run(payload)

    def test_rejects_malformed_and_unexpected_input(self) -> None:
        with self.assertRaises(ValueError):
            parse_junit_run("<testsuites>")
        with self.assertRaises(ValueError):
            parse_junit_run("<html/>")
        with self.assertRaises(ValueError):
            parse_junit_run('<testsuite><testcase name="t" time="-1"/></testsuite>')
        with self.assertRaises(TypeError):
            parse_junit_run(b"<testsuites/>")


class ClassifyRunsTest(unittest.TestCase):
    def test_multi_run_transitions(self) -> None:
        runs = [
            _report(steady="p", broken="f", regressed="p", flaky="p", recovered="f"),
            _report(steady="p", broken="f", regressed="p", flaky="f", recovered="p"),
            _report(steady="p", broken="e", regressed="f", flaky="p", recovered="p"),
            _report(steady="p", broken="f", regressed="f", flaky="p", recovered="p"),
        ]
        report = _by_name(analyze_reports(runs))
        self.assertEqual(report["pkg.steady"].classification, STABLE_PASS)
        self.assertEqual(report["pkg.broken"].classification, STABLE_FAIL)
        self.assertEqual(report["pkg.regressed"].classification, NEWLY_REGRESSED)
        self.assertEqual(report["pkg.flaky"].classification, FLAKY)
        self.assertEqual(report["pkg.recovered"].classification, FLAKY)
        self.assertEqual(report["pkg.flaky"].flips, 2)
        self.assertEqual(report["pkg.flaky"].pass_rate, Fraction(3, 4))
        self.assertEqual(report["pkg.regressed"].pass_rate, Fraction(1, 2))

    def test_regression_that_recovers_is_flaky(self) -> None:
        runs = [_report(t="p"), _report(t="f"), _report(t="p")]
        (item,) = analyze_reports(runs)
        self.assertEqual(item.classification, FLAKY)
        self.assertEqual(item.pass_rate, Fraction(2, 3))

    def test_skipped_runs_are_not_executions(self) -> None:
        runs = [
            _report(t="p", never="s"),
            _report(t="s", never="s"),
            _report(t="f", never="s"),
        ]
        report = analyze_reports(runs)
        self.assertEqual([item.identifier for item in report], ["pkg.t"])
        (item,) = report
        self.assertEqual(item.classification, NEWLY_REGRESSED)
        self.assertEqual((item.passes, item.failures, item.skipped), (1, 1, 1))
        self.assertEqual(item.flips, 1)

    def test_missing_test_in_a_run_is_ignored(self) -> None:
        runs = [_report(t="p"), _report(other="p"), _report(t="p")]
        item = _by_name(analyze_reports(runs))["pkg.t"]
        self.assertEqual(item.classification, STABLE_PASS)
        self.assertEqual(item.executed, 2)

    def test_duration_p95_nearest_rank(self) -> None:
        runs = [
            f'<testsuite><testcase name="t" time="{seconds}"/></testsuite>'
            for seconds in range(1, 21)
        ]
        (item,) = analyze_reports(runs)
        self.assertEqual(item.duration_p95, 19.0)
        (single,) = analyze_reports(runs[:1])
        self.assertEqual(single.duration_p95, 1.0)

    def test_ranked_by_flips_then_failures_then_name(self) -> None:
        runs = [
            _report(b_fail="f", a_fail="f", flaky="p", ok="p"),
            _report(b_fail="f", a_fail="f", flaky="f", ok="p"),
            _report(b_fail="f", a_fail="f", flaky="p", ok="p"),
        ]
        names = [item.identifier for item in analyze_reports(runs)]
        self.assertEqual(names, ["pkg.flaky", "pkg.a_fail", "pkg.b_fail", "pkg.ok"])


class RenderTest(unittest.TestCase):
    def setUp(self) -> None:
        self.runs = [_report(t="p", u="f"), _report(t="f", u="f"), _report(t="p", u="f")]

    def test_json_is_deterministic_and_exact(self) -> None:
        first = render_json(analyze_reports(self.runs))
        second = render_json(analyze_reports(list(self.runs)))
        self.assertEqual(first, second)
        payload = json.loads(first)
        self.assertEqual(
            payload["tests"][0],
            {
                "classification": FLAKY,
                "duration_p95": 1.0,
                "executed": 3,
                "failures": 1,
                "flips": 2,
                "pass_rate": "2/3",
                "passes": 2,
                "rank": 1,
                "skipped": 0,
                "test": "pkg.t",
            },
        )
        self.assertEqual(payload["tests"][1]["classification"], STABLE_FAIL)
        self.assertEqual(json.dumps(payload, indent=2, sort_keys=True) + "\n", first)

    def test_markdown_table(self) -> None:
        markdown = render_markdown(analyze_reports(self.runs))
        lines = markdown.splitlines()
        self.assertTrue(lines[0].startswith("| Rank | Test | Classification |"))
        self.assertEqual(
            lines[2], "| 1 | pkg.t | flaky | 2/3 (66.67%) | 1 | 2 | 0 | 1.000 |"
        )
        self.assertEqual(
            lines[3], "| 2 | pkg.u | stable_fail | 0/3 (0.00%) | 3 | 0 | 0 | 1.000 |"
        )

    def test_markdown_escapes_pipes(self) -> None:
        xml = '<testsuite><testcase name="a|b"/></testsuite>'
        markdown = render_markdown(analyze_reports([xml]))
        self.assertIn("| a\\|b |", markdown)

    def test_empty_report_renders_header_only(self) -> None:
        self.assertEqual(json.loads(render_json([])), {"tests": []})
        self.assertEqual(len(render_markdown([]).splitlines()), 2)


if __name__ == "__main__":
    unittest.main()
