import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d24e1_213 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    NOT_RUN,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    CaseResult,
    aggregate_runs,
    analyze_junit_runs,
    parse_junit_run,
    render_json,
    render_markdown,
)


def _report(**cases: str) -> str:
    """Build a one-suite report; each value is pass, fail, error or skip."""
    bodies = {
        "pass": "",
        "fail": "<failure message='boom'/>",
        "error": "<error/>",
        "skip": "<skipped/>",
    }
    rows = "".join(
        f'<testcase classname="pkg" name="{name}" time="1.5">{bodies[kind]}</testcase>'
        for name, kind in cases.items()
    )
    return f'<testsuites><testsuite name="s">{rows}</testsuite></testsuites>'


def _by_id(results):
    return {result.identifier: result for result in results}


class TestParseJunitRun(unittest.TestCase):
    def test_parses_statuses_and_durations(self) -> None:
        xml = """<?xml version="1.0"?>
        <testsuites>
          <testsuite name="a">
            <testcase classname="m.A" name="ok" time="0.25"/>
            <testcase classname="m.A" name="bad" time="1"><failure/></testcase>
            <testcase classname="m.A" name="err"><error/></testcase>
            <testcase name="skip" time="oops"><skipped/></testcase>
          </testsuite>
        </testsuites>"""
        self.assertEqual(
            parse_junit_run(xml),
            (
                CaseResult("m.A.ok", PASSED, 0.25),
                CaseResult("m.A.bad", FAILED, 1.0),
                CaseResult("m.A.err", FAILED, None),
                CaseResult("skip", SKIPPED, None),
            ),
        )

    def test_single_testsuite_root(self) -> None:
        xml = '<testsuite><testcase classname="c" name="t"/></testsuite>'
        self.assertEqual(parse_junit_run(xml), (CaseResult("c.t", PASSED, None),))

    def test_empty_suites_yield_no_cases(self) -> None:
        self.assertEqual(parse_junit_run("<testsuites/>"), ())
        self.assertEqual(
            parse_junit_run('<testsuites><testsuite name="e" tests="0"/></testsuites>'),
            (),
        )

    def test_rejects_doctype_and_entity_declarations(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE x [<!ENTITY a "aaaa">]>'
            "<testsuites>&a;</testsuites>",
            '<!DOCTYPE testsuites SYSTEM "file:///etc/passwd"><testsuites/>',
            "<testsuites><!-- <!ENTITY smuggled 'x'> --></testsuites>",
            "<!doctype testsuites><testsuites/>",
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaisesRegex(ValueError, "DOCTYPE or ENTITY"):
                    parse_junit_run(payload)

    def test_rejects_malformed_empty_and_foreign_documents(self) -> None:
        for payload in ["", "   ", "<testsuites>", "<html/>"]:
            with self.subTest(payload=payload):
                with self.assertRaises(ValueError):
                    parse_junit_run(payload)
        with self.assertRaises(TypeError):
            parse_junit_run(b"<testsuites/>")  # type: ignore[arg-type]


class TestAggregateRuns(unittest.TestCase):
    def test_multi_run_transitions(self) -> None:
        runs = [
            _report(stable="pass", broken="fail", regressed="pass", flaky="pass"),
            _report(stable="pass", broken="fail", regressed="pass", flaky="fail"),
            _report(stable="pass", broken="error", regressed="fail", flaky="pass"),
            _report(stable="pass", broken="fail", regressed="fail", flaky="fail"),
        ]
        results = _by_id(analyze_junit_runs(runs))

        self.assertEqual(results["pkg.stable"].classification, STABLE_PASS)
        self.assertEqual(results["pkg.broken"].classification, STABLE_FAIL)
        self.assertEqual(results["pkg.regressed"].classification, NEWLY_REGRESSED)
        self.assertEqual(results["pkg.regressed"].flips, 1)
        self.assertEqual(results["pkg.flaky"].classification, FLAKY)
        self.assertEqual(results["pkg.flaky"].flips, 3)
        self.assertEqual(results["pkg.flaky"].pass_rate, Fraction(1, 2))
        self.assertEqual(results["pkg.broken"].pass_rate, Fraction(0))
        self.assertEqual(results["pkg.stable"].pass_rate, Fraction(1))

    def test_fail_then_recover_is_flaky(self) -> None:
        runs = [_report(t="fail"), _report(t="pass")]
        (result,) = analyze_junit_runs(runs)
        self.assertEqual(result.classification, FLAKY)

    def test_skipped_runs_do_not_affect_classification(self) -> None:
        runs = [
            _report(t="pass", never="skip"),
            _report(t="skip", never="skip"),
            _report(t="fail", never="skip"),
        ]
        results = _by_id(analyze_junit_runs(runs))

        regressed = results["pkg.t"]
        self.assertEqual(regressed.classification, NEWLY_REGRESSED)
        self.assertEqual(regressed.outcomes, (PASSED, SKIPPED, FAILED))
        self.assertEqual(
            (regressed.passed, regressed.failed, regressed.skipped), (1, 1, 1)
        )
        self.assertEqual(regressed.pass_rate, Fraction(1, 2))

        never = results["pkg.never"]
        self.assertEqual(never.classification, NOT_RUN)
        self.assertIsNone(never.pass_rate)
        self.assertIsNone(never.duration_p95)

    def test_absent_runs_and_empty_suites(self) -> None:
        runs = [_report(t="pass"), "<testsuites/>", _report(t="pass")]
        (result,) = analyze_junit_runs(runs)
        self.assertEqual(result.outcomes, (PASSED, None, PASSED))
        self.assertEqual(result.classification, STABLE_PASS)
        self.assertEqual(analyze_junit_runs(["<testsuites/>"]), ())
        self.assertEqual(analyze_junit_runs([]), ())

    def test_duration_p95_nearest_rank(self) -> None:
        runs = [[CaseResult("t", PASSED, float(i))] for i in range(1, 21)]
        runs.append([CaseResult("t", SKIPPED, 999.0)])
        (result,) = aggregate_runs(runs)
        self.assertEqual(result.duration_p95, 19.0)

        (single,) = aggregate_runs([[CaseResult("t", PASSED, 0.5)]])
        self.assertEqual(single.duration_p95, 0.5)

    def test_repeated_case_in_one_run_takes_worst_outcome(self) -> None:
        run = [CaseResult("t", PASSED, 1.0), CaseResult("t", FAILED, 2.0)]
        (result,) = aggregate_runs([run])
        self.assertEqual(result.outcomes, (FAILED,))
        self.assertEqual(result.duration_p95, 2.0)


class TestRendering(unittest.TestCase):
    RUNS = [
        _report(a="pass", b="fail", c="pass", d="fail"),
        _report(a="fail", b="fail", c="pass", d="fail"),
        _report(a="pass", b="fail", c="pass", d="fail"),
    ]

    def test_ranking_by_flips_then_failures_then_name(self) -> None:
        ranked = [r.identifier for r in analyze_junit_runs(self.RUNS)]
        self.assertEqual(ranked, ["pkg.a", "pkg.b", "pkg.d", "pkg.c"])

    def test_json_is_deterministic_and_sorted(self) -> None:
        results = analyze_junit_runs(self.RUNS)
        rendered = render_json(results)
        self.assertEqual(rendered, render_json(reversed(results)))

        payload = json.loads(rendered)
        self.assertEqual(
            payload["summary"],
            {
                FLAKY: 1,
                NEWLY_REGRESSED: 0,
                NOT_RUN: 0,
                STABLE_FAIL: 2,
                STABLE_PASS: 1,
            },
        )
        first = payload["tests"][0]
        self.assertEqual(first["identifier"], "pkg.a")
        self.assertEqual(first["pass_rate"], "2/3")
        self.assertEqual(first["outcomes"], [PASSED, FAILED, PASSED])
        self.assertEqual(first["duration_p95"], 1.5)
        self.assertEqual(list(first), sorted(first))

    def test_markdown_table(self) -> None:
        results = analyze_junit_runs(self.RUNS)
        lines = render_markdown(results).splitlines()
        self.assertTrue(lines[0].startswith("| Rank | Test | Classification |"))
        self.assertEqual(
            lines[2], "| 1 | pkg.a | flaky | 66.67% | 2 | 1 | 0 | 2 | 1.500 |"
        )
        self.assertEqual(len(lines), 2 + len(results))
        self.assertEqual(render_markdown(results), render_markdown(reversed(results)))

    def test_markdown_escapes_pipes_and_handles_empty(self) -> None:
        (result,) = aggregate_runs([[CaseResult("a|b", SKIPPED, None)]])
        row = render_markdown([result]).splitlines()[2]
        self.assertEqual(row, "| 1 | a\\|b | skipped | n/a | 0 | 0 | 1 | 0 | n/a |")
        self.assertEqual(len(render_markdown([]).splitlines()), 2)


if __name__ == "__main__":
    unittest.main()
