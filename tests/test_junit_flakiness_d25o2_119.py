import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d25o2_119 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    CaseResult,
    JUnitParseError,
    analyze_runs,
    parse_junit_run,
)


def run(*cases: str) -> str:
    """Wrap ``<testcase>`` snippets in a ``<testsuites>`` document."""
    body = "".join(cases)
    return f'<?xml version="1.0"?><testsuites><testsuite name="s">{body}</testsuite></testsuites>'


def passing(name: str, time: str = "0.1") -> str:
    return f'<testcase classname="pkg" name="{name}" time="{time}"/>'


def failing(name: str, time: str = "0.1") -> str:
    return f'<testcase classname="pkg" name="{name}" time="{time}"><failure message="x"/></testcase>'


def skipped(name: str) -> str:
    return f'<testcase classname="pkg" name="{name}" time="0"><skipped/></testcase>'


class ParseJUnitRunTests(unittest.TestCase):
    def test_parses_outcomes_and_durations(self) -> None:
        xml = run(
            passing("b", "1.5"),
            failing("a"),
            '<testcase classname="pkg" name="c"><error/></testcase>',
            skipped("d"),
        )
        self.assertEqual(
            parse_junit_run(xml),
            (
                CaseResult("pkg.a", FAILED, 0.1),
                CaseResult("pkg.b", PASSED, 1.5),
                CaseResult("pkg.c", FAILED, 0.0),
                CaseResult("pkg.d", SKIPPED, 0.0),
            ),
        )

    def test_accepts_bare_testsuite_and_bytes(self) -> None:
        xml = b'<testsuite><testcase name="only" time="2"/></testsuite>'
        self.assertEqual(parse_junit_run(xml), (CaseResult("only", PASSED, 2.0),))

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_run("<testsuites/>"), ())
        self.assertEqual(parse_junit_run(run()), ())

    def test_duplicate_case_keeps_most_severe_outcome(self) -> None:
        xml = run(passing("a"), failing("a"), skipped("a"))
        self.assertEqual(parse_junit_run(xml)[0].outcome, FAILED)

    def test_rejects_internal_entity(self) -> None:
        xml = (
            '<?xml version="1.0"?><!DOCTYPE t [<!ENTITY boom "x">]>'
            '<testsuites><testsuite><testcase name="&boom;"/></testsuite></testsuites>'
        )
        with self.assertRaisesRegex(JUnitParseError, "DOCTYPE and ENTITY"):
            parse_junit_run(xml)

    def test_rejects_external_entity_and_late_declarations(self) -> None:
        payloads = [
            '<!doctype t SYSTEM "file:///etc/passwd"><testsuites/>',
            '<testsuites><!ENTITY x "y"></testsuites>',
            b'<!DOCTYPE t [<!ENTITY a "aaaa">]><testsuites/>',
        ]
        for payload in payloads:
            with self.subTest(payload=payload), self.assertRaises(JUnitParseError):
                parse_junit_run(payload)

    def test_rejects_malformed_documents(self) -> None:
        payloads = [
            "<testsuites>",
            "<report/>",
            run('<testcase classname="pkg"/>'),
            run('<testcase name="a" time="soon"/>'),
            run('<testcase name="a" time="-1"/>'),
            run('<testcase name="a" time="nan"/>'),
            b"\xff\xfe<testsuites/>",
        ]
        for payload in payloads:
            with self.subTest(payload=payload), self.assertRaises(JUnitParseError):
                parse_junit_run(payload)

    def test_rejects_non_text_input(self) -> None:
        with self.assertRaises(TypeError):
            parse_junit_run(42)  # type: ignore[arg-type]


class AnalyzeRunsTests(unittest.TestCase):
    def by_id(self, runs: list[str]) -> dict:
        return {test.test_id: test for test in analyze_runs(runs).tests}

    def test_multi_run_transitions(self) -> None:
        runs = [
            run(passing("stable"), failing("broken"), passing("regress"), passing("flaky"), failing("fixed")),
            run(passing("stable"), failing("broken"), passing("regress"), failing("flaky"), failing("fixed")),
            run(passing("stable"), failing("broken"), failing("regress"), passing("flaky"), passing("fixed")),
            run(passing("stable"), failing("broken"), failing("regress"), failing("flaky"), passing("fixed")),
        ]
        tests = self.by_id(runs)
        self.assertEqual(tests["pkg.stable"].classification, STABLE_PASS)
        self.assertEqual(tests["pkg.broken"].classification, STABLE_FAIL)
        self.assertEqual(tests["pkg.regress"].classification, NEWLY_REGRESSED)
        self.assertEqual(tests["pkg.flaky"].classification, FLAKY)
        self.assertEqual(tests["pkg.fixed"].classification, FLAKY)
        self.assertEqual(tests["pkg.flaky"].transitions, 3)
        self.assertEqual(tests["pkg.regress"].transitions, 1)
        self.assertEqual(tests["pkg.regress"].pass_rate, Fraction(1, 2))
        self.assertEqual(tests["pkg.stable"].pass_rate, Fraction(1))
        self.assertEqual(tests["pkg.broken"].pass_rate, Fraction(0))

    def test_ranking_by_flakiness_then_failures_then_id(self) -> None:
        runs = [
            run(passing("flaky"), passing("regress"), failing("broken"), passing("ok"), passing("z_flaky")),
            run(failing("flaky"), failing("regress"), failing("broken"), passing("ok"), failing("z_flaky")),
            run(passing("flaky"), failing("regress"), failing("broken"), passing("ok"), passing("z_flaky")),
        ]
        order = [test.test_id for test in analyze_runs(runs).tests]
        self.assertEqual(order, ["pkg.flaky", "pkg.z_flaky", "pkg.regress", "pkg.broken", "pkg.ok"])

    def test_skipped_and_missing_runs_do_not_count_as_executions(self) -> None:
        runs = [
            run(passing("a"), skipped("never")),
            run(skipped("a"), skipped("never")),
            run(failing("a")),
        ]
        report = analyze_runs(runs)
        (test,) = report.tests
        self.assertEqual(test.classification, NEWLY_REGRESSED)
        self.assertEqual(test.outcomes, (PASSED, SKIPPED, FAILED))
        self.assertEqual((test.passes, test.failures, test.skips), (1, 1, 1))
        self.assertEqual(test.pass_rate, Fraction(1, 2))
        self.assertEqual(report.never_executed, ("pkg.never",))

    def test_duration_p95_uses_nearest_rank_over_executions(self) -> None:
        times = [str(n) for n in range(1, 21)]  # 1..20 seconds
        runs = [run(passing("a", t)) for t in reversed(times)] + [run(skipped("a"))]
        self.assertEqual(self.by_id(runs)["pkg.a"].duration_p95, 19.0)
        self.assertEqual(self.by_id([run(passing("b", "3.25"))])["pkg.b"].duration_p95, 3.25)

    def test_empty_inputs(self) -> None:
        report = analyze_runs([])
        self.assertEqual((report.run_count, report.tests, report.never_executed), (0, (), ()))
        report = analyze_runs(["<testsuites/>", run()])
        self.assertEqual(report.run_count, 2)
        self.assertEqual(report.tests, ())
        self.assertIn("_no executed tests_", report.to_markdown())

    def test_entity_payload_in_any_run_fails_whole_analysis(self) -> None:
        with self.assertRaises(JUnitParseError):
            analyze_runs([run(passing("a")), '<!DOCTYPE x [<!ENTITY e "e">]><testsuites/>'])


class RenderingTests(unittest.TestCase):
    RUNS = [
        run(passing("ok", "0.5"), passing("fl|aky"), failing("bad")),
        run(passing("ok", "0.25"), failing("fl|aky"), failing("bad")),
        run(passing("ok", "0.75"), passing("fl|aky"), failing("bad")),
    ]

    def test_json_is_deterministic_and_exact(self) -> None:
        report = analyze_runs(self.RUNS)
        text = report.to_json()
        self.assertEqual(text, analyze_runs(list(self.RUNS)).to_json())
        data = json.loads(text)
        self.assertEqual(list(data), sorted(data))
        self.assertEqual(data["run_count"], 3)
        self.assertEqual(
            data["summary"], {FLAKY: 1, NEWLY_REGRESSED: 0, STABLE_FAIL: 1, STABLE_PASS: 1}
        )
        self.assertEqual([t["test_id"] for t in data["tests"]], ["pkg.fl|aky", "pkg.bad", "pkg.ok"])
        flaky = data["tests"][0]
        self.assertEqual(flaky["pass_rate"], "2/3")
        self.assertEqual(flaky["outcomes"], [PASSED, FAILED, PASSED])
        self.assertEqual(data["tests"][2]["duration_p95"], 0.75)

    def test_markdown_table(self) -> None:
        lines = analyze_runs(self.RUNS).to_markdown().splitlines()
        self.assertEqual(
            lines,
            [
                "| Rank | Test | Classification | Pass rate | Failures | Transitions | p95 (s) |",
                "| ---: | --- | --- | ---: | ---: | ---: | ---: |",
                "| 1 | pkg.fl\\|aky | flaky | 2/3 (66.7%) | 1 | 2 | 0.100 |",
                "| 2 | pkg.bad | stable_fail | 0/3 (0.0%) | 3 | 0 | 0.100 |",
                "| 3 | pkg.ok | stable_pass | 3/3 (100.0%) | 0 | 0 | 0.750 |",
            ],
        )


if __name__ == "__main__":
    unittest.main()
