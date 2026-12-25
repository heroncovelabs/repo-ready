import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d25o4_067 import (
    FLAKY,
    MISSING,
    NEVER_EXECUTED,
    NEWLY_REGRESSED,
    STABLE_FAIL,
    STABLE_PASS,
    CaseResult,
    aggregate_runs,
    analyze_junit_runs,
    parse_junit_xml,
    render_json,
    render_markdown,
)


def _report(*cases: str) -> str:
    body = "\n".join(cases)
    return f'<testsuites><testsuite name="unit">{body}</testsuite></testsuites>'


def _passed(name: str, time: str = "0.1") -> str:
    return f'<testcase classname="pkg" name="{name}" time="{time}"/>'


def _failed(name: str, time: str = "0.1") -> str:
    return (
        f'<testcase classname="pkg" name="{name}" time="{time}">'
        '<failure message="boom">token=hunter2</failure></testcase>'
    )


def _skipped(name: str) -> str:
    return f'<testcase classname="pkg" name="{name}"><skipped/></testcase>'


def _by_id(results):
    return {result.identifier: result for result in results}


class ParseJunitXmlTests(unittest.TestCase):
    def test_parses_statuses_and_durations_sorted(self) -> None:
        xml = (
            '<?xml version="1.0"?>'
            '<testsuites xmlns="urn:junit"><testsuite name="a">'
            '<testcase classname="pkg" name="b_err" time="1.5"><error/></testcase>'
            '<testcase name="a_ok" time="0.25"/>'
            '<testcase classname="pkg" name="c_skip"><skipped/></testcase>'
            "</testsuite></testsuites>"
        )
        self.assertEqual(
            parse_junit_xml(xml),
            (
                CaseResult("a_ok", "passed", 0.25),
                CaseResult("pkg.b_err", "failed", 1.5),
                CaseResult("pkg.c_skip", "skipped", 0.0),
            ),
        )

    def test_single_testsuite_root_is_accepted(self) -> None:
        xml = '<testsuite name="s"><testcase name="t" time="2"/></testsuite>'
        self.assertEqual(parse_junit_xml(xml), (CaseResult("t", "passed", 2.0),))

    def test_empty_suites_yield_no_cases(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), ())
        self.assertEqual(parse_junit_xml('<testsuite name="s" tests="0"></testsuite>'), ())

    def test_duplicate_case_keeps_worst_outcome_and_longest_duration(self) -> None:
        xml = _report(_passed("t", "0.5"), _failed("t", "0.2"))
        self.assertEqual(parse_junit_xml(xml), (CaseResult("pkg.t", "failed", 0.5),))

    def test_rejects_doctype_and_entity_declarations(self) -> None:
        payloads = [
            '<!DOCTYPE lolz [<!ENTITY lol "lol">]><testsuites>&lol;</testsuites>',
            '<?xml version="1.0"?><!DOCTYPE x SYSTEM "file:///etc/passwd"><testsuites/>',
            '<!doctype testsuites><testsuites/>',
            '<testsuites><!ENTITY x "y"></testsuites>',
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaisesRegex(ValueError, "DOCTYPE or ENTITY"):
                    parse_junit_xml(payload)

    def test_rejects_invalid_documents(self) -> None:
        for payload in ["", "   ", "<testsuites>", "<report/>", '<testsuite><testcase/></testsuite>']:
            with self.subTest(payload=payload):
                with self.assertRaises(ValueError):
                    parse_junit_xml(payload)
        with self.assertRaisesRegex(ValueError, "invalid time"):
            parse_junit_xml(_report(_passed("t", "-1")))
        with self.assertRaises(TypeError):
            parse_junit_xml(b"<testsuites/>")  # type: ignore[arg-type]

    def test_malformed_error_does_not_leak_content(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            parse_junit_xml("<testsuites>hunter2")
        self.assertNotIn("hunter2", str(ctx.exception))


class AggregateRunsTests(unittest.TestCase):
    def test_multi_run_transitions_classification(self) -> None:
        runs = [
            _report(_passed("ok"), _failed("bad"), _passed("regress"), _passed("flip"), _failed("fixed")),
            _report(_passed("ok"), _failed("bad"), _passed("regress"), _failed("flip"), _failed("fixed")),
            _report(_passed("ok"), _failed("bad"), _failed("regress"), _passed("flip"), _passed("fixed")),
            _report(_passed("ok"), _failed("bad"), _failed("regress"), _failed("flip"), _passed("fixed")),
        ]
        results = _by_id(analyze_junit_runs(runs))
        self.assertEqual(results["pkg.ok"].classification, STABLE_PASS)
        self.assertEqual(results["pkg.bad"].classification, STABLE_FAIL)
        self.assertEqual(results["pkg.regress"].classification, NEWLY_REGRESSED)
        self.assertEqual(results["pkg.flip"].classification, FLAKY)
        self.assertEqual(results["pkg.fixed"].classification, FLAKY)
        self.assertEqual(results["pkg.flip"].transitions, 3)
        self.assertEqual(results["pkg.regress"].transitions, 1)
        self.assertEqual(results["pkg.regress"].pass_rate, Fraction(1, 2))
        self.assertEqual(results["pkg.bad"].pass_rate, Fraction(0))
        self.assertEqual(results["pkg.ok"].pass_rate, Fraction(1))

    def test_ranking_by_flakiness_then_failures_then_identifier(self) -> None:
        runs = [
            _report(_passed("ok"), _failed("bad"), _passed("regress"), _passed("flip")),
            _report(_passed("ok"), _failed("bad"), _failed("regress"), _failed("flip")),
            _report(_passed("ok"), _failed("bad"), _failed("regress"), _passed("flip")),
        ]
        order = [result.identifier for result in analyze_junit_runs(runs)]
        self.assertEqual(order, ["pkg.flip", "pkg.regress", "pkg.bad", "pkg.ok"])

    def test_skipped_and_missing_runs_are_ignored_for_rates(self) -> None:
        runs = [
            _report(_passed("t", "1"), _skipped("never")),
            _report(_skipped("t"), _skipped("never")),
            _report(),
            _report(_failed("t", "3"), _skipped("never")),
        ]
        results = _by_id(analyze_junit_runs(runs))
        t = results["pkg.t"]
        self.assertEqual(t.outcomes, ("passed", "skipped", MISSING, "failed"))
        self.assertEqual((t.passed, t.failed, t.skipped, t.executed), (1, 1, 1, 2))
        self.assertEqual(t.classification, NEWLY_REGRESSED)
        self.assertEqual(t.pass_rate, Fraction(1, 2))
        self.assertEqual(t.duration_p95, 3.0)

        never = results["pkg.never"]
        self.assertEqual(never.classification, NEVER_EXECUTED)
        self.assertIsNone(never.pass_rate)
        self.assertIsNone(never.duration_p95)

    def test_duration_p95_uses_nearest_rank(self) -> None:
        runs = [[CaseResult("t", "passed", float(seconds))] for seconds in range(1, 21)]
        (result,) = aggregate_runs(runs)
        self.assertEqual(result.duration_p95, 19.0)
        (single,) = aggregate_runs([[CaseResult("t", "passed", 0.5)]])
        self.assertEqual(single.duration_p95, 0.5)

    def test_no_runs_or_empty_suites_yield_no_results(self) -> None:
        self.assertEqual(aggregate_runs([]), ())
        self.assertEqual(analyze_junit_runs(["<testsuites/>", "<testsuite/>"]), ())


class RenderTests(unittest.TestCase):
    RUNS = [
        _report(_passed("ok"), _passed("flip|pipe", "0.5"), _skipped("never")),
        _report(_passed("ok"), _failed("flip|pipe", "1.25"), _skipped("never")),
    ]

    def test_json_is_deterministic_and_ranked(self) -> None:
        results = analyze_junit_runs(self.RUNS)
        text = render_json(results)
        self.assertEqual(text, render_json(analyze_junit_runs(list(self.RUNS))))
        payload = json.loads(text)
        self.assertEqual(
            [entry["identifier"] for entry in payload["tests"]],
            ["pkg.flip|pipe", "pkg.never", "pkg.ok"],
        )
        first = payload["tests"][0]
        self.assertEqual(first["classification"], NEWLY_REGRESSED)
        self.assertEqual(first["pass_rate"], "1/2")
        self.assertEqual(first["duration_p95"], 1.25)
        self.assertEqual(list(first), sorted(first))
        self.assertIsNone(payload["tests"][1]["pass_rate"])

    def test_markdown_table(self) -> None:
        text = render_markdown(analyze_junit_runs(self.RUNS))
        lines = text.splitlines()
        self.assertEqual(
            lines[0],
            "| Rank | Test | Classification | Pass rate | Failures | Transitions | p95 (s) |",
        )
        self.assertEqual(
            lines[2], "| 1 | pkg.flip\\|pipe | newly_regressed | 1/2 (50.0%) | 1 | 1 | 1.250 |"
        )
        self.assertEqual(lines[3], "| 2 | pkg.never | skipped | n/a | 0 | 0 | n/a |")
        self.assertEqual(lines[4], "| 3 | pkg.ok | stable_pass | 2/2 (100.0%) | 0 | 0 | 0.100 |")

    def test_markdown_for_no_results_is_header_only(self) -> None:
        self.assertEqual(len(render_markdown(()).splitlines()), 2)


if __name__ == "__main__":
    unittest.main()
