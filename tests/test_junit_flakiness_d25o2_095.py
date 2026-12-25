import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d25o2_095 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    JUnitParseError,
    JUnitSecurityError,
    aggregate_runs,
    parse_junit_xml,
    render_json,
    render_markdown,
)

PASS = '<testcase classname="pkg" name="{name}" time="{time}"/>'
FAIL = (
    '<testcase classname="pkg" name="{name}" time="{time}">'
    '<failure message="boom"/></testcase>'
)
ERROR = (
    '<testcase classname="pkg" name="{name}" time="{time}">'
    '<error message="crash"/></testcase>'
)
SKIP = (
    '<testcase classname="pkg" name="{name}" time="0">'
    '<skipped/></testcase>'
)
TEMPLATES = {"P": PASS, "F": FAIL, "E": ERROR, "S": SKIP}


def run_xml(cases: dict[str, tuple[str, float]]) -> str:
    body = "".join(
        TEMPLATES[code].format(name=name, time=time)
        for name, (code, time) in cases.items()
    )
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        f'<testsuites><testsuite name="unit">{body}</testsuite></testsuites>'
    )


def history(**sequences: str):
    """Build parsed runs from per-test outcome strings such as ``"PPF"``."""
    length = max(len(seq) for seq in sequences.values())
    runs = []
    for index in range(length):
        cases = {
            name: (seq[index], float(index + 1))
            for name, seq in sequences.items()
            if index < len(seq)
        }
        runs.append(parse_junit_xml(run_xml(cases)))
    return runs


class ParseTests(unittest.TestCase):
    def test_parses_outcomes_and_durations(self) -> None:
        results = parse_junit_xml(
            run_xml({"a": ("P", 0.5), "b": ("F", 1.0), "c": ("E", 2), "d": ("S", 0)})
        )
        self.assertEqual(
            {key: r.outcome for key, r in results.items()},
            {"pkg::a": PASSED, "pkg::b": FAILED, "pkg::c": FAILED, "pkg::d": SKIPPED},
        )
        self.assertEqual(results["pkg::a"].duration, 0.5)

    def test_accepts_bare_testsuite_and_bytes(self) -> None:
        document = b'<testsuite><testcase name="solo" time="0.1"/></testsuite>'
        self.assertEqual(parse_junit_xml(document)["solo"].outcome, PASSED)

    def test_empty_suites_yield_no_results(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), {})
        self.assertEqual(
            parse_junit_xml('<testsuites><testsuite name="x"/></testsuites>'), {}
        )

    def test_duplicate_case_keeps_most_severe_outcome(self) -> None:
        document = (
            "<testsuite>"
            + PASS.format(name="t", time=1)
            + FAIL.format(name="t", time=3)
            + "</testsuite>"
        )
        result = parse_junit_xml(document)["pkg::t"]
        self.assertEqual((result.outcome, result.duration), (FAILED, 3.0))

    def test_rejects_entity_payloads(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE lolz [<!ENTITY lol "lol">]>'
            "<testsuites>&lol;</testsuites>",
            '<!DOCTYPE t SYSTEM "file:///etc/passwd"><testsuites/>',
            '<!doctype testsuites><testsuites/>',
            b'<!DOCTYPE x [<!ENTITY a "b">]><testsuite/>',
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaises(JUnitSecurityError):
                    parse_junit_xml(payload)

    def test_rejects_malformed_documents(self) -> None:
        for payload in [
            "<testsuites>",
            "<html/>",
            '<testsuite><testcase name="t" time="soon"/></testsuite>',
            '<testsuite><testcase name="t" time="-1"/></testsuite>',
            '<testsuite><testcase time="1"/></testsuite>',
            "<testsuite/>".encode("utf-16"),
        ]:
            with self.subTest(payload=payload):
                with self.assertRaises(JUnitParseError):
                    parse_junit_xml(payload)


class AggregateTests(unittest.TestCase):
    def summaries(self, **sequences: str):
        report = aggregate_runs(history(**sequences))
        return {test.test_id.removeprefix("pkg::"): test for test in report.tests}

    def test_multi_run_transitions(self) -> None:
        tests = self.summaries(
            green="PPPP",
            red="FFFF",
            regressed="PPFF",
            latest_only="PPPF",
            recovered="FFPP",
            bouncing="PFPF",
            error_regressed="PPE",
        )
        self.assertEqual(
            {name: test.status for name, test in tests.items()},
            {
                "green": STABLE_PASS,
                "red": STABLE_FAIL,
                "regressed": NEWLY_REGRESSED,
                "latest_only": NEWLY_REGRESSED,
                "recovered": FLAKY,
                "bouncing": FLAKY,
                "error_regressed": NEWLY_REGRESSED,
            },
        )
        self.assertEqual(tests["bouncing"].flips, 3)
        self.assertEqual(tests["regressed"].pass_rate, Fraction(1, 2))
        self.assertEqual(tests["latest_only"].pass_rate, Fraction(3, 4))

    def test_skipped_runs_do_not_count(self) -> None:
        tests = self.summaries(skippy="PSFS", only_skipped="SS")
        skippy = tests["skippy"]
        self.assertEqual(skippy.status, NEWLY_REGRESSED)
        self.assertEqual((skippy.passed, skippy.failed, skippy.skipped), (1, 1, 2))
        self.assertEqual(skippy.pass_rate, Fraction(1, 2))
        self.assertEqual(skippy.duration_p95, 3.0)
        self.assertNotIn("only_skipped", tests)
        report = aggregate_runs(history(skippy="PSFS", only_skipped="SS"))
        self.assertEqual(report.skipped_only, ("pkg::only_skipped",))

    def test_missing_runs_are_ignored(self) -> None:
        runs = history(steady="PPP")
        runs[1] = {}
        report = aggregate_runs(runs)
        self.assertEqual(report.run_count, 3)
        self.assertEqual(report.tests[0].passed, 2)

    def test_duration_p95_uses_nearest_rank(self) -> None:
        runs = [
            parse_junit_xml(run_xml({"t": ("P", float(n))})) for n in range(1, 21)
        ]
        self.assertEqual(aggregate_runs(runs).tests[0].duration_p95, 19.0)
        self.assertEqual(aggregate_runs(runs[:3]).tests[0].duration_p95, 3.0)

    def test_ranked_by_flips_then_failures_then_id(self) -> None:
        report = aggregate_runs(
            history(b_green="PPPP", a_green="PPPP", red="FFFF", regressed="PPFF",
                    bouncing="PFPF", wobble="FPFF")
        )
        self.assertEqual(
            [test.test_id for test in report.tests],
            ["pkg::bouncing", "pkg::wobble", "pkg::regressed", "pkg::red",
             "pkg::a_green", "pkg::b_green"],
        )

    def test_empty_inputs(self) -> None:
        for runs in ([], [{}], [parse_junit_xml("<testsuites/>")] * 2):
            with self.subTest(runs=runs):
                report = aggregate_runs(runs)
                self.assertEqual(report.tests, ())
                self.assertEqual(report.skipped_only, ())


class RenderTests(unittest.TestCase):
    def test_json_is_sorted_and_deterministic(self) -> None:
        runs = history(regressed="PPF", bouncing="PFP", green="PPP")
        output = render_json(aggregate_runs(runs))
        self.assertEqual(output, render_json(aggregate_runs(list(runs))))
        data = json.loads(output)
        self.assertEqual(list(data), sorted(data))
        self.assertEqual(data["run_count"], 3)
        self.assertEqual(
            data["summary"],
            {FLAKY: 1, NEWLY_REGRESSED: 1, STABLE_FAIL: 0, STABLE_PASS: 1},
        )
        self.assertEqual(
            data["tests"][0],
            {
                "test_id": "pkg::bouncing",
                "status": FLAKY,
                "passed": 2,
                "failed": 1,
                "skipped": 0,
                "flips": 2,
                "pass_rate": "2/3",
                "duration_p95": 3.0,
            },
        )

    def test_markdown_table(self) -> None:
        runs = history(regressed="PPF", green="PPP", ghost="SSS")
        markdown = render_markdown(aggregate_runs(runs))
        self.assertEqual(
            markdown.splitlines(),
            [
                "## Flaky test triage (3 runs)",
                "",
                "| Rank | Test | Status | Pass rate | Failures | Flips | Skipped | p95 (s) |",
                "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |",
                "| 1 | `pkg::regressed` | newly_regressed | 2/3 (66.7%) | 1 | 1 | 0 | 3.000 |",
                "| 2 | `pkg::green` | stable_pass | 1/1 (100.0%) | 0 | 0 | 0 | 3.000 |",
                "",
                "Skipped in every run: `pkg::ghost`",
            ],
        )

    def test_markdown_escapes_pipes_and_handles_empty_report(self) -> None:
        document = '<testsuite><testcase name="a|b" time="1"/></testsuite>'
        markdown = render_markdown(aggregate_runs([parse_junit_xml(document)]))
        self.assertIn("`a\\|b`", markdown)
        self.assertIn("_No executed tests._", render_markdown(aggregate_runs([])))


if __name__ == "__main__":
    unittest.main()
