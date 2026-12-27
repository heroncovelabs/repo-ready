import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d27o9a_194 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    CaseResult,
    JUnitParseError,
    analyze_junit_runs,
    classify_runs,
    parse_junit_run,
    render_json,
    render_markdown,
)


def _report(cases: dict[str, tuple[str, str]]) -> str:
    """Build a JUnit report from ``{name: (status, time)}``."""
    body = []
    for name, (status, time) in cases.items():
        child = {
            PASSED: "",
            FAILED: '<failure message="boom">token=hunter2</failure>',
            SKIPPED: "<skipped/>",
        }[status]
        body.append(
            f'<testcase classname="pkg" name="{name}" time="{time}">'
            f"{child}</testcase>"
        )
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        f'<testsuites><testsuite name="unit">{"".join(body)}'
        "</testsuite></testsuites>"
    )


class ParseJUnitRunTest(unittest.TestCase):
    def test_statuses_and_durations(self) -> None:
        xml = """\
<testsuites>
  <testsuite name="a">
    <testcase classname="pkg.mod" name="test_ok" time="0.5"/>
    <testcase classname="pkg.mod" name="test_fail"><failure/></testcase>
    <testcase classname="pkg.mod" name="test_error"><error/></testcase>
    <testcase name="test_skip"><skipped message="no"/></testcase>
  </testsuite>
</testsuites>"""
        self.assertEqual(
            parse_junit_run(xml),
            {
                "pkg.mod.test_ok": CaseResult("pkg.mod.test_ok", PASSED, 0.5),
                "pkg.mod.test_fail": CaseResult("pkg.mod.test_fail", FAILED, 0.0),
                "pkg.mod.test_error": CaseResult(
                    "pkg.mod.test_error", FAILED, 0.0
                ),
                "test_skip": CaseResult("test_skip", SKIPPED, 0.0),
            },
        )

    def test_bare_testsuite_root_and_nested_suites(self) -> None:
        xml = (
            '<testsuite name="outer"><testsuite name="inner">'
            '<testcase name="t" time="1"/></testsuite></testsuite>'
        )
        self.assertEqual(list(parse_junit_run(xml)), ["t"])

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_run("<testsuites/>"), {})
        self.assertEqual(
            parse_junit_run('<testsuites><testsuite name="e"/></testsuites>'), {}
        )

    def test_duplicate_case_keeps_worst_status(self) -> None:
        xml = (
            "<testsuite>"
            '<testcase name="t" time="1"><failure/></testcase>'
            '<testcase name="t" time="2"/>'
            "</testsuite>"
        )
        self.assertEqual(parse_junit_run(xml), {"t": CaseResult("t", FAILED, 3.0)})

    def test_rejects_entity_payloads(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE x [<!ENTITY a "aaaa">]>'
            '<testsuites name="&a;"/>',
            '<!DOCTYPE testsuites SYSTEM "file:///etc/passwd"><testsuites/>',
            '<!-- c --><!doctype testsuites><testsuites/>',
            '<testsuites><!ENTITY a "x"></testsuites>',
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaises(JUnitParseError):
                    parse_junit_run(payload)

    def test_rejects_malformed_input(self) -> None:
        for payload in [
            "<testsuites>",
            "<html/>",
            '<testsuite><testcase name="t" time="soon"/></testsuite>',
            '<testsuite><testcase name="t" time="-1"/></testsuite>',
            '<testsuite><testcase name="t" time="nan"/></testsuite>',
            '<testsuite><testcase classname="c"/></testsuite>',
        ]:
            with self.subTest(payload=payload):
                with self.assertRaises(JUnitParseError):
                    parse_junit_run(payload)


class ClassifyRunsTest(unittest.TestCase):
    def _by_id(self, runs: list[str]) -> dict:
        report = analyze_junit_runs(runs)
        return {test.identifier: test for test in report.tests}

    def test_multi_run_transitions(self) -> None:
        runs = [
            _report({"a": (PASSED, "1"), "b": (FAILED, "1"), "c": (PASSED, "1"),
                     "d": (PASSED, "1"), "e": (FAILED, "1")}),
            _report({"a": (PASSED, "2"), "b": (FAILED, "2"), "c": (FAILED, "2"),
                     "d": (PASSED, "2"), "e": (PASSED, "2")}),
            _report({"a": (PASSED, "3"), "b": (FAILED, "3"), "c": (PASSED, "3"),
                     "d": (FAILED, "3"), "e": (PASSED, "3")}),
            _report({"a": (PASSED, "4"), "b": (FAILED, "4"), "c": (FAILED, "4"),
                     "d": (FAILED, "4"), "e": (PASSED, "4")}),
        ]
        tests = self._by_id(runs)
        self.assertEqual(tests["pkg.a"].classification, STABLE_PASS)
        self.assertEqual(tests["pkg.b"].classification, STABLE_FAIL)
        self.assertEqual(tests["pkg.c"].classification, FLAKY)
        self.assertEqual(tests["pkg.d"].classification, NEWLY_REGRESSED)
        self.assertEqual(tests["pkg.e"].classification, FLAKY)

        self.assertEqual(tests["pkg.c"].history, "PFPF")
        self.assertEqual(tests["pkg.c"].transitions, 3)
        self.assertEqual(tests["pkg.d"].transitions, 1)
        self.assertEqual(tests["pkg.a"].pass_rate, Fraction(1))
        self.assertEqual(tests["pkg.b"].pass_rate, Fraction(0))
        self.assertEqual(tests["pkg.e"].pass_rate, Fraction(3, 4))
        self.assertEqual(tests["pkg.a"].duration_p95, 4.0)

    def test_single_failing_run_is_stable_fail(self) -> None:
        tests = self._by_id([_report({"t": (FAILED, "1")})])
        self.assertEqual(tests["pkg.t"].classification, STABLE_FAIL)

    def test_skipped_and_absent_runs_are_ignored(self) -> None:
        runs = [
            _report({"t": (PASSED, "1"), "s": (SKIPPED, "0")}),
            _report({"t": (SKIPPED, "0"), "s": (SKIPPED, "0")}),
            _report({}),
            _report({"t": (FAILED, "5")}),
        ]
        report = analyze_junit_runs(runs)
        (test,) = report.tests
        self.assertEqual(test.identifier, "pkg.t")
        self.assertEqual(test.history, "PS-F")
        self.assertEqual(test.classification, NEWLY_REGRESSED)
        self.assertEqual((test.passes, test.failures, test.skips), (1, 1, 1))
        self.assertEqual(test.pass_rate, Fraction(1, 2))
        self.assertEqual(test.duration_p95, 5.0)
        self.assertEqual(report.never_executed, ("pkg.s",))

    def test_recovery_after_failure_is_flaky(self) -> None:
        tests = self._by_id([_report({"t": (FAILED, "1")}),
                             _report({"t": (PASSED, "1")})])
        self.assertEqual(tests["pkg.t"].classification, FLAKY)

    def test_duration_p95_nearest_rank(self) -> None:
        runs = [
            {"t": CaseResult("t", PASSED, float(seconds))}
            for seconds in range(20, 0, -1)
        ]
        (test,) = classify_runs(runs).tests
        self.assertEqual(test.duration_p95, 19.0)

    def test_empty_inputs(self) -> None:
        for runs in ([], [_report({})], ["<testsuites/>", "<testsuite/>"]):
            with self.subTest(runs=runs):
                report = analyze_junit_runs(runs)
                self.assertEqual(report.tests, ())
                self.assertEqual(report.never_executed, ())

    def test_ranking_by_transitions_then_failures(self) -> None:
        runs = [
            _report({"few": (PASSED, "1"), "many": (FAILED, "1"),
                     "flip": (PASSED, "1"), "ok": (PASSED, "1")}),
            _report({"few": (FAILED, "1"), "many": (FAILED, "1"),
                     "flip": (FAILED, "1"), "ok": (PASSED, "1")}),
            _report({"few": (FAILED, "1"), "many": (FAILED, "1"),
                     "flip": (PASSED, "1"), "ok": (PASSED, "1")}),
        ]
        report = analyze_junit_runs(runs)
        self.assertEqual(
            [t.identifier for t in report.tests],
            ["pkg.flip", "pkg.few", "pkg.many", "pkg.ok"],
        )


class RenderTest(unittest.TestCase):
    RUNS = [
        _report({"b": (PASSED, "0.2"), "a": (FAILED, "0.1"), "s": (SKIPPED, "0")}),
        _report({"b": (FAILED, "0.4"), "a": (FAILED, "0.3"), "s": (SKIPPED, "0")}),
        _report({"b": (PASSED, "0.3"), "a": (FAILED, "0.2"), "s": (SKIPPED, "0")}),
    ]

    def test_json_is_deterministic_and_sorted(self) -> None:
        rendered = render_json(analyze_junit_runs(self.RUNS))
        reversed_input = [
            _report({"s": (SKIPPED, "0"), "a": (FAILED, "0.1"), "b": (PASSED, "0.2")}),
            _report({"s": (SKIPPED, "0"), "a": (FAILED, "0.3"), "b": (FAILED, "0.4")}),
            _report({"s": (SKIPPED, "0"), "a": (FAILED, "0.2"), "b": (PASSED, "0.3")}),
        ]
        self.assertEqual(rendered, render_json(analyze_junit_runs(reversed_input)))

        payload = json.loads(rendered)
        self.assertEqual(
            payload["counts"],
            {FLAKY: 1, NEWLY_REGRESSED: 0, STABLE_FAIL: 1, STABLE_PASS: 0},
        )
        self.assertEqual(payload["never_executed"], ["pkg.s"])
        self.assertEqual(payload["run_count"], 3)
        self.assertEqual(
            payload["tests"][0],
            {
                "classification": FLAKY,
                "duration_p95": 0.4,
                "executed": 3,
                "failures": 1,
                "history": "PFP",
                "identifier": "pkg.b",
                "pass_rate": "2/3",
                "passes": 2,
                "skips": 0,
                "transitions": 2,
            },
        )
        self.assertEqual(payload["tests"][1]["identifier"], "pkg.a")
        self.assertEqual(payload["tests"][1]["pass_rate"], "0/3")
        self.assertNotIn("hunter2", rendered)

    def test_markdown_table(self) -> None:
        rendered = render_markdown(analyze_junit_runs(self.RUNS))
        self.assertEqual(
            rendered,
            "# Flaky test triage (3 runs)\n"
            "\n"
            "| Rank | Test | Classification | History | Transitions "
            "| Failures | Pass rate | p95 (s) |\n"
            "| ---: | --- | --- | --- | ---: | ---: | ---: | ---: |\n"
            "| 1 | `pkg.b` | flaky | `PFP` | 2 | 1 | 2/3 (66.67%) | 0.400 |\n"
            "| 2 | `pkg.a` | stable_fail | `FFF` | 0 | 3 | 0/3 (0.00%) | 0.300 |\n"
            "\n"
            "Never executed (skipped or absent in every run):\n"
            "\n"
            "- `pkg.s`\n",
        )

    def test_markdown_for_empty_report(self) -> None:
        rendered = render_markdown(analyze_junit_runs([]))
        self.assertEqual(rendered.count("\n| "), 2)  # header and separator only


if __name__ == "__main__":
    unittest.main()
