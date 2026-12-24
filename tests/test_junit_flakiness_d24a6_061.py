import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d24a6_061 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    CaseReport,
    CaseResult,
    JUnitParseError,
    classify_runs,
    parse_junit_xml,
    render_json,
    render_markdown,
)


def junit(cases: dict[str, str], time: str = "1.0") -> str:
    """Build a JUnit report where each value is passed/failed/error/skipped."""
    children = {
        "passed": "",
        "failed": "<failure message='boom'/>",
        "error": "<error message='crash'/>",
        "skipped": "<skipped/>",
    }
    body = "".join(
        f"<testcase classname='pkg.mod' name='{name}' time='{time}'>{children[outcome]}</testcase>"
        for name, outcome in cases.items()
    )
    return f"<testsuites><testsuite name='suite'>{body}</testsuite></testsuites>"


def runs_of(*sequences: dict[str, str]) -> list[list[CaseResult]]:
    return [parse_junit_xml(junit(cases)) for cases in sequences]


class TestParse(unittest.TestCase):
    def test_outcomes_and_durations(self) -> None:
        xml = (
            "<testsuites><testsuite name='s'>"
            "<testcase classname='a.B' name='ok' time='0.5'/>"
            "<testcase classname='a.B' name='bad' time='1.25'><failure/></testcase>"
            "<testcase classname='a.B' name='err'><error/></testcase>"
            "<testcase name='skip' time=''><skipped/></testcase>"
            "</testsuite></testsuites>"
        )
        self.assertEqual(
            parse_junit_xml(xml),
            [
                CaseResult("a.B::ok", PASSED, 0.5),
                CaseResult("a.B::bad", FAILED, 1.25),
                CaseResult("a.B::err", FAILED, 0.0),
                CaseResult("skip", SKIPPED, 0.0),
            ],
        )

    def test_single_testsuite_root_and_bytes(self) -> None:
        xml = b"<testsuite name='s'><testcase classname='c' name='t'/></testsuite>"
        self.assertEqual(parse_junit_xml(xml), [CaseResult("c::t", PASSED, 0.0)])

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), [])
        self.assertEqual(parse_junit_xml("<testsuites><testsuite name='e'/></testsuites>"), [])

    def test_rejects_entity_payloads(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE lolz [<!ENTITY lol "lol">]>'
            "<testsuites><testsuite name='&lol;'/></testsuites>",
            '<!DOCTYPE testsuites SYSTEM "file:///etc/passwd"><testsuites/>',
            '<!doctype testsuites><testsuites/>',
            '<testsuites><!ENTITY x "y"></testsuites>',
        ]
        for payload in payloads:
            with self.subTest(payload=payload), self.assertRaises(JUnitParseError):
                parse_junit_xml(payload)

    def test_rejects_malformed_input(self) -> None:
        payloads = [
            "<testsuites>",
            "<html/>",
            "<testsuite><testcase name='t' time='x'/></testsuite>",
            "<testsuite><testcase name='t' time='-1'/></testsuite>",
        ]
        for payload in payloads:
            with self.subTest(payload=payload), self.assertRaises(JUnitParseError):
                parse_junit_xml(payload)


class TestClassify(unittest.TestCase):
    def classify(self, *sequences: dict[str, str]) -> dict[str, CaseReport]:
        return {t.test_id: t for t in classify_runs(runs_of(*sequences)).tests}

    def test_multi_run_transitions(self) -> None:
        tests = self.classify(
            {"ok": "passed", "broken": "failed", "regress": "passed", "flip": "passed", "heal": "failed"},
            {"ok": "passed", "broken": "error", "regress": "passed", "flip": "failed", "heal": "passed"},
            {"ok": "passed", "broken": "failed", "regress": "failed", "flip": "passed", "heal": "passed"},
            {"ok": "passed", "broken": "failed", "regress": "failed", "flip": "failed", "heal": "passed"},
        )
        self.assertEqual(tests["pkg.mod::ok"].classification, STABLE_PASS)
        self.assertEqual(tests["pkg.mod::broken"].classification, STABLE_FAIL)
        self.assertEqual(tests["pkg.mod::regress"].classification, NEWLY_REGRESSED)
        self.assertEqual(tests["pkg.mod::flip"].classification, FLAKY)
        self.assertEqual(tests["pkg.mod::heal"].classification, FLAKY)
        self.assertEqual(tests["pkg.mod::flip"].flips, 3)
        self.assertEqual(tests["pkg.mod::regress"].pass_rate, Fraction(1, 2))
        self.assertEqual(tests["pkg.mod::heal"].pass_rate, Fraction(3, 4))

    def test_pass_rate_is_exact(self) -> None:
        tests = self.classify({"t": "passed"}, {"t": "failed"}, {"t": "passed"})
        self.assertEqual(tests["pkg.mod::t"].pass_rate, Fraction(2, 3))

    def test_skipped_runs_are_ignored(self) -> None:
        report = classify_runs(
            runs_of(
                {"t": "passed", "never": "skipped"},
                {"t": "skipped", "never": "skipped"},
                {"t": "passed"},
            )
        )
        (test,) = report.tests
        self.assertEqual(test.classification, STABLE_PASS)
        self.assertEqual((test.executed, test.skips, test.flips), (2, 1, 0))
        self.assertEqual(report.never_executed, ("pkg.mod::never",))

    def test_skip_between_pass_and_fail_is_regression(self) -> None:
        tests = self.classify({"t": "passed"}, {"t": "skipped"}, {"t": "failed"})
        self.assertEqual(tests["pkg.mod::t"].classification, NEWLY_REGRESSED)

    def test_retries_within_a_run_count_as_failure(self) -> None:
        run = [CaseResult("t", PASSED, 1.0), CaseResult("t", FAILED, 3.0)]
        (test,) = classify_runs([run]).tests
        self.assertEqual((test.classification, test.duration_p95), (STABLE_FAIL, 3.0))

    def test_duration_p95_nearest_rank(self) -> None:
        runs = [[CaseResult("t", PASSED, float(seconds))] for seconds in range(20, 0, -1)]
        (test,) = classify_runs(runs).tests
        self.assertEqual(test.duration_p95, 19.0)

    def test_empty_runs(self) -> None:
        report = classify_runs([parse_junit_xml("<testsuites/>")])
        self.assertEqual((report.run_count, report.tests, report.never_executed), (1, (), ()))
        self.assertEqual(json.loads(render_json(report))["tests"], [])

    def test_ranking_by_flips_then_failures_then_id(self) -> None:
        report = classify_runs(
            runs_of(
                {"b_fail": "failed", "a_fail": "failed", "regress": "passed", "flip": "passed", "ok": "passed"},
                {"b_fail": "failed", "a_fail": "failed", "regress": "passed", "flip": "failed", "ok": "passed"},
                {"b_fail": "failed", "a_fail": "passed", "regress": "failed", "flip": "passed", "ok": "passed"},
            )
        )
        self.assertEqual(
            [t.test_id.split("::")[1] for t in report.tests],
            ["flip", "a_fail", "regress", "b_fail", "ok"],
        )


class TestRender(unittest.TestCase):
    def setUp(self) -> None:
        self.report = classify_runs(
            runs_of({"z": "passed", "y": "passed", "s": "skipped"}, {"z": "failed", "y": "passed"})
        )

    def test_json_is_deterministic_and_sorted(self) -> None:
        rendered = render_json(self.report)
        self.assertEqual(rendered, render_json(self.report))
        payload = json.loads(rendered)
        self.assertEqual(list(payload), sorted(payload))
        self.assertEqual(payload["summary"], {FLAKY: 0, NEWLY_REGRESSED: 1, STABLE_FAIL: 0, STABLE_PASS: 1})
        self.assertEqual(payload["never_executed"], ["pkg.mod::s"])
        self.assertEqual(
            payload["tests"][0],
            {
                "classification": NEWLY_REGRESSED,
                "duration_p95": 1.0,
                "executed": 2,
                "failures": 1,
                "flips": 1,
                "pass_rate": "1/2",
                "passes": 1,
                "skips": 0,
                "test_id": "pkg.mod::z",
            },
        )

    def test_markdown_table(self) -> None:
        self.assertEqual(
            render_markdown(self.report),
            "| Rank | Test | Classification | Pass rate | Failures | Flips | p95 (s) |\n"
            "| ---: | --- | --- | ---: | ---: | ---: | ---: |\n"
            "| 1 | `pkg.mod::z` | newly_regressed | 1/2 | 1 | 1 | 1.000 |\n"
            "| 2 | `pkg.mod::y` | stable_pass | 2/2 | 0 | 0 | 1.000 |\n"
            "\n"
            "Never executed: `pkg.mod::s`\n",
        )

    def test_markdown_escapes_pipes(self) -> None:
        report = classify_runs([[CaseResult("a|b", PASSED, 0.0)]])
        self.assertIn("`a\\|b`", render_markdown(report))


if __name__ == "__main__":
    unittest.main()
