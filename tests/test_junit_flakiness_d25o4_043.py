import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d25o4_043 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    JUnitParseError,
    TestOutcome,
    classify_runs,
    parse_junit_xml,
    render_json,
    render_markdown,
)


def _suite(*cases: str) -> str:
    return f'<testsuites><testsuite name="s">{"".join(cases)}</testsuite></testsuites>'


def _case(name: str, outcome: str = PASSED, time: str = "1.0") -> str:
    body = {PASSED: "", FAILED: "<failure message='boom'/>", SKIPPED: "<skipped/>"}[outcome]
    return f'<testcase classname="pkg.T" name="{name}" time="{time}">{body}</testcase>'


def _runs(*histories: str) -> list[list[TestOutcome]]:
    """Build runs from per-test strings of P/F/S/- (one character per run)."""
    symbols = {"P": PASSED, "F": FAILED, "S": SKIPPED}
    runs: list[list[TestOutcome]] = [[] for _ in histories[0]]
    for index, history in enumerate(histories):
        for run, symbol in zip(runs, history):
            if symbol != "-":
                run.append(TestOutcome(f"t{index}", symbols[symbol], 1.0))
    return runs


class ParseJUnitXmlTests(unittest.TestCase):
    def test_parses_outcomes_ids_and_durations(self) -> None:
        xml = _suite(
            _case("ok", PASSED, "0.5"),
            _case("bad", FAILED, "2"),
            _case("skip", SKIPPED),
            '<testcase name="err"><error/></testcase>',
        )
        self.assertEqual(
            parse_junit_xml(xml),
            [
                TestOutcome("pkg.T::ok", PASSED, 0.5),
                TestOutcome("pkg.T::bad", FAILED, 2.0),
                TestOutcome("pkg.T::skip", SKIPPED, 1.0),
                TestOutcome("err", FAILED, 0.0),
            ],
        )

    def test_accepts_bare_testsuite_and_utf8_bytes(self) -> None:
        xml = '<?xml version="1.0" encoding="UTF-8"?><testsuite>' + _case("ok") + "</testsuite>"
        self.assertEqual(parse_junit_xml(xml.encode("utf-8")), [TestOutcome("pkg.T::ok", PASSED, 1.0)])

    def test_empty_suites_yield_no_outcomes(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), [])
        self.assertEqual(parse_junit_xml('<testsuites><testsuite name="e"/></testsuites>'), [])

    def test_rejects_entity_and_doctype_payloads(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE t [<!ENTITY a "aaaa">]><testsuites>&a;</testsuites>',
            '<!DOCTYPE t SYSTEM "file:///etc/passwd"><testsuites/>',
            '<!doctype t><testsuites/>',
            "<testsuites><!ENTITY x 'y'></testsuites>",
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaisesRegex(JUnitParseError, "DOCTYPE and ENTITY"):
                    parse_junit_xml(payload)
                with self.assertRaises(JUnitParseError):
                    parse_junit_xml(payload.encode("utf-8"))

    def test_rejects_non_utf8_bytes(self) -> None:
        payload = '<!DOCTYPE t [<!ENTITY a "x">]><testsuites/>'.encode("utf-16")
        with self.assertRaises(JUnitParseError):
            parse_junit_xml(payload)

    def test_rejects_malformed_xml_wrong_root_and_bad_time(self) -> None:
        for payload in ("<testsuites>", "<report/>", _suite(_case("x", time="abc")), _suite(_case("x", time="-1"))):
            with self.subTest(payload=payload):
                with self.assertRaises(JUnitParseError):
                    parse_junit_xml(payload)


class ClassifyRunsTests(unittest.TestCase):
    def test_multi_run_transitions(self) -> None:
        report = classify_runs(_runs("PPPP", "FFFF", "PPFF", "PFPF", "FFPP", "PPPF"))
        statuses = {test.test_id: test.status for test in report.tests}
        self.assertEqual(
            statuses,
            {
                "t0": STABLE_PASS,
                "t1": STABLE_FAIL,
                "t2": NEWLY_REGRESSED,
                "t3": FLAKY,
                "t4": FLAKY,
                "t5": NEWLY_REGRESSED,
            },
        )
        self.assertEqual(report.run_count, 4)

    def test_exact_pass_and_flip_rates(self) -> None:
        test = classify_runs(_runs("PFP")).tests[0]
        self.assertEqual(test.pass_rate, Fraction(2, 3))
        self.assertEqual(test.flip_rate, Fraction(1))
        self.assertEqual((test.passes, test.failures, test.executed), (2, 1, 3))

    def test_skipped_and_missing_runs_are_ignored(self) -> None:
        report = classify_runs(_runs("PSP-P", "SSS", "FS-F"))
        by_id = {test.test_id: test for test in report.tests}
        self.assertNotIn("t1", by_id)
        self.assertEqual(by_id["t0"].status, STABLE_PASS)
        self.assertEqual(by_id["t0"].skips, 1)
        self.assertEqual(by_id["t0"].history, (PASSED, SKIPPED, PASSED, None, PASSED))
        self.assertEqual(by_id["t0"].pass_rate, Fraction(1))
        self.assertEqual(by_id["t2"].status, STABLE_FAIL)

    def test_empty_runs(self) -> None:
        self.assertEqual(classify_runs([]).tests, ())
        report = classify_runs([parse_junit_xml("<testsuites/>"), []])
        self.assertEqual(report.run_count, 2)
        self.assertEqual(report.tests, ())

    def test_duration_p95_nearest_rank(self) -> None:
        run = [[TestOutcome("t", PASSED, float(value))] for value in range(1, 21)]
        self.assertEqual(classify_runs(run).tests[0].duration_p95, 19.0)
        skipped_slow = [[TestOutcome("t", PASSED, 1.0)], [TestOutcome("t", SKIPPED, 99.0)]]
        self.assertEqual(classify_runs(skipped_slow).tests[0].duration_p95, 1.0)

    def test_duplicate_case_in_run_takes_worst_outcome(self) -> None:
        run = [TestOutcome("t", PASSED, 1.0), TestOutcome("t", FAILED, 3.0)]
        test = classify_runs([run]).tests[0]
        self.assertEqual((test.status, test.duration_p95), (STABLE_FAIL, 3.0))

    def test_ranked_by_flip_rate_then_failures_then_id(self) -> None:
        report = classify_runs(_runs("PPPP", "PPFF", "FFFF", "PFPF", "FPFP", "PPPF"))
        self.assertEqual([test.test_id for test in report.tests], ["t3", "t4", "t1", "t5", "t2", "t0"])


class RenderTests(unittest.TestCase):
    def test_json_is_deterministic_and_sorted(self) -> None:
        runs = [parse_junit_xml(_suite(_case("b"), _case("a", FAILED))), parse_junit_xml(_suite(_case("a"), _case("b")))]
        rendered = render_json(classify_runs(runs))
        self.assertEqual(rendered, render_json(classify_runs(runs)))
        payload = json.loads(rendered)
        self.assertEqual(list(payload), sorted(payload))
        self.assertEqual(payload["summary"], {FLAKY: 1, NEWLY_REGRESSED: 0, STABLE_FAIL: 0, STABLE_PASS: 1})
        self.assertEqual(
            payload["tests"][0],
            {
                "duration_p95": 1.0,
                "failures": 1,
                "flip_rate": "1",
                "history": "FP",
                "pass_rate": "1/2",
                "passes": 1,
                "rank": 1,
                "skips": 0,
                "status": FLAKY,
                "test_id": "pkg.T::a",
            },
        )
        self.assertEqual(payload["tests"][1]["test_id"], "pkg.T::b")

    def test_markdown_table(self) -> None:
        runs = [[TestOutcome("a|b", PASSED, 0.25)], [TestOutcome("a|b", FAILED, 0.5)]]
        lines = render_markdown(classify_runs(runs)).splitlines()
        self.assertEqual(lines[0], "| Rank | Test | Status | Pass rate | Failures | Flip rate | p95 (s) | History |")
        self.assertEqual(lines[2], "| 1 | `a\\|b` | newly_regressed | 1/2 (50.0%) | 1 | 1.00 | 0.500 | `PF` |")

    def test_markdown_empty_report(self) -> None:
        lines = render_markdown(classify_runs([])).splitlines()
        self.assertEqual(len(lines), 3)
        self.assertIn("no executed tests", lines[2])


if __name__ == "__main__":
    unittest.main()
