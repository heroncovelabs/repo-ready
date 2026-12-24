import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d24a6_037 import (
    ABSENT,
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    TestResult,
    analyze_junit_runs,
    classify_runs,
    parse_junit_xml,
    render_json,
    render_markdown,
)


def _case(name: str, outcome: str, time: str = "0.1") -> str:
    body = {PASSED: "", FAILED: "<failure/>", SKIPPED: "<skipped/>"}[outcome]
    return f'<testcase classname="pkg" name="{name}" time="{time}">{body}</testcase>'


def _report(*cases: str) -> str:
    return f'<testsuites><testsuite name="s">{"".join(cases)}</testsuite></testsuites>'


class TestParseJunitXml(unittest.TestCase):
    def test_parses_outcomes_and_durations(self) -> None:
        xml = _report(
            _case("a", PASSED, "1.5"),
            _case("b", FAILED),
            '<testcase classname="pkg" name="c"><error/></testcase>',
            _case("d", SKIPPED),
        )
        self.assertEqual(
            parse_junit_xml(xml),
            (
                TestResult("pkg.a", PASSED, 1.5),
                TestResult("pkg.b", FAILED, 0.1),
                TestResult("pkg.c", FAILED, 0.0),
                TestResult("pkg.d", SKIPPED, 0.1),
            ),
        )

    def test_empty_suites_yield_no_results(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), ())
        self.assertEqual(parse_junit_xml('<testsuite name="s" tests="0"></testsuite>'), ())

    def test_rejects_entity_payloads(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE t [<!ENTITY x "boom">]><testsuites>&x;</testsuites>',
            '<!doctype testsuites SYSTEM "file:///etc/passwd"><testsuites/>',
            '<testsuites><!ENTITY x "y"></testsuites>',
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaisesRegex(ValueError, "DOCTYPE or ENTITY"):
                    parse_junit_xml(payload)

    def test_rejects_malformed_and_unexpected_input(self) -> None:
        for bad in ["", "<testsuites>", "<html/>", _report(_case("a", PASSED, "-1"))]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_junit_xml(bad)
        with self.assertRaises(TypeError):
            parse_junit_xml(b"<testsuites/>")  # type: ignore[arg-type]


def _runs(*histories: str) -> list[str]:
    """Build one report per run; history chars are P, F, S or - (absent)."""
    codes = {"P": PASSED, "F": FAILED, "S": SKIPPED}
    return [
        _report(
            *(
                _case(f"t{n}", codes[history[index]])
                for n, history in enumerate(histories)
                if history[index] != "-"
            )
        )
        for index in range(len(histories[0]))
    ]


class TestClassifyRuns(unittest.TestCase):
    def _classify(self, *histories: str) -> dict:
        report = analyze_junit_runs(_runs(*histories))
        return {test.test_id: test for test in report.tests}

    def test_multi_run_transitions(self) -> None:
        tests = self._classify("PPPP", "FFFF", "PPFF", "PFPF", "FFPP", "PPPF")
        self.assertEqual(
            {test_id: test.classification for test_id, test in tests.items()},
            {
                "pkg.t0": STABLE_PASS,
                "pkg.t1": STABLE_FAIL,
                "pkg.t2": NEWLY_REGRESSED,
                "pkg.t3": FLAKY,
                "pkg.t4": FLAKY,
                "pkg.t5": NEWLY_REGRESSED,
            },
        )
        self.assertEqual(tests["pkg.t3"].flips, 3)
        self.assertEqual(tests["pkg.t3"].pass_rate, Fraction(1, 2))
        self.assertEqual(tests["pkg.t5"].pass_rate, Fraction(3, 4))

    def test_skipped_and_absent_runs_are_ignored(self) -> None:
        tests = self._classify("PSP-", "SFS-", "PSFP")
        self.assertEqual(tests["pkg.t0"].classification, STABLE_PASS)
        self.assertEqual(tests["pkg.t0"].history, (PASSED, SKIPPED, PASSED, ABSENT))
        self.assertEqual(tests["pkg.t0"].skipped, 1)
        self.assertEqual(tests["pkg.t1"].classification, STABLE_FAIL)
        self.assertEqual(tests["pkg.t1"].pass_rate, Fraction(0))
        self.assertEqual(tests["pkg.t2"].classification, FLAKY)
        self.assertEqual(tests["pkg.t2"].pass_rate, Fraction(2, 3))

    def test_never_executed_tests_are_listed_separately(self) -> None:
        report = analyze_junit_runs(
            [_report(_case("a", SKIPPED), _case("b", PASSED)), _report(_case("a", SKIPPED))]
        )
        self.assertEqual(report.not_executed, ("pkg.a",))
        self.assertEqual([test.test_id for test in report.tests], ["pkg.b"])

    def test_empty_runs(self) -> None:
        report = analyze_junit_runs(["<testsuites/>", "<testsuite/>"])
        self.assertEqual((report.run_count, report.tests, report.not_executed), (2, (), ()))
        self.assertEqual(classify_runs([]).run_count, 0)

    def test_duplicate_case_in_run_takes_worst_outcome(self) -> None:
        report = classify_runs(
            [[TestResult("t", PASSED, 1.0), TestResult("t", FAILED, 2.0)]]
        )
        self.assertEqual(report.tests[0].classification, STABLE_FAIL)

    def test_duration_p95_uses_nearest_rank(self) -> None:
        runs = [[TestResult("t", PASSED, float(seconds))] for seconds in range(1, 21)]
        runs.append([TestResult("t", SKIPPED, 999.0)])
        report = classify_runs(runs)
        self.assertEqual(report.tests[0].duration_p95, 19.0)

    def test_ranking_by_flakiness_then_failures(self) -> None:
        report = analyze_junit_runs(_runs("PPPP", "FFFF", "PFPF", "PPFF", "FPFP", "PPPF"))
        self.assertEqual(
            [test.test_id for test in report.tests],
            ["pkg.t2", "pkg.t4", "pkg.t3", "pkg.t5", "pkg.t1", "pkg.t0"],
        )


class TestRendering(unittest.TestCase):
    def setUp(self) -> None:
        self.report = analyze_junit_runs(
            [
                _report(_case("a|b", PASSED), _case("c", PASSED, "2"), _case("s", SKIPPED)),
                _report(_case("a|b", FAILED), _case("c", PASSED, "3")),
                _report(_case("a|b", PASSED), _case("c", FAILED, "4")),
            ]
        )

    def test_json_is_sorted_and_deterministic(self) -> None:
        rendered = render_json(self.report)
        self.assertEqual(rendered, render_json(self.report))
        payload = json.loads(rendered)
        self.assertEqual(list(payload), sorted(payload))
        self.assertEqual(payload["not_executed"], ["pkg.s"])
        self.assertEqual(
            payload["summary"],
            {FLAKY: 1, NEWLY_REGRESSED: 1, STABLE_FAIL: 0, STABLE_PASS: 0},
        )
        first, second = payload["tests"]
        self.assertEqual(
            first,
            {
                "classification": FLAKY,
                "duration_p95_s": 0.1,
                "failed": 1,
                "flips": 2,
                "history": [PASSED, FAILED, PASSED],
                "passed": 2,
                "pass_rate": "2/3",
                "rank": 1,
                "skipped": 0,
                "test_id": "pkg.a|b",
            },
        )
        self.assertEqual((second["test_id"], second["duration_p95_s"]), ("pkg.c", 4.0))

    def test_markdown_table(self) -> None:
        self.assertEqual(
            render_markdown(self.report),
            "# Flaky test triage (3 runs)\n"
            "\n"
            "| Rank | Test | Classification | Pass rate | Failed | Flips | p95 (s) |\n"
            "| ---: | --- | --- | ---: | ---: | ---: | ---: |\n"
            "| 1 | pkg.a\\|b | flaky | 2/3 (66.67%) | 1 | 2 | 0.100 |\n"
            "| 2 | pkg.c | newly_regressed | 2/3 (66.67%) | 1 | 1 | 4.000 |\n"
            "\n"
            "Not executed in any run:\n"
            "\n"
            "- pkg.s\n",
        )


if __name__ == "__main__":
    unittest.main()
