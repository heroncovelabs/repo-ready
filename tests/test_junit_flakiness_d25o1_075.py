import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d25o1_075 import (
    FAILED,
    PASSED,
    SKIPPED,
    CaseResult,
    JUnitParseError,
    analyze_junit_runs,
    classify_runs,
    parse_junit_xml,
    render_json,
    render_markdown,
)


def _report(*cases: str) -> str:
    body = "\n".join(cases)
    return f'<?xml version="1.0"?>\n<testsuites><testsuite name="unit">{body}</testsuite></testsuites>'


def _ok(name: str, time: str = "0.1") -> str:
    return f'<testcase classname="pkg" name="{name}" time="{time}"/>'


def _fail(name: str, time: str = "0.1") -> str:
    return f'<testcase classname="pkg" name="{name}" time="{time}"><failure message="boom"/></testcase>'


def _skip(name: str) -> str:
    return f'<testcase classname="pkg" name="{name}" time="0"><skipped/></testcase>'


class ParseJUnitXmlTest(unittest.TestCase):
    def test_parses_outcomes_and_durations(self) -> None:
        xml = _report(
            _ok("a", "1.5"),
            _fail("b"),
            '<testcase classname="pkg" name="c"><error type="E"/></testcase>',
            _skip("d"),
            '<testcase name="bare"/>',
        )
        self.assertEqual(
            parse_junit_xml(xml),
            [
                CaseResult("pkg.a", PASSED, 1.5),
                CaseResult("pkg.b", FAILED, 0.1),
                CaseResult("pkg.c", FAILED, None),
                CaseResult("pkg.d", SKIPPED, 0.0),
                CaseResult("bare", PASSED, None),
            ],
        )

    def test_single_testsuite_root(self) -> None:
        xml = '<testsuite name="s">' + _ok("a") + "</testsuite>"
        self.assertEqual(parse_junit_xml(xml), [CaseResult("pkg.a", PASSED, 0.1)])

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), [])
        self.assertEqual(
            parse_junit_xml('<testsuites><testsuite name="s" tests="0"/></testsuites>'),
            [],
        )

    def test_rejects_entity_payloads(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE x [<!ENTITY a "aaaa">]><testsuites>&a;</testsuites>',
            '<!DOCTYPE testsuites SYSTEM "file:///etc/passwd"><testsuites/>',
            '<!doctype testsuites><testsuites/>',
            '<testsuites><!ENTITY x "y"></testsuites>',
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaisesRegex(JUnitParseError, "DOCTYPE/ENTITY"):
                    parse_junit_xml(payload)

    def test_rejects_malformed_documents(self) -> None:
        for payload in ["<testsuites>", "<html/>", '<testsuites><testcase time="1"/></testsuites>']:
            with self.subTest(payload=payload):
                with self.assertRaises(JUnitParseError):
                    parse_junit_xml(payload)

    def test_rejects_invalid_time(self) -> None:
        for time in ["abc", "-1", "nan", "inf"]:
            with self.subTest(time=time):
                with self.assertRaises(JUnitParseError):
                    parse_junit_xml(_report(_ok("a", time)))


class ClassifyRunsTest(unittest.TestCase):
    def test_multi_run_transitions(self) -> None:
        runs = [
            _report(_ok("stable"), _fail("broken"), _ok("regressed"), _ok("flaky"), _fail("fixed")),
            _report(_ok("stable"), _fail("broken"), _ok("regressed"), _fail("flaky"), _ok("fixed")),
            _report(_ok("stable"), _fail("broken"), _fail("regressed"), _ok("flaky"), _ok("fixed")),
        ]
        report = analyze_junit_runs(runs)
        by_id = {t.test_id: t for t in report.tests}
        self.assertEqual(by_id["pkg.stable"].classification, "stable_pass")
        self.assertEqual(by_id["pkg.broken"].classification, "stable_fail")
        self.assertEqual(by_id["pkg.regressed"].classification, "newly_regressed")
        self.assertEqual(by_id["pkg.flaky"].classification, "flaky")
        self.assertEqual(by_id["pkg.fixed"].classification, "flaky")
        self.assertEqual(by_id["pkg.flaky"].flips, 2)
        self.assertEqual(by_id["pkg.flaky"].pass_rate, Fraction(2, 3))
        self.assertEqual(by_id["pkg.regressed"].pass_rate, Fraction(2, 3))
        self.assertEqual(by_id["pkg.broken"].pass_rate, Fraction(0))
        self.assertEqual(
            [t.test_id for t in report.tests],
            ["pkg.flaky", "pkg.fixed", "pkg.regressed", "pkg.broken", "pkg.stable"],
        )

    def test_regression_after_skip_and_absence(self) -> None:
        runs = [
            _report(_ok("a")),
            _report(_skip("a")),
            _report(),
            _report(_fail("a")),
        ]
        (test,) = analyze_junit_runs(runs).tests
        self.assertEqual(test.classification, "newly_regressed")
        self.assertEqual(test.outcomes, (PASSED, SKIPPED, "absent", FAILED))
        self.assertEqual((test.passed, test.failed, test.skipped), (1, 1, 1))
        self.assertEqual(test.pass_rate, Fraction(1, 2))

    def test_skipped_runs_do_not_affect_classification(self) -> None:
        runs = [_report(_ok("a"), _skip("never")), _report(_skip("a"), _skip("never"))]
        report = analyze_junit_runs(runs)
        (test,) = report.tests
        self.assertEqual(test.classification, "stable_pass")
        self.assertEqual(test.pass_rate, Fraction(1))
        self.assertEqual(test.duration_p95, 0.1)
        self.assertEqual(report.never_executed, ("pkg.never",))

    def test_duplicate_case_in_run_takes_worst_outcome(self) -> None:
        run = [CaseResult("t", PASSED, 1.0), CaseResult("t", FAILED, 2.0)]
        (test,) = classify_runs([run]).tests
        self.assertEqual(test.classification, "stable_fail")
        self.assertEqual(test.duration_p95, 3.0)

    def test_duration_p95_nearest_rank(self) -> None:
        runs = [[CaseResult("t", PASSED, float(i))] for i in range(1, 21)]
        (test,) = classify_runs(runs).tests
        self.assertEqual(test.duration_p95, 19.0)
        (short,) = classify_runs(runs[:3]).tests
        self.assertEqual(short.duration_p95, 3.0)

    def test_empty_inputs(self) -> None:
        report = analyze_junit_runs([])
        self.assertEqual((report.run_count, report.tests, report.never_executed), (0, (), ()))
        report = analyze_junit_runs(["<testsuites/>", "<testsuites/>"])
        self.assertEqual(report.run_count, 2)
        self.assertEqual(report.tests, ())


class RenderTest(unittest.TestCase):
    RUNS = [
        _report(_ok("b", "1.0"), _fail("a", "2.0"), _skip("z")),
        _report(_fail("b", "3.0"), _ok("a", "4.0"), _skip("z")),
    ]

    def test_json_is_deterministic_and_sorted(self) -> None:
        output = render_json(analyze_junit_runs(self.RUNS))
        self.assertEqual(output, render_json(analyze_junit_runs(self.RUNS)))
        payload = json.loads(output)
        self.assertEqual(list(payload), sorted(payload))
        self.assertEqual(payload["never_executed"], ["pkg.z"])
        self.assertEqual(
            payload["tests"][0],
            {
                "classification": "flaky",
                "duration_p95": 4.0,
                "failed": 1,
                "flips": 1,
                "history": "FP",
                "pass_rate": "1/2",
                "passed": 1,
                "skipped": 0,
                "test_id": "pkg.a",
            },
        )
        self.assertEqual(payload["tests"][1]["classification"], "newly_regressed")

    def test_markdown_table(self) -> None:
        output = render_markdown(analyze_junit_runs(self.RUNS))
        lines = output.splitlines()
        self.assertTrue(lines[0].startswith("| Rank | Test | Classification |"))
        self.assertEqual(
            lines[2], "| 1 | `pkg.a` | flaky | 1 | 1 | 1/2 (50.00%) | 4.000 | `FP` |"
        )
        self.assertEqual(
            lines[3],
            "| 2 | `pkg.b` | newly_regressed | 1 | 1 | 1/2 (50.00%) | 3.000 | `PF` |",
        )
        self.assertEqual(lines[-1], "Never executed: `pkg.z`")

    def test_markdown_escapes_pipes(self) -> None:
        report = classify_runs([[CaseResult("a|b", PASSED, None)]])
        self.assertIn("`a\\|b`", render_markdown(report))
        self.assertIn("| n/a |", render_markdown(report))


if __name__ == "__main__":
    unittest.main()
