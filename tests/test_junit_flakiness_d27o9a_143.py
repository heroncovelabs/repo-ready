import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d27o9a_143 import (
    FAILED,
    PASSED,
    SKIPPED,
    CaseResult,
    JUnitParseError,
    TestStats,
    analyze_reports,
    classify_runs,
    parse_junit_xml,
    render_json,
    render_markdown,
)


def _report(*cases: str) -> str:
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<testsuites><testsuite name="suite">'
        + "".join(cases)
        + "</testsuite></testsuites>"
    )


def _pass(name: str, time: str = "0.1") -> str:
    return f'<testcase classname="pkg.T" name="{name}" time="{time}"/>'


def _fail(name: str, time: str = "0.1") -> str:
    return (
        f'<testcase classname="pkg.T" name="{name}" time="{time}">'
        '<failure message="boom">trace</failure></testcase>'
    )


def _skip(name: str) -> str:
    return f'<testcase classname="pkg.T" name="{name}"><skipped/></testcase>'


class ParseTests(unittest.TestCase):
    def test_parses_outcomes_and_durations(self) -> None:
        results = parse_junit_xml(
            _report(
                _pass("a", "1.5"),
                _fail("b"),
                '<testcase classname="pkg.T" name="c"><error/></testcase>',
                _skip("d"),
            )
        )
        self.assertEqual(results["pkg.T.a"], CaseResult(PASSED, 1.5))
        self.assertEqual(results["pkg.T.b"].status, FAILED)
        self.assertEqual(results["pkg.T.c"], CaseResult(FAILED, 0.0))
        self.assertEqual(results["pkg.T.d"].status, SKIPPED)

    def test_single_testsuite_root_and_bytes(self) -> None:
        document = b'<testsuite><testcase name="solo" time="2"/></testsuite>'
        self.assertEqual(parse_junit_xml(document), {"solo": CaseResult(PASSED, 2.0)})

    def test_duplicate_case_in_one_run_keeps_worst_outcome(self) -> None:
        results = parse_junit_xml(_report(_fail("a", "0.2"), _pass("a", "0.5")))
        self.assertEqual(results["pkg.T.a"], CaseResult(FAILED, 0.5))

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), {})
        self.assertEqual(parse_junit_xml('<testsuite tests="0"></testsuite>'), {})

    def test_rejects_entity_payloads(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE t [<!ENTITY x "boom">]>'
            "<testsuites>&x;</testsuites>",
            '<!doctype testsuites SYSTEM "file:///etc/passwd"><testsuites/>',
            '<testsuites><!ENTITY x "y"></testsuites>',
            b'<!DOCTYPE a [<!ENTITY b "c">]><testsuites/>',
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaisesRegex(JUnitParseError, "DOCTYPE/ENTITY"):
                    parse_junit_xml(payload)

    def test_rejects_malformed_reports(self) -> None:
        for payload in [
            "<testsuites>",
            "<html/>",
            "<testsuite><testcase/></testsuite>",
            '<testsuite><testcase name="a" time="-1"/></testsuite>',
            '<testsuite><testcase name="a" time="nan"/></testsuite>',
            b"\xff\xfe",
        ]:
            with self.subTest(payload=payload):
                with self.assertRaises(JUnitParseError):
                    parse_junit_xml(payload)


class ClassifyTests(unittest.TestCase):
    def _classify(self, *runs: str) -> dict[str, TestStats]:
        report = analyze_reports(list(runs))
        return {stats.identifier: stats for stats in report.tests}

    def test_multi_run_transitions(self) -> None:
        stats = self._classify(
            _report(_pass("ok"), _fail("bad"), _pass("flip"), _pass("reg"), _fail("fixed")),
            _report(_pass("ok"), _fail("bad"), _fail("flip"), _pass("reg"), _pass("fixed")),
            _report(_pass("ok"), _fail("bad"), _pass("flip"), _fail("reg"), _pass("fixed")),
        )
        self.assertEqual(stats["pkg.T.ok"].classification, "stable_pass")
        self.assertEqual(stats["pkg.T.bad"].classification, "stable_fail")
        self.assertEqual(stats["pkg.T.flip"].classification, "flaky")
        self.assertEqual(stats["pkg.T.flip"].flips, 2)
        self.assertEqual(stats["pkg.T.reg"].classification, "newly_regressed")
        self.assertEqual(stats["pkg.T.fixed"].classification, "flaky")
        self.assertEqual(stats["pkg.T.flip"].pass_rate, Fraction(2, 3))
        self.assertEqual(stats["pkg.T.bad"].pass_rate, Fraction(0))

    def test_skipped_runs_are_excluded_from_rates(self) -> None:
        report = analyze_reports(
            [
                _report(_pass("a"), _skip("never")),
                _report(_skip("a"), _skip("never")),
                _report(_fail("a")),
            ]
        )
        (stats,) = report.tests
        self.assertEqual(stats.classification, "newly_regressed")
        self.assertEqual((stats.passed, stats.failed, stats.skipped), (1, 1, 1))
        self.assertEqual(stats.pass_rate, Fraction(1, 2))
        self.assertEqual(report.skipped_only, ("pkg.T.never",))

    def test_duration_p95_nearest_rank(self) -> None:
        runs = [{"t": CaseResult(PASSED, float(i))} for i in range(1, 21)]
        runs.append({"t": CaseResult(SKIPPED, 999.0)})
        (stats,) = classify_runs(runs).tests
        self.assertEqual(stats.duration_p95, 19.0)

    def test_ranking_by_flips_then_failures(self) -> None:
        report = analyze_reports(
            [
                _report(_pass("p"), _fail("f"), _pass("x"), _fail("y")),
                _report(_pass("p"), _fail("f"), _fail("x"), _pass("y")),
                _report(_pass("p"), _fail("f"), _pass("x"), _fail("y")),
            ]
        )
        order = [stats.identifier for stats in report.tests]
        self.assertEqual(order, ["pkg.T.y", "pkg.T.x", "pkg.T.f", "pkg.T.p"])

    def test_no_runs_and_empty_suites(self) -> None:
        for runs in ([], ["<testsuites/>", "<testsuite/>"]):
            with self.subTest(runs=runs):
                report = analyze_reports(runs)
                self.assertEqual(report.tests, ())
                self.assertIn("_No executed tests._", render_markdown(report))


class RenderTests(unittest.TestCase):
    RUNS = [
        _report(_pass("a|b", "0.25"), _fail("z"), _skip("s")),
        _report(_fail("a|b", "0.5"), _fail("z")),
    ]

    def test_json_is_deterministic_and_sorted(self) -> None:
        first = render_json(analyze_reports(self.RUNS))
        second = render_json(analyze_reports(list(self.RUNS)))
        self.assertEqual(first, second)
        payload = json.loads(first)
        self.assertEqual(list(payload), sorted(payload))
        self.assertEqual(payload["run_count"], 2)
        self.assertEqual(payload["skipped_only"], ["pkg.T.s"])
        self.assertEqual(
            payload["summary"],
            {"flaky": 0, "newly_regressed": 1, "stable_fail": 1, "stable_pass": 0},
        )
        self.assertEqual(
            payload["tests"][0],
            {
                "classification": "newly_regressed",
                "duration_p95": 0.5,
                "failed": 1,
                "flips": 1,
                "id": "pkg.T.a|b",
                "pass_rate": "1/2",
                "passed": 1,
                "skipped": 0,
            },
        )

    def test_markdown_table(self) -> None:
        markdown = render_markdown(analyze_reports(self.RUNS))
        lines = markdown.splitlines()
        self.assertEqual(lines[0], "# Flaky test triage (2 runs)")
        self.assertEqual(
            lines[4],
            "| 1 | pkg.T.a\\|b | newly_regressed | 50.00% | 1 | 1 | 0 | 1 | 0.500 |",
        )
        self.assertEqual(
            lines[5],
            "| 2 | pkg.T.z | stable_fail | 0.00% | 0 | 2 | 0 | 0 | 0.100 |",
        )
        self.assertIn("Never executed: `pkg.T.s`", markdown)


if __name__ == "__main__":
    unittest.main()
