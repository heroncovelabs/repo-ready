import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d25o5_131 import (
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
    parse_junit_xml,
    render_json,
    render_markdown,
)


def junit(*cases: str) -> str:
    body = "\n".join(cases)
    return f'<?xml version="1.0"?>\n<testsuites><testsuite name="unit">{body}</testsuite></testsuites>'


def ok(name: str, time: str = "0.1") -> str:
    return f'<testcase classname="pkg" name="{name}" time="{time}"/>'


def fail(name: str, time: str = "0.1") -> str:
    return f'<testcase classname="pkg" name="{name}" time="{time}"><failure message="boom"/></testcase>'


def skip(name: str) -> str:
    return f'<testcase classname="pkg" name="{name}" time="0"><skipped/></testcase>'


class ParseJUnitXmlTest(unittest.TestCase):
    def test_parses_outcomes_and_durations(self) -> None:
        document = junit(
            ok("a", "0.5"),
            fail("b"),
            '<testcase classname="pkg" name="c"><error type="E"/></testcase>',
            skip("d"),
            '<testcase name="bare"/>',
        )
        self.assertEqual(
            parse_junit_xml(document),
            (
                CaseResult("pkg.a", PASSED, 0.5),
                CaseResult("pkg.b", FAILED, 0.1),
                CaseResult("pkg.c", FAILED, 0.0),
                CaseResult("pkg.d", SKIPPED, 0.0),
                CaseResult("bare", PASSED, 0.0),
            ),
        )

    def test_accepts_single_testsuite_root_and_bytes(self) -> None:
        document = b'<testsuite name="s"><testcase name="t" time="1"/></testsuite>'
        self.assertEqual(parse_junit_xml(document), (CaseResult("t", PASSED, 1.0),))

    def test_empty_suites_yield_no_results(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), ())
        self.assertEqual(parse_junit_xml(junit()), ())
        report = analyze_junit_runs([junit(), "<testsuites/>"])
        self.assertEqual(report.run_count, 2)
        self.assertEqual(report.tests, ())
        self.assertEqual(json.loads(render_json(report))["tests"], [])

    def test_rejects_entity_payloads(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE r [<!ENTITY x "boom">]><testsuites>&x;</testsuites>',
            '<!DOCTYPE r SYSTEM "file:///etc/passwd"><testsuites/>',
            '<!-- c --><!doctype r><testsuites/>',
            '<testsuites><!ENTITY x "y"></testsuites>',
            '<!DOCTYPE lol [<!ENTITY a "aaaa"><!ENTITY b "&a;&a;&a;">]><testsuites>&b;</testsuites>',
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaisesRegex(JUnitParseError, "DOCTYPE and ENTITY"):
                    parse_junit_xml(payload)
                with self.assertRaises(JUnitParseError):
                    parse_junit_xml(payload.encode("utf-8"))

    def test_rejects_malformed_reports(self) -> None:
        for document in [
            "<testsuites>",
            "<report/>",
            junit('<testcase classname="pkg"/>'),
            junit(ok("a", "fast")),
            junit(ok("a", "-1")),
            junit(ok("a", "nan")),
        ]:
            with self.subTest(document=document):
                with self.assertRaises(JUnitParseError):
                    parse_junit_xml(document)


class ClassifyRunsTest(unittest.TestCase):
    def analyze(self, *runs: str):
        return {stats.test_id: stats for stats in analyze_junit_runs(list(runs)).tests}

    def test_multi_run_transitions(self) -> None:
        stats = self.analyze(
            junit(ok("steady"), fail("broken"), ok("regress"), ok("flip"), fail("fixed")),
            junit(ok("steady"), fail("broken"), ok("regress"), fail("flip"), fail("fixed")),
            junit(ok("steady"), fail("broken"), fail("regress"), ok("flip"), ok("fixed")),
            junit(ok("steady"), fail("broken"), fail("regress"), fail("flip"), ok("fixed")),
        )
        self.assertEqual(stats["pkg.steady"].classification, STABLE_PASS)
        self.assertEqual(stats["pkg.broken"].classification, STABLE_FAIL)
        self.assertEqual(stats["pkg.regress"].classification, NEWLY_REGRESSED)
        self.assertEqual(stats["pkg.flip"].classification, FLAKY)
        self.assertEqual(stats["pkg.fixed"].classification, FLAKY)
        self.assertEqual(stats["pkg.flip"].flips, 3)
        self.assertEqual(stats["pkg.regress"].flips, 1)
        self.assertEqual(stats["pkg.flip"].history, (PASSED, FAILED, PASSED, FAILED))
        self.assertEqual(stats["pkg.steady"].pass_rate, Fraction(1))
        self.assertEqual(stats["pkg.broken"].pass_rate, Fraction(0))
        self.assertEqual(stats["pkg.regress"].pass_rate, Fraction(1, 2))

    def test_regression_then_recovery_is_flaky(self) -> None:
        stats = self.analyze(junit(ok("t")), junit(fail("t")), junit(ok("t")))
        self.assertEqual(stats["pkg.t"].classification, FLAKY)
        self.assertEqual(stats["pkg.t"].pass_rate, Fraction(2, 3))

    def test_skipped_runs_are_ignored_for_classification(self) -> None:
        report = analyze_junit_runs(
            [
                junit(ok("t"), skip("never")),
                junit(skip("t"), skip("never")),
                junit(fail("t"), skip("never")),
            ]
        )
        (stats,) = report.tests
        self.assertEqual(stats.classification, NEWLY_REGRESSED)
        self.assertEqual(stats.history, (PASSED, SKIPPED, FAILED))
        self.assertEqual((stats.passed, stats.failed, stats.skipped), (1, 1, 1))
        self.assertEqual(stats.flips, 1)
        self.assertEqual(stats.pass_rate, Fraction(1, 2))
        self.assertEqual(report.skipped_only, ("pkg.never",))

    def test_tests_missing_from_a_run_use_present_runs_only(self) -> None:
        stats = self.analyze(junit(ok("t")), junit(), junit(ok("t")))
        self.assertEqual(stats["pkg.t"].classification, STABLE_PASS)
        self.assertEqual(stats["pkg.t"].history, (PASSED, PASSED))

    def test_duplicate_entries_in_one_run_take_worst_outcome(self) -> None:
        report = classify_runs(
            [[CaseResult("t", PASSED, 1.0), CaseResult("t", FAILED, 2.0)]]
        )
        (stats,) = report.tests
        self.assertEqual(stats.history, (FAILED,))
        self.assertEqual(stats.duration_p95, 3.0)

    def test_duration_p95_uses_nearest_rank(self) -> None:
        runs = [[CaseResult("t", PASSED, float(i))] for i in range(1, 21)]
        self.assertEqual(classify_runs(runs).tests[0].duration_p95, 19.0)
        runs.append([CaseResult("t", SKIPPED, 999.0)])
        self.assertEqual(classify_runs(runs).tests[0].duration_p95, 19.0)
        single = classify_runs([[CaseResult("t", PASSED, 0.25)]])
        self.assertEqual(single.tests[0].duration_p95, 0.25)


class RenderTest(unittest.TestCase):
    RUNS = [
        junit(ok("steady"), fail("broken"), ok("flip"), ok("regress"), fail("z_broken")),
        junit(ok("steady"), fail("broken"), fail("flip"), fail("regress"), fail("z_broken")),
        junit(ok("steady"), fail("broken"), ok("flip"), fail("regress"), fail("z_broken")),
    ]

    def test_ranking_by_flakiness_then_failures_then_id(self) -> None:
        report = analyze_junit_runs(self.RUNS)
        self.assertEqual(
            [stats.test_id for stats in report.tests],
            ["pkg.flip", "pkg.regress", "pkg.broken", "pkg.z_broken", "pkg.steady"],
        )

    def test_json_is_deterministic_and_sorted(self) -> None:
        first = render_json(analyze_junit_runs(self.RUNS))
        second = render_json(analyze_junit_runs(self.RUNS))
        self.assertEqual(first, second)
        payload = json.loads(first)
        self.assertEqual(list(payload), sorted(payload))
        top = payload["tests"][0]
        self.assertEqual(list(top), sorted(top))
        self.assertEqual(
            top,
            {
                "classification": FLAKY,
                "duration_p95": 0.1,
                "failed": 1,
                "flips": 2,
                "history": [PASSED, FAILED, PASSED],
                "pass_rate": 0.6667,
                "pass_rate_exact": "2/3",
                "passed": 2,
                "rank": 1,
                "skipped": 0,
                "test_id": "pkg.flip",
            },
        )

    def test_markdown_table(self) -> None:
        report = analyze_junit_runs(self.RUNS + [junit(skip("never"))])
        markdown = render_markdown(report)
        lines = markdown.splitlines()
        self.assertEqual(
            lines[0],
            "| Rank | Test | Classification | Pass rate | Passed | Failed | Skipped | Flips | p95 (s) |",
        )
        self.assertEqual(lines[2], "| 1 | `pkg.flip` | flaky | 0.6667 | 2 | 1 | 0 | 2 | 0.100 |")
        self.assertEqual(lines[3], "| 2 | `pkg.regress` | newly_regressed | 0.3333 | 1 | 2 | 0 | 1 | 0.100 |")
        self.assertEqual(lines[-1], "Skipped in every run: `pkg.never`")
        self.assertEqual(markdown, render_markdown(analyze_junit_runs(self.RUNS + [junit(skip("never"))])))

    def test_markdown_escapes_pipes(self) -> None:
        report = classify_runs([[CaseResult("a|b", PASSED, 0.0)]])
        self.assertIn("`a\\|b`", render_markdown(report))


if __name__ == "__main__":
    unittest.main()
