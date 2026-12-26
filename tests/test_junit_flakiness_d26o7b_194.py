import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d26o7b_194 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    analyze_junit_runs,
    parse_junit_run,
    report_to_json,
    report_to_markdown,
)


def _suite(*cases: str) -> str:
    return "<testsuites><testsuite name='s'>" + "".join(cases) + "</testsuite></testsuites>"


def _ok(name: str, time: str = "0.1") -> str:
    return f"<testcase classname='pkg' name='{name}' time='{time}'/>"


def _fail(name: str, time: str = "0.1") -> str:
    return f"<testcase classname='pkg' name='{name}' time='{time}'><failure message='x'/></testcase>"


def _skip(name: str) -> str:
    return f"<testcase classname='pkg' name='{name}' time='0'><skipped/></testcase>"


class ParseTests(unittest.TestCase):
    def test_parses_statuses_and_durations(self) -> None:
        xml = _suite(
            _ok("a", "1.5"),
            _fail("b"),
            "<testcase classname='pkg' name='c'><error/></testcase>",
            _skip("d"),
        )
        results = parse_junit_run(xml)
        self.assertEqual(
            [(r.identifier, r.status) for r in results],
            [("pkg.a", PASSED), ("pkg.b", FAILED), ("pkg.c", FAILED), ("pkg.d", SKIPPED)],
        )
        self.assertEqual(results[0].duration, 1.5)
        self.assertEqual(results[2].duration, 0.0)

    def test_bare_testsuite_root(self) -> None:
        results = parse_junit_run("<testsuite>" + _ok("a") + "</testsuite>")
        self.assertEqual([r.identifier for r in results], ["pkg.a"])

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_run("<testsuites/>"), ())
        self.assertEqual(parse_junit_run("<testsuite tests='0'></testsuite>"), ())

    def test_rejects_entity_payloads(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE t [<!ENTITY x "boom">]><testsuites>&x;</testsuites>',
            '<!DOCTYPE testsuites SYSTEM "file:///etc/passwd"><testsuites/>',
            '<!doctype testsuites><testsuites/>',
            '<testsuites><!ENTITY x "y"></testsuites>',
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaisesRegex(ValueError, "DOCTYPE or ENTITY"):
                    parse_junit_run(payload)

    def test_rejects_malformed_and_unexpected_input(self) -> None:
        with self.assertRaisesRegex(ValueError, "malformed"):
            parse_junit_run("<testsuites>")
        with self.assertRaisesRegex(ValueError, "malformed"):
            parse_junit_run("")
        with self.assertRaisesRegex(ValueError, "root"):
            parse_junit_run("<html/>")
        with self.assertRaisesRegex(ValueError, "invalid time"):
            parse_junit_run(_suite(_ok("a", "-1")))
        with self.assertRaises(TypeError):
            parse_junit_run(b"<testsuites/>")  # type: ignore[arg-type]


class AnalyzeTests(unittest.TestCase):
    def test_multi_run_transitions(self) -> None:
        runs = [
            _suite(_ok("steady"), _fail("broken"), _ok("regress"), _ok("flip"), _fail("fixed")),
            _suite(_ok("steady"), _fail("broken"), _ok("regress"), _fail("flip"), _ok("fixed")),
            _suite(_ok("steady"), _fail("broken"), _fail("regress"), _ok("flip"), _ok("fixed")),
            _suite(_ok("steady"), _fail("broken"), _fail("regress"), _fail("flip"), _ok("fixed")),
        ]
        report = analyze_junit_runs(runs)
        by_id = {t.identifier: t for t in report.tests}
        self.assertEqual(by_id["pkg.steady"].classification, STABLE_PASS)
        self.assertEqual(by_id["pkg.broken"].classification, STABLE_FAIL)
        self.assertEqual(by_id["pkg.regress"].classification, NEWLY_REGRESSED)
        self.assertEqual(by_id["pkg.flip"].classification, FLAKY)
        self.assertEqual(by_id["pkg.fixed"].classification, FLAKY)
        self.assertEqual(by_id["pkg.flip"].transitions, 3)
        self.assertEqual(by_id["pkg.regress"].pass_rate, Fraction(1, 2))
        self.assertEqual(by_id["pkg.fixed"].pass_rate, Fraction(3, 4))
        self.assertEqual(by_id["pkg.broken"].pass_rate, Fraction(0))
        self.assertEqual(
            [t.identifier for t in report.tests],
            ["pkg.flip", "pkg.regress", "pkg.fixed", "pkg.broken", "pkg.steady"],
        )

    def test_failing_once_in_middle_is_flaky(self) -> None:
        report = analyze_junit_runs([_suite(_ok("t")), _suite(_fail("t")), _suite(_ok("t"))])
        self.assertEqual(report.tests[0].classification, FLAKY)

    def test_skipped_runs_are_ignored(self) -> None:
        runs = [
            _suite(_ok("t"), _skip("never")),
            _suite(_skip("t"), _skip("never")),
            _suite(_fail("t"), _skip("never")),
        ]
        report = analyze_junit_runs(runs)
        self.assertEqual(report.skipped_only, ("pkg.never",))
        (stats,) = report.tests
        self.assertEqual(stats.classification, NEWLY_REGRESSED)
        self.assertEqual((stats.passed, stats.failed, stats.skipped), (1, 1, 1))
        self.assertEqual(stats.pass_rate, Fraction(1, 2))

    def test_absent_test_is_not_counted(self) -> None:
        report = analyze_junit_runs([_suite(_ok("a")), _suite(_ok("b")), _suite(_ok("a"))])
        by_id = {t.identifier: t for t in report.tests}
        self.assertEqual(by_id["pkg.a"].executed, 2)
        self.assertEqual(by_id["pkg.b"].executed, 1)

    def test_duplicate_case_in_run_keeps_failure(self) -> None:
        report = analyze_junit_runs([_suite(_ok("t"), _fail("t"))])
        self.assertEqual(report.tests[0].classification, STABLE_FAIL)

    def test_duration_p95_nearest_rank(self) -> None:
        times = [str(i) for i in range(1, 21)]
        report = analyze_junit_runs([_suite(_ok("t", t)) for t in times])
        self.assertEqual(report.tests[0].duration_p95, 19.0)
        single = analyze_junit_runs([_suite(_ok("t", "2.5"))])
        self.assertEqual(single.tests[0].duration_p95, 2.5)

    def test_empty_runs(self) -> None:
        report = analyze_junit_runs(["<testsuites/>", "<testsuite/>"])
        self.assertEqual(report.run_count, 2)
        self.assertEqual(report.tests, ())
        self.assertEqual(analyze_junit_runs([]).tests, ())


class RenderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.runs = [
            _suite(_ok("b|pipe"), _ok("a"), _skip("s")),
            _suite(_fail("b|pipe"), _ok("a"), _skip("s")),
            _suite(_ok("b|pipe"), _fail("a"), _skip("s")),
        ]

    def test_json_is_deterministic_and_sorted(self) -> None:
        text = report_to_json(analyze_junit_runs(self.runs))
        self.assertEqual(text, report_to_json(analyze_junit_runs(self.runs)))
        payload = json.loads(text)
        self.assertEqual(text, json.dumps(payload, indent=2, sort_keys=True) + "\n")
        self.assertEqual(payload["run_count"], 3)
        self.assertEqual(payload["skipped_only"], ["pkg.s"])
        self.assertEqual(
            payload["summary"],
            {FLAKY: 1, NEWLY_REGRESSED: 1, STABLE_FAIL: 0, STABLE_PASS: 0},
        )
        first, second = payload["tests"]
        self.assertEqual((first["rank"], first["identifier"]), (1, "pkg.b|pipe"))
        self.assertEqual(first["pass_rate"], "2/3")
        self.assertEqual(first["pass_rate_percent"], 66.67)
        self.assertEqual((second["identifier"], second["classification"]), ("pkg.a", NEWLY_REGRESSED))

    def test_markdown_table(self) -> None:
        text = report_to_markdown(analyze_junit_runs(self.runs))
        lines = text.splitlines()
        self.assertEqual(lines[0], "# Flaky test triage (3 runs)")
        self.assertIn(
            "| 1 | pkg.b\\|pipe | flaky | 2/3 (66.67%) | 1 | 2 | 0 | 0.100 |", lines
        )
        self.assertIn(
            "| 2 | pkg.a | newly_regressed | 2/3 (66.67%) | 1 | 1 | 0 | 0.100 |", lines
        )
        self.assertEqual(lines[-1], "- pkg.s")

    def test_markdown_empty(self) -> None:
        text = report_to_markdown(analyze_junit_runs(["<testsuites/>"]))
        self.assertIn("No executed tests.", text)


if __name__ == "__main__":
    unittest.main()
