import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d25o6b_155 import (
    CaseRun,
    analyze_runs,
    parse_junit_run,
    report_to_json,
    report_to_markdown,
)


def suite(*cases: str) -> str:
    return "<testsuites><testsuite>" + "".join(cases) + "</testsuite></testsuites>"


def ok(name: str, time: str = "1.0") -> str:
    return f'<testcase classname="m" name="{name}" time="{time}"/>'


def bad(name: str, time: str = "1.0") -> str:
    return f'<testcase classname="m" name="{name}" time="{time}"><failure/></testcase>'


def skip(name: str) -> str:
    return f'<testcase classname="m" name="{name}"><skipped/></testcase>'


def by_id(report, identifier):
    matches = [h for h in report.histories if h.identifier == identifier]
    assert len(matches) == 1, identifier
    return matches[0]


class TestParseJunitRun(unittest.TestCase):
    def test_statuses_and_durations(self) -> None:
        cases = parse_junit_run(suite(ok("a", "0.5"), bad("b", "2"), skip("c")))
        self.assertEqual(
            cases,
            (
                CaseRun("m.a", "passed", 0.5),
                CaseRun("m.b", "failed", 2.0),
                CaseRun("m.c", "skipped", 0.0),
            ),
        )

    def test_missing_time_is_zero(self) -> None:
        cases = parse_junit_run('<testsuite><testcase name="x"/></testsuite>')
        self.assertEqual(cases[0].duration, 0.0)

    def test_empty_inputs(self) -> None:
        self.assertEqual(parse_junit_run(""), ())
        self.assertEqual(parse_junit_run("  \n"), ())
        self.assertEqual(parse_junit_run("<testsuites/>"), ())
        self.assertEqual(parse_junit_run("<testsuites><testsuite/></testsuites>"), ())

    def test_doctype_is_rejected(self) -> None:
        xml = (
            '<!DOCTYPE t [<!ENTITY xxe SYSTEM "file:///etc/passwd">]>'
            '<testsuite><testcase name="&xxe;"/></testsuite>'
        )
        with self.assertRaisesRegex(ValueError, "DOCTYPE"):
            parse_junit_run(xml)

    def test_entity_bomb_is_rejected_after_prolog(self) -> None:
        xml = (
            '<?xml version="1.0"?><!-- c -->'
            '<!DOCTYPE t [<!ENTITY a "aa"><!ENTITY b "&a;&a;">]>'
            "<testsuite><testcase name='&b;'/></testsuite>"
        )
        with self.assertRaisesRegex(ValueError, "DOCTYPE"):
            parse_junit_run(xml)

    def test_malformed_xml_is_rejected_without_content(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            parse_junit_run("<testsuite><testcase name='secret-hunter2'>")
        self.assertNotIn("hunter2", str(ctx.exception))

    def test_invalid_time_is_rejected(self) -> None:
        for value in ("abc", "-1", "nan", "inf"):
            xml = f'<testsuite><testcase name="x" time="{value}"/></testsuite>'
            with self.assertRaises(ValueError):
                parse_junit_run(xml)

    def test_non_string_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_junit_run(b"<testsuite/>")  # type: ignore[arg-type]


class TestAnalyzeTransitions(unittest.TestCase):
    def test_stable_pass_and_stable_fail(self) -> None:
        report = analyze_runs(
            [suite(ok("p"), bad("f")), suite(ok("p"), bad("f"))]
        )
        self.assertEqual(report.run_count, 2)
        p = by_id(report, "m.p")
        f = by_id(report, "m.f")
        self.assertEqual(p.classification, "stable_pass")
        self.assertEqual(f.classification, "stable_fail")
        self.assertEqual(p.pass_rate, Fraction(1, 1))
        self.assertEqual(p.flakiness, Fraction(0, 2))
        self.assertEqual(f.pass_rate, Fraction(0, 1))

    def test_newly_regressed_when_failing_from_some_run_onwards(self) -> None:
        report = analyze_runs(
            [suite(ok("r")), suite(ok("r")), suite(bad("r")), suite(bad("r"))]
        )
        history = by_id(report, "m.r")
        self.assertEqual(history.classification, "newly_regressed")
        self.assertEqual(history.passed, 2)
        self.assertEqual(history.failed, 2)
        self.assertEqual(history.pass_rate, Fraction(1, 2))
        self.assertEqual(history.flakiness, Fraction(2, 4))

    def test_single_failing_latest_run_is_regressed(self) -> None:
        report = analyze_runs([suite(ok("r")), suite(bad("r"))])
        self.assertEqual(by_id(report, "m.r").classification, "newly_regressed")

    def test_recovered_test_is_flaky(self) -> None:
        report = analyze_runs([suite(bad("x")), suite(ok("x"))])
        history = by_id(report, "m.x")
        self.assertEqual(history.classification, "flaky")
        self.assertEqual(history.flakiness, Fraction(1, 2))

    def test_fail_then_pass_then_fail_is_flaky_not_regressed(self) -> None:
        report = analyze_runs(
            [suite(ok("x")), suite(bad("x")), suite(ok("x")), suite(bad("x"))]
        )
        self.assertEqual(by_id(report, "m.x").classification, "flaky")

    def test_pass_fail_pass_is_flaky(self) -> None:
        report = analyze_runs([suite(ok("x")), suite(bad("x")), suite(ok("x"))])
        history = by_id(report, "m.x")
        self.assertEqual(history.classification, "flaky")
        self.assertEqual(history.pass_rate, Fraction(2, 3))
        self.assertEqual(history.flakiness, Fraction(1, 3))

    def test_test_that_only_failed_once_is_stable_fail_when_alone(self) -> None:
        report = analyze_runs([suite(bad("x"))])
        self.assertEqual(by_id(report, "m.x").classification, "stable_fail")


class TestSkippedAndAbsent(unittest.TestCase):
    def test_skipped_runs_do_not_count_as_executed(self) -> None:
        report = analyze_runs(
            [suite(ok("s")), suite(skip("s")), suite(ok("s"))]
        )
        history = by_id(report, "m.s")
        self.assertEqual(history.runs_executed, 2)
        self.assertEqual(history.skipped_runs, 1)
        self.assertEqual(history.pass_rate, Fraction(1, 1))
        self.assertEqual(history.classification, "stable_pass")

    def test_absent_runs_are_ignored(self) -> None:
        report = analyze_runs([suite(bad("a")), suite(ok("b")), suite(bad("a"))])
        self.assertEqual(by_id(report, "m.a").runs_executed, 2)
        self.assertEqual(by_id(report, "m.a").skipped_runs, 0)
        self.assertEqual(by_id(report, "m.b").runs_executed, 1)

    def test_test_only_skipped_is_omitted(self) -> None:
        report = analyze_runs([suite(skip("only")), suite(skip("only"))])
        self.assertEqual(report.histories, ())
        self.assertEqual(report.run_count, 2)

    def test_duplicate_identifier_in_one_run_fails_if_any_copy_fails(self) -> None:
        report = analyze_runs([suite(ok("d"), bad("d"))])
        history = by_id(report, "m.d")
        self.assertEqual(history.runs_executed, 1)
        self.assertEqual(history.failed, 1)

    def test_skip_only_copy_is_skipped_run(self) -> None:
        report = analyze_runs([suite(ok("d"), skip("d")), suite(skip("d"))])
        history = by_id(report, "m.d")
        self.assertEqual(history.runs_executed, 1)
        self.assertEqual(history.skipped_runs, 1)


class TestEmptyAndDuration(unittest.TestCase):
    def test_no_runs(self) -> None:
        report = analyze_runs([])
        self.assertEqual(report.run_count, 0)
        self.assertEqual(report.histories, ())
        self.assertEqual(
            report.counts(),
            {"flaky": 0, "newly_regressed": 0, "stable_fail": 0, "stable_pass": 0},
        )

    def test_empty_suites(self) -> None:
        report = analyze_runs(["<testsuites/>", "", suite()])
        self.assertEqual(report.run_count, 3)
        self.assertEqual(report.histories, ())

    def test_p95_nearest_rank(self) -> None:
        durations = [str(v) for v in range(1, 21)]  # 1..20 seconds
        runs = [suite(ok("t", d)) for d in durations]
        history = by_id(analyze_runs(runs), "m.t")
        self.assertEqual(history.duration_p95, 19.0)

    def test_p95_single_run(self) -> None:
        history = by_id(analyze_runs([suite(ok("t", "0.25"))]), "m.t")
        self.assertEqual(history.duration_p95, 0.25)

    def test_invalid_inputs(self) -> None:
        with self.assertRaises(TypeError):
            analyze_runs("<testsuite/>")
        with self.assertRaises(TypeError):
            analyze_runs([suite(ok("a")), None])  # type: ignore[list-item]


class TestRanking(unittest.TestCase):
    def test_sorted_by_flakiness_then_failures_then_name(self) -> None:
        runs = [
            suite(bad("z"), ok("a"), bad("q")),
            suite(ok("z"), ok("a"), bad("q")),
            suite(bad("z"), ok("a"), bad("q")),
        ]
        report = analyze_runs(runs)
        self.assertEqual(
            [h.identifier for h in report.histories], ["m.z", "m.q", "m.a"]
        )
        self.assertEqual(
            report.counts(),
            {"flaky": 1, "newly_regressed": 0, "stable_fail": 1, "stable_pass": 1},
        )


class TestRendering(unittest.TestCase):
    def setUp(self) -> None:
        self.report = analyze_runs(
            [suite(ok("p", "0.5"), bad("f")), suite(ok("p", "1.5"), ok("f"))]
        )

    def test_json_is_deterministic_and_exact(self) -> None:
        text = report_to_json(self.report)
        self.assertEqual(text, report_to_json(self.report))
        data = json.loads(text)
        self.assertEqual(data["run_count"], 2)
        self.assertEqual(data["tests"][0]["identifier"], "m.f")
        self.assertEqual(data["tests"][0]["classification"], "flaky")
        self.assertEqual(data["tests"][0]["pass_rate"], "1/2")
        self.assertEqual(data["tests"][0]["flakiness"], "1/2")
        self.assertEqual(data["tests"][1]["identifier"], "m.p")
        self.assertEqual(data["tests"][1]["classification"], "stable_pass")
        self.assertEqual(data["tests"][1]["duration_p95"], 1.5)
        self.assertEqual(text, json.dumps(data, sort_keys=True, indent=2) + "\n")

    def test_markdown_table_rows_in_rank_order(self) -> None:
        lines = report_to_markdown(self.report).splitlines()
        self.assertEqual(lines[0], "# Flaky test triage (2 runs)")
        self.assertIn("| 1 | m.f | flaky | 2 | 1 | 1 | 0 | 1/2 | 1/2 | 1.000 |", lines)
        self.assertIn("| 2 | m.p | stable_pass | 2 | 2 | 0 | 0 | 1/1 | 0/1 | 1.500 |", lines)

    def test_markdown_escapes_pipes(self) -> None:
        report = analyze_runs([suite('<testcase name="a|b"/>')])
        self.assertIn("| 1 | a\\|b | stable_pass |", report_to_markdown(report))

    def test_empty_report_renders(self) -> None:
        report = analyze_runs([])
        self.assertEqual(report_to_markdown(report).count("\n"), 4)
        self.assertEqual(json.loads(report_to_json(report))["tests"], [])


if __name__ == "__main__":
    unittest.main()
