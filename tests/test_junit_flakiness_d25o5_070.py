import dataclasses
import json
import unittest
from decimal import Decimal
from fractions import Fraction

from repo_ready.junit_flakiness_d25o5_070 import (
    FLAKY,
    NEWLY_REGRESSED,
    STABLE_FAIL,
    STABLE_PASS,
    analyze_runs,
    parse_run,
    to_json,
    to_markdown,
)

CHILD = {
    "pass": "",
    "fail": "<failure message='m'/>",
    "skip": "<skipped/>",
}


def suite(*cases: tuple[str, str, str]) -> str:
    """Build a JUnit run from (name, 'pass'|'fail'|'skip', time) tuples."""
    body = "".join(
        f'<testcase classname="pkg" name="{name}" time="{time}">{CHILD[status]}</testcase>'
        for name, status, time in cases
    )
    return f"<testsuites><testsuite name='s'>{body}</testsuite></testsuites>"


def history(report, identifier):
    for test in report.tests:
        if test.identifier == identifier:
            return test
    raise AssertionError(f"{identifier} not in report")


class TestParseRun(unittest.TestCase):
    def test_statuses_and_durations_are_summed_per_identifier(self) -> None:
        xml = suite(("a", "pass", "1.5"), ("b", "fail", "0.25"))
        result = parse_run(xml)
        self.assertEqual(sorted(result), ["pkg.a", "pkg.b"])
        self.assertEqual(result["pkg.a"].status, "passed")
        self.assertEqual(result["pkg.a"].duration, Decimal("1.5"))
        self.assertEqual(result["pkg.b"].status, "failed")

    def test_duplicate_case_failed_if_any_occurrence_failed(self) -> None:
        xml = (
            "<testsuite><testcase classname='c' name='d' time='1'/>"
            "<testcase classname='c' name='d' time='2'><error/></testcase></testsuite>"
        )
        result = parse_run(xml)["c.d"]
        self.assertEqual(result.status, "failed")
        self.assertEqual(result.duration, Decimal("3"))

    def test_empty_and_whitespace_inputs_yield_no_cases(self) -> None:
        self.assertEqual(parse_run(""), {})
        self.assertEqual(parse_run("  \n\t"), {})
        self.assertEqual(parse_run("<testsuites/>"), {})

    def test_entity_expansion_bomb_is_rejected(self) -> None:
        bomb = (
            '<!DOCTYPE t [<!ENTITY a "aaaa"><!ENTITY b "&a;&a;&a;&a;">]>'
            "<testsuite><testcase name='&b;'/></testsuite>"
        )
        with self.assertRaisesRegex(ValueError, "not supported"):
            parse_run(bomb)

    def test_external_entity_declaration_is_rejected(self) -> None:
        external = (
            '<?xml version="1.0"?><!DOCTYPE t [<!ENTITY x SYSTEM "file:///etc/passwd">]>'
            "<testsuite><testcase name='&x;'/></testsuite>"
        )
        with self.assertRaisesRegex(ValueError, "not supported"):
            parse_run(external)

    def test_entity_declaration_without_doctype_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "not supported"):
            parse_run('<!ENTITY x "y"><testsuite/>')

    def test_malformed_xml_raises_without_content(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            parse_run("<testsuite><testcase name='hunter2'></testsuite>")
        self.assertNotIn("hunter2", str(ctx.exception))

    def test_invalid_time_values_are_rejected(self) -> None:
        for raw in ("abc", "-1", "NaN"):
            with self.assertRaises(ValueError):
                parse_run(f"<testsuite><testcase name='t' time='{raw}'/></testsuite>")

    def test_non_string_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_run(b"<testsuite/>")  # type: ignore[arg-type]


class TestAnalyzeTransitions(unittest.TestCase):
    def test_stable_pass(self) -> None:
        report = analyze_runs([suite(("t", "pass", "1"))] * 3)
        test = history(report, "pkg.t")
        self.assertEqual(test.category, STABLE_PASS)
        self.assertEqual(test.pass_rate, Fraction(1))
        self.assertEqual(test.flips, 0)
        self.assertEqual(report.run_count, 3)

    def test_stable_fail(self) -> None:
        test = history(analyze_runs([suite(("t", "fail", "1"))] * 2), "pkg.t")
        self.assertEqual(test.category, STABLE_FAIL)
        self.assertEqual(test.pass_rate, Fraction(0))
        self.assertEqual(test.failed_runs, 2)

    def test_newly_regressed_pass_pass_fail(self) -> None:
        runs = [
            suite(("t", "pass", "1")),
            suite(("t", "pass", "1")),
            suite(("t", "fail", "1")),
        ]
        test = history(analyze_runs(runs), "pkg.t")
        self.assertEqual(test.category, NEWLY_REGRESSED)
        self.assertEqual(test.pass_rate, Fraction(2, 3))
        self.assertEqual(test.flips, 1)

    def test_pass_fail_fail_is_newly_regressed(self) -> None:
        runs = [
            suite(("t", "pass", "1")),
            suite(("t", "fail", "1")),
            suite(("t", "fail", "1")),
        ]
        test = history(analyze_runs(runs), "pkg.t")
        self.assertEqual(test.category, NEWLY_REGRESSED)
        self.assertEqual(test.flips, 1)
        self.assertEqual(test.failed_runs, 2)

    def test_fail_then_pass_is_flaky(self) -> None:
        runs = [suite(("t", "fail", "1")), suite(("t", "pass", "1"))]
        test = history(analyze_runs(runs), "pkg.t")
        self.assertEqual(test.category, FLAKY)
        self.assertEqual(test.pass_rate, Fraction(1, 2))

    def test_pass_fail_pass_is_flaky_with_two_flips(self) -> None:
        runs = [
            suite(("t", "pass", "1")),
            suite(("t", "fail", "1")),
            suite(("t", "pass", "1")),
        ]
        test = history(analyze_runs(runs), "pkg.t")
        self.assertEqual(test.category, FLAKY)
        self.assertEqual(test.flips, 2)
        self.assertEqual(test.outcomes, ("passed", "failed", "passed"))

    def test_fail_pass_fail_is_flaky_not_regression(self) -> None:
        runs = [
            suite(("t", "fail", "1")),
            suite(("t", "pass", "1")),
            suite(("t", "fail", "1")),
        ]
        self.assertEqual(history(analyze_runs(runs), "pkg.t").category, FLAKY)

    def test_skipped_runs_are_excluded_from_execution(self) -> None:
        runs = [
            suite(("t", "pass", "1")),
            suite(("t", "skip", "0")),
            suite(("t", "pass", "1")),
        ]
        test = history(analyze_runs(runs), "pkg.t")
        self.assertEqual(test.category, STABLE_PASS)
        self.assertEqual(test.executed_runs, 2)
        self.assertEqual(test.skipped_runs, 1)
        self.assertEqual(test.pass_rate, Fraction(1))

    def test_test_absent_from_a_run_counts_as_skipped_run(self) -> None:
        runs = [suite(("t", "fail", "1")), suite(("other", "pass", "1"))]
        test = history(analyze_runs(runs), "pkg.t")
        self.assertEqual(test.skipped_runs, 1)
        self.assertEqual(test.category, STABLE_FAIL)

    def test_test_only_ever_skipped_is_listed_separately(self) -> None:
        runs = [suite(("t", "skip", "0")), suite(("t", "skip", "0"))]
        report = analyze_runs(runs)
        self.assertEqual(report.tests, ())
        self.assertEqual(report.always_skipped, ("pkg.t",))

    def test_empty_suite_gives_empty_report(self) -> None:
        report = analyze_runs(["<testsuites/>"])
        self.assertEqual((report.run_count, report.tests, report.always_skipped), (1, (), ()))

    def test_invalid_run_collection_inputs(self) -> None:
        with self.assertRaises(ValueError):
            analyze_runs([])
        with self.assertRaises(TypeError):
            analyze_runs("<testsuite/>")
        with self.assertRaises(TypeError):
            analyze_runs([None])  # type: ignore[list-item]


class TestRankingAndDurations(unittest.TestCase):
    def test_p95_is_nearest_rank(self) -> None:
        runs = [suite(("t", "pass", str(i))) for i in range(1, 21)]
        self.assertEqual(history(analyze_runs(runs), "pkg.t").duration_p95, Decimal("19"))

    def test_ranking_by_flips_then_failures(self) -> None:
        runs = [
            suite(("flaky", "fail", "1"), ("regress", "pass", "1"), ("stable", "pass", "1")),
            suite(("flaky", "pass", "1"), ("regress", "pass", "1"), ("stable", "pass", "1")),
            suite(("flaky", "fail", "1"), ("regress", "fail", "1"), ("stable", "pass", "1")),
        ]
        report = analyze_runs(runs)
        self.assertEqual(
            [test.identifier for test in report.tests],
            ["pkg.flaky", "pkg.regress", "pkg.stable"],
        )

    def test_json_is_deterministic_and_exact(self) -> None:
        runs = [suite(("t", "pass", "1")), suite(("t", "fail", "1")), suite(("t", "pass", "1"))]
        report = analyze_runs(runs)
        first = to_json(report)
        self.assertEqual(first, to_json(analyze_runs(runs)))
        payload = json.loads(first)
        self.assertEqual(payload["tests"][0]["pass_rate"], "2/3")
        self.assertEqual(payload["tests"][0]["category"], FLAKY)
        self.assertEqual(payload["tests"][0]["duration_p95"], "1")

    def test_markdown_table_rows_are_ranked(self) -> None:
        runs = [suite(("t", "pass", "1")), suite(("t", "fail", "1")), suite(("t", "pass", "1"))]
        text = to_markdown(analyze_runs(runs))
        self.assertIn("| 1 | pkg.t | flaky | 2/3 | 1 | 2 | 1 |", text)
        self.assertTrue(text.startswith("# Flakiness triage (3 runs)"))

    def test_report_is_frozen(self) -> None:
        report = analyze_runs(["<testsuites/>"])
        with self.assertRaises(dataclasses.FrozenInstanceError):
            report.run_count = 2  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
