import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d25o3_095 import (
    FLAKY,
    NEWLY_REGRESSED,
    STABLE_FAIL,
    STABLE_PASS,
    FlakinessReport,
    TestFlakiness,
    analyze_runs,
    to_json,
    to_markdown,
)

RUN_1 = """\
<testsuite name="unit">
  <testcase name="a" time="1.0"/>
  <testcase name="b" time="2.0"><failure/></testcase>
  <testcase name="c"><skipped/></testcase>
  <testcase name="d" time="0.5"/>
  <testcase name="f"><failure/></testcase>
</testsuite>
"""

RUN_2 = """\
<testsuites>
  <testsuite name="unit">
    <testcase name="a" time="1.0"/>
    <testcase name="b" time="3.0"/>
    <testcase name="c"><skipped/></testcase>
    <testcase name="f"><failure/></testcase>
  </testsuite>
</testsuites>
"""

RUN_3 = """\
<testsuite name="unit">
  <testcase name="a" time="5.0"><failure/></testcase>
  <testcase name="b" time="4.0"/>
  <testcase name="e"/>
  <testcase name="f"><error/></testcase>
</testsuite>
"""

EMPTY_RUN = "<testsuites/>"


def _single(statuses: list[str]) -> TestFlakiness:
    """Analyze one test ``t`` whose per-run statuses are given (no timing)."""
    runs = []
    for status in statuses:
        if status == "passed":
            runs.append('<testsuite><testcase name="t"/></testsuite>')
        elif status == "failed":
            runs.append('<testsuite><testcase name="t"><failure/></testcase></testsuite>')
        else:
            runs.append('<testsuite><testcase name="t"><skipped/></testcase></testsuite>')
    report = analyze_runs(runs)
    return report.tests[0]


class TestMultiRunClassification(unittest.TestCase):
    def setUp(self) -> None:
        self.report = analyze_runs([RUN_1, RUN_2, RUN_3])

    def test_run_count_and_ranking(self) -> None:
        self.assertEqual(self.report.run_count, 3)
        self.assertEqual(
            [test.identifier for test in self.report.tests],
            ["a", "b", "f", "d", "e"],
        )

    def test_newly_regressed_test(self) -> None:
        a = self.report.tests[0]
        self.assertEqual(a.classification, NEWLY_REGRESSED)
        self.assertEqual(a.observed_runs, 3)
        self.assertEqual((a.passed_runs, a.failed_runs), (2, 1))
        self.assertEqual(a.pass_rate, Fraction(2, 3))
        self.assertEqual(a.flakiness, Fraction(1, 2))
        self.assertEqual(a.p95_duration, 5.0)

    def test_flaky_test_recovers_after_failure(self) -> None:
        b = self.report.tests[1]
        self.assertEqual(b.classification, FLAKY)
        self.assertEqual((b.passed_runs, b.failed_runs), (2, 1))
        self.assertEqual(b.pass_rate, Fraction(2, 3))
        self.assertEqual(b.flakiness, Fraction(1, 2))
        self.assertEqual(b.p95_duration, 4.0)

    def test_stable_fail_test(self) -> None:
        f = self.report.tests[2]
        self.assertEqual(f.classification, STABLE_FAIL)
        self.assertEqual(f.failed_runs, 3)
        self.assertEqual(f.pass_rate, Fraction(0))
        self.assertEqual(f.flakiness, Fraction(0))
        self.assertEqual(f.p95_duration, 0.0)

    def test_stable_pass_tests_with_and_without_timing(self) -> None:
        d = self.report.tests[3]
        e = self.report.tests[4]
        self.assertEqual(d.classification, STABLE_PASS)
        self.assertEqual(d.pass_rate, Fraction(1))
        self.assertEqual(d.p95_duration, 0.5)
        self.assertEqual(e.classification, STABLE_PASS)
        self.assertEqual(e.observed_runs, 1)
        self.assertEqual(e.p95_duration, 0.0)

    def test_skipped_everywhere_is_not_classified(self) -> None:
        self.assertNotIn("c", [test.identifier for test in self.report.tests])

    def test_counts_by_classification(self) -> None:
        self.assertEqual(self.report.count(STABLE_PASS), 2)
        self.assertEqual(self.report.count(STABLE_FAIL), 1)
        self.assertEqual(self.report.count(FLAKY), 1)
        self.assertEqual(self.report.count(NEWLY_REGRESSED), 1)


class TestTransitionRules(unittest.TestCase):
    def test_two_passes_then_failure_is_newly_regressed(self) -> None:
        test = _single(["passed", "failed"])
        self.assertEqual(test.classification, NEWLY_REGRESSED)
        self.assertEqual(test.flakiness, Fraction(1))

    def test_failure_then_pass_then_failure_is_flaky(self) -> None:
        test = _single(["failed", "passed", "failed"])
        self.assertEqual(test.classification, FLAKY)
        self.assertEqual(test.flakiness, Fraction(1))

    def test_pass_fail_fail_is_flaky_not_regressed(self) -> None:
        test = _single(["passed", "failed", "failed"])
        self.assertEqual(test.classification, FLAKY)
        self.assertEqual(test.flakiness, Fraction(1, 2))

    def test_failure_then_pass_is_flaky_not_stable(self) -> None:
        test = _single(["failed", "passed"])
        self.assertEqual(test.classification, FLAKY)

    def test_single_failed_run_is_stable_fail(self) -> None:
        test = _single(["failed"])
        self.assertEqual(test.classification, STABLE_FAIL)
        self.assertEqual(test.flakiness, Fraction(0))

    def test_stable_pass_over_many_runs(self) -> None:
        test = _single(["passed", "passed", "passed"])
        self.assertEqual(test.classification, STABLE_PASS)
        self.assertEqual(test.flakiness, Fraction(0))
        self.assertEqual(test.pass_rate, Fraction(1))

    def test_skipped_runs_are_excluded_from_observations(self) -> None:
        test = _single(["passed", "skipped", "failed"])
        self.assertEqual(test.observed_runs, 2)
        self.assertEqual(test.classification, NEWLY_REGRESSED)
        self.assertEqual(test.flakiness, Fraction(1))

    def test_empty_run_in_the_middle_is_ignored(self) -> None:
        report = analyze_runs(
            ['<testsuite><testcase name="t"/></testsuite>', EMPTY_RUN,
             '<testsuite><testcase name="t"><failure/></testcase></testsuite>']
        )
        self.assertEqual(report.run_count, 3)
        self.assertEqual(report.tests[0].observed_runs, 2)
        self.assertEqual(report.tests[0].classification, NEWLY_REGRESSED)

    def test_single_run_has_zero_flakiness(self) -> None:
        report = analyze_runs([RUN_1])
        for test in report.tests:
            self.assertEqual(test.flakiness, Fraction(0))

    def test_all_empty_runs_yield_no_tests(self) -> None:
        report = analyze_runs([EMPTY_RUN, "", "   "])
        self.assertEqual(report, FlakinessReport(run_count=3, tests=()))

    def test_tuple_of_runs_is_accepted(self) -> None:
        self.assertEqual(analyze_runs((RUN_1, RUN_2)), analyze_runs([RUN_1, RUN_2]))


class TestTimingAndRanking(unittest.TestCase):
    def test_p95_uses_nearest_rank_over_twenty_samples(self) -> None:
        cases = "".join(
            f'<testcase name="t" time="{value}"/>' for value in range(1, 21)
        )
        report = analyze_runs([f"<testsuite>{cases}</testsuite>"])
        self.assertEqual(report.tests[0].p95_duration, 19.0)

    def test_p95_of_single_sample_is_that_sample(self) -> None:
        report = analyze_runs(['<testsuite><testcase name="t" time="0.25"/></testsuite>'])
        self.assertEqual(report.tests[0].p95_duration, 0.25)

    def test_ranking_breaks_ties_by_failure_count_then_identifier(self) -> None:
        report = analyze_runs(
            [
                '<testsuite><testcase name="z"><failure/></testcase>'
                '<testcase name="y"><failure/></testcase></testsuite>',
            ]
        )
        self.assertEqual([t.identifier for t in report.tests], ["y", "z"])


class TestInputValidation(unittest.TestCase):
    def test_no_runs_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            analyze_runs([])

    def test_string_instead_of_sequence_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            analyze_runs(RUN_1)  # type: ignore[arg-type]

    def test_non_string_run_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            analyze_runs([RUN_1, None])  # type: ignore[list-item]

    def test_doctype_run_is_rejected_with_run_index(self) -> None:
        bad = '<!DOCTYPE t [<!ENTITY x "y">]><testsuite/>'
        with self.assertRaisesRegex(ValueError, "run 1.*DOCTYPE"):
            analyze_runs([RUN_1, bad])

    def test_entity_reference_without_doctype_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            analyze_runs(['<testsuite><testcase name="&xxe;"/></testsuite>'])

    def test_malformed_run_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "run 0"):
            analyze_runs(["<testsuite>"])

    def test_invalid_time_attributes_are_rejected(self) -> None:
        for raw in ("abc", "-1", "nan", "inf"):
            xml = f'<testsuite><testcase name="t" time="{raw}"/></testsuite>'
            with self.assertRaises(ValueError, msg=raw):
                analyze_runs([xml])

    def test_blank_time_attribute_is_treated_as_missing(self) -> None:
        report = analyze_runs(['<testsuite><testcase name="t" time=" "/></testsuite>'])
        self.assertEqual(report.tests[0].p95_duration, 0.0)


class TestRendering(unittest.TestCase):
    def setUp(self) -> None:
        self.report = analyze_runs([RUN_1, RUN_2, RUN_3])

    def test_json_is_deterministic_and_exact(self) -> None:
        text = to_json(self.report)
        self.assertEqual(text, to_json(analyze_runs([RUN_1, RUN_2, RUN_3])))
        data = json.loads(text)
        self.assertEqual(data["run_count"], 3)
        first = data["tests"][0]
        self.assertEqual(first["identifier"], "a")
        self.assertEqual(first["pass_rate"], "2/3")
        self.assertEqual(first["flakiness"], "1/2")
        self.assertEqual(first["p95_duration"], 5.0)
        self.assertEqual(first["classification"], NEWLY_REGRESSED)

    def test_json_keys_are_sorted(self) -> None:
        text = to_json(self.report)
        self.assertLess(text.index('"classification"'), text.index('"identifier"'))

    def test_markdown_table_rows(self) -> None:
        lines = to_markdown(self.report).splitlines()
        self.assertEqual(lines[0], "# Flaky test triage (3 runs)")
        self.assertEqual(
            lines[4],
            "| 1 | a | newly_regressed | 3 | 1 | 2/3 | 1/2 | 5.000000 |",
        )
        self.assertEqual(
            lines[5],
            "| 2 | b | flaky | 3 | 1 | 2/3 | 1/2 | 4.000000 |",
        )
        self.assertEqual(len(lines), 4 + 5)

    def test_markdown_escapes_pipes(self) -> None:
        report = analyze_runs(['<testsuite><testcase name="a|b"/></testsuite>'])
        self.assertIn("a\\|b", to_markdown(report))


if __name__ == "__main__":
    unittest.main()
