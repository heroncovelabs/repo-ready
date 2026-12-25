import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d25o2_067 import (
    FLAKY,
    NEWLY_REGRESSED,
    STABLE_FAIL,
    STABLE_PASS,
    TestResult,
    analyze_runs,
    parse_junit_xml,
    render_json,
    render_markdown,
)


def R(identifier: str, status: str, duration: float = 1.0) -> TestResult:
    return TestResult(identifier=identifier, status=status, duration=duration)


def run_of(*outcomes: str) -> list[TestResult]:
    """One run where test ``t<i>`` has the i-th outcome (``p``/``f``/``s``)."""
    mapping = {"p": "passed", "f": "failed", "s": "skipped"}
    return [R(f"t{i}", mapping[o]) for i, o in enumerate(outcomes)]


def by_name(report):
    return {s.identifier: s for s in report.tests}


def junit(*cases: str) -> str:
    body = "".join(cases)
    return f'<?xml version="1.0"?><testsuites><testsuite name="s">{body}</testsuite></testsuites>'


class ParseJUnitTests(unittest.TestCase):
    def test_parses_status_and_duration_in_document_order(self):
        xml = junit(
            '<testcase classname="a" name="ok" time="0.5"/>',
            '<testcase classname="a" name="bad" time="2"><failure message="x"/></testcase>',
            '<testcase name="err" time="1"><error/></testcase>',
            '<testcase classname="a" name="skip" time="0"><skipped/></testcase>',
        )
        results = parse_junit_xml(xml)
        self.assertEqual(
            [(r.identifier, r.status, r.duration) for r in results],
            [
                ("a.ok", "passed", 0.5),
                ("a.bad", "failed", 2.0),
                ("err", "failed", 1.0),
                ("a.skip", "skipped", 0.0),
            ],
        )

    def test_missing_or_bad_time_defaults_to_zero(self):
        xml = junit(
            '<testcase name="a"/>',
            '<testcase name="b" time="nan"/>',
            '<testcase name="c" time="-3"/>',
        )
        self.assertEqual([r.duration for r in parse_junit_xml(xml)], [0.0, 0.0, 0.0])

    def test_rejects_doctype_before_root(self):
        xml = '<?xml version="1.0"?><!DOCTYPE testsuites><testsuites/>'
        with self.assertRaises(ValueError):
            parse_junit_xml(xml)

    def test_rejects_entity_declaration_in_internal_subset(self):
        xml = (
            '<?xml version="1.0"?>\n'
            '<!DOCTYPE testsuites [<!ENTITY xxe "boom">]>\n'
            "<testsuites><testsuite><testcase name=\"&xxe;\"/></testsuite></testsuites>"
        )
        with self.assertRaises(ValueError) as ctx:
            parse_junit_xml(xml)
        self.assertNotIn("boom", str(ctx.exception))

    def test_rejects_external_entity_payload(self):
        xml = (
            '<!DOCTYPE r [<!ENTITY ext SYSTEM "file:///etc/passwd">]>'
            "<r><testcase name=\"&ext;\"/></r>"
        )
        with self.assertRaises(ValueError):
            parse_junit_xml(xml)

    def test_rejects_entity_declaration_without_doctype_keyword_case(self):
        xml = '<!doctype r><r/>'
        with self.assertRaises(ValueError):
            parse_junit_xml(xml)

    def test_malformed_xml_raises_value_error(self):
        with self.assertRaises(ValueError):
            parse_junit_xml("<testsuites><testcase")

    def test_non_string_input_raises_type_error(self):
        with self.assertRaises(TypeError):
            parse_junit_xml(b"<r/>")  # type: ignore[arg-type]


class EmptySuiteTests(unittest.TestCase):
    def test_empty_document_yields_no_results(self):
        self.assertEqual(parse_junit_xml("  \n "), [])

    def test_suite_without_testcases_yields_no_results(self):
        self.assertEqual(parse_junit_xml("<testsuites><testsuite/></testsuites>"), [])

    def test_no_runs_gives_empty_report(self):
        report = analyze_runs([])
        self.assertEqual(report.run_count, 0)
        self.assertEqual(report.tests, ())
        self.assertEqual(report.unclassified_tests, ())

    def test_runs_with_empty_suites_gives_empty_report(self):
        report = analyze_runs([[], []])
        self.assertEqual(report.run_count, 2)
        self.assertEqual(report.tests, ())

    def test_empty_report_renders(self):
        report = analyze_runs([[]])
        self.assertEqual(json.loads(render_json(report))["tests"], [])
        self.assertIn("| Rank |", render_markdown(report))


class ClassificationTransitionTests(unittest.TestCase):
    def test_all_pass_is_stable_pass(self):
        report = analyze_runs([run_of("p"), run_of("p"), run_of("p")])
        self.assertEqual(by_name(report)["t0"].classification, STABLE_PASS)

    def test_all_fail_is_stable_fail(self):
        report = analyze_runs([run_of("f"), run_of("f")])
        self.assertEqual(by_name(report)["t0"].classification, STABLE_FAIL)

    def test_single_failure_after_passes_is_newly_regressed(self):
        report = analyze_runs([run_of("p"), run_of("p"), run_of("f")])
        stats = by_name(report)["t0"]
        self.assertEqual(stats.classification, NEWLY_REGRESSED)
        self.assertEqual(stats.transitions, 1)

    def test_failure_on_first_run_is_not_newly_regressed(self):
        report = analyze_runs([run_of("f"), run_of("p")])
        self.assertEqual(by_name(report)["t0"].classification, FLAKY)

    def test_recovery_after_failure_is_flaky(self):
        report = analyze_runs([run_of("p"), run_of("f"), run_of("p")])
        self.assertEqual(by_name(report)["t0"].classification, FLAKY)

    def test_alternating_outcomes_are_flaky(self):
        report = analyze_runs([run_of("p"), run_of("f"), run_of("p"), run_of("f")])
        stats = by_name(report)["t0"]
        self.assertEqual(stats.classification, FLAKY)
        self.assertEqual(stats.transitions, 3)

    def test_regression_after_earlier_failure_is_flaky_not_newly_regressed(self):
        report = analyze_runs([run_of("p"), run_of("f"), run_of("p"), run_of("f")])
        self.assertNotEqual(by_name(report)["t0"].classification, NEWLY_REGRESSED)

    def test_two_failures_at_end_after_pass_is_flaky(self):
        report = analyze_runs([run_of("p"), run_of("f"), run_of("f")])
        self.assertEqual(by_name(report)["t0"].classification, FLAKY)

    def test_absent_runs_do_not_count_as_transitions(self):
        runs = [
            [R("a", "passed")],
            [],
            [R("a", "passed")],
            [R("a", "failed")],
        ]
        stats = by_name(analyze_runs(runs))["a"]
        self.assertEqual(stats.runs_seen, 3)
        self.assertEqual(stats.executed_runs, 3)
        self.assertEqual(stats.classification, NEWLY_REGRESSED)

    def test_new_test_appearing_later_is_tracked_from_its_first_run(self):
        runs = [[R("a", "passed")], [R("a", "passed"), R("b", "failed")]]
        report = analyze_runs(runs)
        self.assertEqual(by_name(report)["b"].classification, STABLE_FAIL)
        self.assertEqual(by_name(report)["b"].runs_seen, 1)

    def test_duplicate_entries_in_one_run_collapse_to_failed_if_any_failed(self):
        runs = [[R("a", "passed"), R("a", "failed")]]
        stats = by_name(analyze_runs(runs))["a"]
        self.assertEqual(stats.failures, 1)
        self.assertEqual(stats.passes, 0)


class SkippedTests(unittest.TestCase):
    def test_skipped_runs_are_excluded_from_pass_rate(self):
        runs = [[R("a", "passed")], [R("a", "skipped")], [R("a", "passed")]]
        stats = by_name(analyze_runs(runs))["a"]
        self.assertEqual(stats.runs_seen, 3)
        self.assertEqual(stats.executed_runs, 2)
        self.assertEqual(stats.pass_rate, Fraction(1, 1))
        self.assertEqual(stats.classification, STABLE_PASS)

    def test_skipped_run_between_pass_and_fail_is_not_a_transition(self):
        runs = [[R("a", "passed")], [R("a", "skipped")], [R("a", "failed")]]
        stats = by_name(analyze_runs(runs))["a"]
        self.assertEqual(stats.transitions, 1)
        self.assertEqual(stats.classification, NEWLY_REGRESSED)

    def test_only_skipped_test_is_unclassified(self):
        runs = [[R("a", "skipped")], [R("a", "skipped")]]
        report = analyze_runs(runs)
        self.assertEqual(report.tests, ())
        self.assertEqual(report.unclassified_tests, ("a",))

    def test_skipped_run_does_not_contribute_duration(self):
        runs = [[R("a", "passed", 2.0)], [R("a", "skipped", 100.0)]]
        self.assertEqual(by_name(analyze_runs(runs))["a"].duration_p95, 2.0)

    def test_duplicate_skipped_entries_stay_skipped(self):
        runs = [[R("a", "skipped"), R("a", "skipped")], [R("a", "passed")]]
        stats = by_name(analyze_runs(runs))["a"]
        self.assertEqual(stats.executed_runs, 1)
        self.assertEqual(stats.classification, STABLE_PASS)


class MetricTests(unittest.TestCase):
    def test_exact_pass_rate_and_text(self):
        runs = [run_of("p"), run_of("f"), run_of("p")]
        stats = by_name(analyze_runs(runs))["t0"]
        self.assertEqual(stats.pass_rate, Fraction(2, 3))
        self.assertEqual(stats.pass_rate_text, "2/3")
        self.assertEqual(stats.failures, 1)

    def test_exact_flakiness_fraction(self):
        runs = [run_of("p"), run_of("f"), run_of("p"), run_of("p")]
        stats = by_name(analyze_runs(runs))["t0"]
        self.assertEqual(stats.flakiness, Fraction(2, 3))
        self.assertEqual(stats.flakiness_text, "2/3")

    def test_single_run_has_zero_flakiness(self):
        stats = by_name(analyze_runs([run_of("p")]))["t0"]
        self.assertEqual(stats.flakiness, Fraction(0))

    def test_p95_nearest_rank_over_twenty_runs(self):
        runs = [[R("a", "passed", float(d))] for d in range(1, 21)]
        # ceil(0.95 * 20) = 19th smallest of 1..20
        self.assertEqual(by_name(analyze_runs(runs))["a"].duration_p95, 19.0)

    def test_p95_single_sample_is_that_sample(self):
        stats = by_name(analyze_runs([[R("a", "passed", 0.25)]]))["a"]
        self.assertEqual(stats.duration_p95, 0.25)

    def test_p95_uses_unsorted_input_order_independently(self):
        runs = [[R("a", "passed", d)] for d in (5.0, 1.0, 3.0)]
        self.assertEqual(by_name(analyze_runs(runs))["a"].duration_p95, 5.0)


class RankingAndRenderingTests(unittest.TestCase):
    def setUp(self):
        self.runs = [
            [R("stable", "passed"), R("flappy", "passed"), R("broke", "passed"), R("dead", "failed")],
            [R("stable", "passed"), R("flappy", "failed"), R("broke", "failed"), R("dead", "failed")],
            [R("stable", "passed"), R("flappy", "passed"), R("broke", "failed"), R("dead", "failed")],
        ]

    def test_ranked_by_flakiness_then_failures_then_name(self):
        report = analyze_runs(self.runs)
        order = [s.identifier for s in report.tests]
        self.assertEqual(order, ["flappy", "broke", "dead", "stable"])

    def test_json_is_deterministic_and_sorted(self):
        first = render_json(analyze_runs(self.runs))
        second = render_json(analyze_runs(list(self.runs)))
        self.assertEqual(first, second)
        data = json.loads(first)
        self.assertEqual(list(data["tests"][0].keys()), sorted(data["tests"][0].keys()))
        self.assertEqual(data["tests"][0]["identifier"], "flappy")
        self.assertEqual(data["tests"][0]["pass_rate_exact"], "2/3")
        self.assertEqual(data["tests"][0]["classification"], FLAKY)

    def test_json_contains_p95_and_rates(self):
        data = json.loads(render_json(analyze_runs(self.runs)))
        stable = [t for t in data["tests"] if t["identifier"] == "stable"][0]
        self.assertEqual(stable["pass_rate"], 1.0)
        self.assertEqual(stable["duration_p95"], 1.0)

    def test_markdown_is_deterministic_and_ranked(self):
        report = analyze_runs(self.runs)
        first = render_markdown(report)
        self.assertEqual(first, render_markdown(analyze_runs(list(self.runs))))
        rows = [line for line in first.splitlines() if line.startswith("| ") and "Rank" not in line and "---" not in line]
        self.assertTrue(rows[0].startswith("| 1 | flappy |"))
        self.assertIn("| 2/3 |", rows[0])
        self.assertTrue(rows[-1].startswith("| 4 | stable |"))

    def test_markdown_escapes_pipes_in_names(self):
        report = analyze_runs([[R("a|b", "passed")]])
        self.assertIn("a\\|b", render_markdown(report))

    def test_unclassified_tests_listed_in_markdown(self):
        report = analyze_runs([[R("only_skip", "skipped")]])
        self.assertIn("only_skip", render_markdown(report))
        self.assertEqual(json.loads(render_json(report))["unclassified_tests"], ["only_skip"])


if __name__ == "__main__":
    unittest.main()
