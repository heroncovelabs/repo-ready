import json
import unittest

from repo_ready.junit_flakiness_d25o5_194 import (
    CLASSIFICATIONS,
    FAIL,
    FLAKY,
    NEWLY_REGRESSED,
    PASS,
    SKIP,
    STABLE_FAIL,
    STABLE_PASS,
    RunCase,
    TestStats,
    aggregate_runs,
    analyze_runs,
    flakiness_score,
    p95,
    parse_junit_run,
    rank_tests,
    to_json,
    to_markdown,
)


def case(identifier: str, status: str, duration: float = 0.0) -> RunCase:
    return RunCase(identifier, status, duration)


def history(identifier: str, *statuses: str) -> tuple[RunCase, ...]:
    """Build one run per status for a single test identifier."""
    return tuple(case(identifier, status) for status in statuses)


def run_of(*cases: RunCase) -> tuple[RunCase, ...]:
    return tuple(cases)


def classify(*statuses: str) -> str:
    stats = aggregate_runs([run_of(case("t", status)) for status in statuses])
    return stats[0].classification


def one_test(xml: str) -> str:
    return f'<testsuite><testcase classname="C" name="t">{xml}</testcase></testsuite>'


class TestParseJunitRun(unittest.TestCase):
    def test_outcomes_in_report_order_with_durations(self) -> None:
        xml = (
            "<testsuites><testsuite>"
            '<testcase classname="C" name="a" time="0.5"/>'
            '<testcase classname="C" name="b" time="1.25"><failure/></testcase>'
            '<testcase classname="C" name="c"><skipped/></testcase>'
            '<testcase classname="C" name="d" time="2"><error/></testcase>'
            "</testsuite></testsuites>"
        )
        self.assertEqual(
            parse_junit_run(xml),
            (
                case("C.a", PASS, 0.5),
                case("C.b", FAIL, 1.25),
                case("C.c", SKIP, 0.0),
                case("C.d", FAIL, 2.0),
            ),
        )

    def test_unnamed_case_and_namespaces(self) -> None:
        xml = '<t:testsuite xmlns:t="urn:x"><t:testcase/></t:testsuite>'
        self.assertEqual(parse_junit_run(xml), (case("<unnamed>", PASS, 0.0),))

    def test_empty_inputs_yield_no_cases(self) -> None:
        for text in ("", "   \n", "\ufeff", "<testsuites/>", "<testsuite></testsuite>"):
            self.assertEqual(parse_junit_run(text), ())

    def test_doctype_is_rejected_fail_closed(self) -> None:
        xml = (
            '<!DOCTYPE t [<!ENTITY x SYSTEM "file:///etc/passwd">]>'
            '<testsuite><testcase name="&x;"/></testsuite>'
        )
        with self.assertRaisesRegex(ValueError, "DOCTYPE"):
            parse_junit_run(xml)

    def test_entity_declarations_after_comment_are_rejected(self) -> None:
        xml = (
            '<?xml version="1.0"?><!-- c -->'
            '<!DOCTYPE t [<!ENTITY a "aaaa">]><testsuite/>'
        )
        with self.assertRaisesRegex(ValueError, "DOCTYPE"):
            parse_junit_run(xml)

    def test_malformed_xml_error_has_no_content(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            parse_junit_run("<testsuite><testcase name='hunter2'></testsuite>")
        self.assertNotIn("hunter2", str(ctx.exception))

    def test_invalid_time_is_rejected(self) -> None:
        for value in ("abc", "-1", "nan", "inf"):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    parse_junit_run(one_test("").replace("<testcase", f'<testcase time="{value}"'))

    def test_non_string_input_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_junit_run(b"<testsuite/>")  # type: ignore[arg-type]


class TestClassification(unittest.TestCase):
    def test_stable_pass(self) -> None:
        self.assertEqual(classify(PASS, PASS, PASS), STABLE_PASS)

    def test_stable_fail(self) -> None:
        self.assertEqual(classify(FAIL, FAIL), STABLE_FAIL)

    def test_single_run_failure_is_stable_fail(self) -> None:
        self.assertEqual(classify(FAIL), STABLE_FAIL)

    def test_fail_then_pass_is_flaky(self) -> None:
        self.assertEqual(classify(FAIL, PASS), FLAKY)

    def test_pass_fail_pass_is_flaky(self) -> None:
        self.assertEqual(classify(PASS, FAIL, PASS), FLAKY)

    def test_clean_history_then_failure_is_newly_regressed(self) -> None:
        self.assertEqual(classify(PASS, PASS, FAIL), NEWLY_REGRESSED)

    def test_pass_then_failure_is_newly_regressed(self) -> None:
        self.assertEqual(classify(PASS, FAIL), NEWLY_REGRESSED)

    def test_failure_then_pass_then_failure_is_flaky(self) -> None:
        self.assertEqual(classify(FAIL, PASS, FAIL), FLAKY)

    def test_skips_do_not_break_stability(self) -> None:
        self.assertEqual(classify(PASS, SKIP, PASS), STABLE_PASS)
        self.assertEqual(classify(FAIL, SKIP, FAIL), STABLE_FAIL)

    def test_skips_do_not_hide_regression(self) -> None:
        self.assertEqual(classify(PASS, SKIP, FAIL), NEWLY_REGRESSED)

    def test_skip_only_history_is_stable_pass_without_pass_rate(self) -> None:
        stats = aggregate_runs([run_of(case("t", SKIP)), run_of(case("t", SKIP))])[0]
        self.assertEqual(stats.classification, STABLE_PASS)
        self.assertIsNone(stats.pass_rate)
        self.assertEqual((stats.runs, stats.skipped, stats.passed, stats.failed), (2, 2, 0, 0))

    def test_classifications_constant(self) -> None:
        self.assertEqual(
            CLASSIFICATIONS, (STABLE_PASS, STABLE_FAIL, FLAKY, NEWLY_REGRESSED)
        )


class TestAggregate(unittest.TestCase):
    def test_exact_counts_pass_rate_and_failure_count(self) -> None:
        runs = [
            run_of(case("t", PASS, 1.0), case("u", FAIL, 3.0)),
            run_of(case("t", FAIL, 2.0)),
            run_of(case("t", PASS, 4.0), case("u", FAIL, 5.0)),
        ]
        stats = {item.identifier: item for item in aggregate_runs(runs)}
        t = stats["t"]
        self.assertEqual(
            (t.runs, t.passed, t.failed, t.skipped, t.failure_count),
            (3, 2, 1, 0, 1),
        )
        self.assertEqual(t.pass_rate, 0.6667)
        self.assertEqual(t.classification, FLAKY)
        self.assertEqual(t.duration_p95, 4.0)
        u = stats["u"]
        self.assertEqual(u.pass_rate, 0.0)
        self.assertEqual(u.classification, STABLE_FAIL)
        self.assertEqual(u.duration_p95, 5.0)

    def test_results_sorted_by_identifier(self) -> None:
        runs = [run_of(case("b", PASS), case("a", PASS), case("c", PASS))]
        self.assertEqual([s.identifier for s in aggregate_runs(runs)], ["a", "b", "c"])

    def test_empty_runs_give_no_stats(self) -> None:
        self.assertEqual(aggregate_runs([]), ())
        self.assertEqual(aggregate_runs([run_of(), run_of()]), ())

    def test_test_absent_from_some_runs(self) -> None:
        runs = [run_of(case("t", FAIL)), run_of(), run_of(case("t", PASS))]
        stats = aggregate_runs(runs)[0]
        self.assertEqual((stats.runs, stats.classification), (2, FLAKY))

    def test_pass_rate_rounds_to_four_places(self) -> None:
        stats = aggregate_runs([history("t", PASS, PASS, FAIL)])[0]
        self.assertEqual(stats.pass_rate, 0.6667)

    def test_invalid_inputs_raise_type_error(self) -> None:
        with self.assertRaises(TypeError):
            aggregate_runs("abc")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            aggregate_runs([["not a case"]])  # type: ignore[list-item]


class TestP95AndScore(unittest.TestCase):
    def test_nearest_rank(self) -> None:
        self.assertEqual(p95([]), 0.0)
        self.assertEqual(p95([7.5]), 7.5)
        self.assertEqual(p95([float(i) for i in range(1, 21)]), 19.0)
        self.assertEqual(p95([float(i) for i in range(1, 11)]), 10.0)

    def test_p95_ignores_input_order(self) -> None:
        self.assertEqual(p95([3.0, 1.0, 2.0]), 3.0)

    def test_flakiness_score(self) -> None:
        def stats(passed: int, failed: int) -> TestStats:
            return TestStats("t", FLAKY, passed + failed, passed, failed, 0, None, 0.0, failed)

        self.assertEqual(flakiness_score(stats(1, 1)), 0.5)
        self.assertEqual(flakiness_score(stats(2, 1)), 0.3333)
        self.assertEqual(flakiness_score(stats(3, 0)), 0.0)
        self.assertEqual(flakiness_score(stats(0, 0)), 0.0)


class TestRenderingAndAnalyze(unittest.TestCase):
    def setUp(self) -> None:
        self.stats = aggregate_runs(
            [
                run_of(case("stable", PASS), case("broken", FAIL), case("flip", PASS)),
                run_of(case("stable", PASS), case("broken", FAIL), case("flip", FAIL)),
            ]
        )

    def test_ranking_flaky_then_failures_then_identifier(self) -> None:
        self.assertEqual(
            [s.identifier for s in rank_tests(self.stats)], ["flip", "broken", "stable"]
        )

    def test_json_is_sorted_and_deterministic(self) -> None:
        text = to_json(self.stats)
        self.assertEqual(text, to_json(reversed(self.stats)))
        data = json.loads(text)
        self.assertEqual([item["identifier"] for item in data], ["flip", "broken", "stable"])
        self.assertEqual(data[0]["classification"], NEWLY_REGRESSED)
        self.assertEqual(data[0]["pass_rate"], 0.5)
        self.assertEqual(data[1]["failure_count"], 2)
        self.assertEqual(list(data[0]), sorted(data[0]))

    def test_markdown_table(self) -> None:
        lines = to_markdown(self.stats).splitlines()
        self.assertEqual(len(lines), 5)
        self.assertEqual(
            lines[2],
            "| 1 | flip | newly_regressed | 2 | 1 | 0.5000 | 0.5000 | 0.000 |",
        )
        self.assertEqual(
            lines[3],
            "| 2 | broken | stable_fail | 2 | 2 | 0.0000 | 0.0000 | 0.000 |",
        )

    def test_markdown_escapes_pipes_and_empty_input(self) -> None:
        stats = aggregate_runs([run_of(case("a|b", FAIL))])
        self.assertIn("a\\|b", to_markdown(stats))
        self.assertEqual(len(to_markdown(()).splitlines()), 2)

    def test_analyze_runs_end_to_end(self) -> None:
        first = (
            '<testsuite><testcase classname="C" name="x" time="1"/>'
            '<testcase classname="C" name="y"><failure/></testcase></testsuite>'
        )
        second = (
            '<testsuite><testcase classname="C" name="x" time="3"/>'
            '<testcase classname="C" name="y"/></testsuite>'
        )
        stats = {s.identifier: s for s in analyze_runs([first, second])}
        self.assertEqual(stats["C.x"].classification, STABLE_PASS)
        self.assertEqual(stats["C.x"].duration_p95, 3.0)
        self.assertEqual(stats["C.y"].classification, FLAKY)

    def test_analyze_runs_rejects_empty_and_bad_reports(self) -> None:
        with self.assertRaises(ValueError):
            analyze_runs([])
        with self.assertRaises(TypeError):
            analyze_runs("<testsuite/>")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            analyze_runs([None])  # type: ignore[list-item]
        with self.assertRaisesRegex(ValueError, "run 2"):
            analyze_runs(["<testsuite/>", "<a><b></a>"])
        with self.assertRaisesRegex(ValueError, "DOCTYPE"):
            analyze_runs(["<testsuite/>", "<!DOCTYPE t><testsuite/>"])

    def test_analyze_runs_uses_custom_run_labels(self) -> None:
        with self.assertRaisesRegex(ValueError, "^nightly-2: "):
            analyze_runs(
                ["<testsuite/>", "<a><b></a>"], names={1: "nightly-2"}
            )

    def test_empty_suite_run_counts_as_absent_history(self) -> None:
        first = '<testsuites><testsuite name="empty"/></testsuites>'
        second = '<testsuite><testcase classname="C" name="x"><failure/></testcase></testsuite>'
        stats = analyze_runs([first, second])
        self.assertEqual(len(stats), 1)
        self.assertEqual(stats[0].runs, 1)
        self.assertEqual(stats[0].classification, STABLE_FAIL)


if __name__ == "__main__":
    unittest.main()
