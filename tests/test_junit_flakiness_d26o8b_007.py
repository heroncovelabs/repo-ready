import json
import unittest

from repo_ready.junit_flakiness_d26o8b_007 import (
    FLAKY,
    NEWLY_REGRESSED,
    SKIPPED_ONLY,
    STABLE_FAIL,
    STABLE_PASS,
    CaseRun,
    RunReport,
    TestAggregate as Aggregate,
    classify_runs,
    flakiness_score,
    parse_junit_run,
    render_json,
    render_markdown,
)


def run_xml(**cases: str) -> str:
    """Build a one-suite JUnit report. Values: 'pass', 'fail', 'skip' or 'pass:<time>'."""
    body = []
    for name, spec in cases.items():
        time = ""
        kind, _, t = spec.partition(":")
        if t:
            time = f' time="{t}"'
        if kind == "fail":
            inner = "<failure/>"
        elif kind == "skip":
            inner = "<skipped/>"
        else:
            inner = ""
        if inner:
            body.append(f'<testcase classname="suite" name="{name}"{time}>{inner}</testcase>')
        else:
            body.append(f'<testcase classname="suite" name="{name}"{time}/>')
    return "<testsuites><testsuite>" + "".join(body) + "</testsuite></testsuites>"


def case(identifier: str, status: str, duration: float | None = None) -> CaseRun:
    return CaseRun(identifier=identifier, status=status, duration=duration)


def runs_of(*runs: list[CaseRun]) -> list[RunReport]:
    return [RunReport(cases=tuple(r)) for r in runs]


def by_id(aggregates) -> dict:
    return {a.identifier: a for a in aggregates}


class TestParseJunitRun(unittest.TestCase):
    def test_statuses_and_durations(self) -> None:
        report = parse_junit_run(run_xml(a="pass:0.5", b="fail:2", c="skip"))
        self.assertEqual(
            report.cases,
            (
                CaseRun("suite.a", "passed", 0.5),
                CaseRun("suite.b", "failed", 2.0),
                CaseRun("suite.c", "skipped", None),
            ),
        )

    def test_missing_or_invalid_time_is_none(self) -> None:
        xml = (
            '<testsuite><testcase name="x" time="abc"/>'
            '<testcase name="y" time="-1"/>'
            '<testcase name="z"/></testsuite>'
        )
        durations = [c.duration for c in parse_junit_run(xml).cases]
        self.assertEqual(durations, [None, None, None])

    def test_empty_suite_gives_empty_run(self) -> None:
        self.assertEqual(parse_junit_run("<testsuites/>"), RunReport(cases=()))
        self.assertEqual(parse_junit_run("  "), RunReport(cases=()))

    def test_doctype_and_entities_are_rejected(self) -> None:
        xml = (
            '<!DOCTYPE t [<!ENTITY x "y">]>'
            '<testsuite><testcase name="&x;"/></testsuite>'
        )
        with self.assertRaisesRegex(ValueError, "DOCTYPE"):
            parse_junit_run(xml)

    def test_non_string_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_junit_run(b"<testsuite/>")  # type: ignore[arg-type]


class TestClassifyRuns(unittest.TestCase):
    def test_stable_pass_and_stable_fail(self) -> None:
        result = by_id(
            classify_runs(
                runs_of(
                    [case("a", "passed"), case("b", "failed")],
                    [case("a", "passed"), case("b", "failed")],
                )
            )
        )
        self.assertEqual(result["a"].classification, STABLE_PASS)
        self.assertEqual(result["a"].pass_rate, 1.0)
        self.assertEqual(result["b"].classification, STABLE_FAIL)
        self.assertEqual(result["b"].pass_rate, 0.0)
        self.assertEqual(result["b"].failed, 2)

    def test_flaky_when_pass_and_fail_mixed(self) -> None:
        result = by_id(
            classify_runs(
                runs_of(
                    [case("a", "failed")],
                    [case("a", "passed")],
                    [case("a", "passed")],
                    [case("a", "failed")],
                )
            )
        )
        a = result["a"]
        self.assertEqual(a.classification, FLAKY)
        self.assertEqual((a.runs, a.passed, a.failed), (4, 2, 2))
        self.assertEqual(a.pass_rate, 0.5)

    def test_newly_regressed_after_passing_history(self) -> None:
        result = by_id(
            classify_runs(
                runs_of(
                    [case("a", "passed")],
                    [case("a", "passed")],
                    [case("a", "failed")],
                )
            )
        )
        self.assertEqual(result["a"].classification, NEWLY_REGRESSED)
        self.assertEqual(result["a"].pass_rate, 0.6667)

    def test_recovery_after_failure_is_flaky_not_regressed(self) -> None:
        result = by_id(
            classify_runs(runs_of([case("a", "failed")], [case("a", "passed")]))
        )
        self.assertEqual(result["a"].classification, FLAKY)

    def test_single_failing_run_is_stable_fail(self) -> None:
        result = by_id(classify_runs(runs_of([case("a", "failed")])))
        self.assertEqual(result["a"].classification, STABLE_FAIL)

    def test_skipped_runs_are_excluded_from_rates(self) -> None:
        result = by_id(
            classify_runs(
                runs_of(
                    [case("a", "passed")],
                    [case("a", "skipped")],
                    [case("a", "passed")],
                )
            )
        )
        a = result["a"]
        self.assertEqual(a.classification, STABLE_PASS)
        self.assertEqual((a.runs, a.passed, a.failed, a.skipped), (3, 2, 0, 1))
        self.assertEqual(a.pass_rate, 1.0)

    def test_only_skipped_is_skipped_only_with_no_rate(self) -> None:
        result = by_id(classify_runs(runs_of([case("a", "skipped")])))
        a = result["a"]
        self.assertEqual(a.classification, SKIPPED_ONLY)
        self.assertIsNone(a.pass_rate)
        self.assertEqual(flakiness_score(a), 0.0)

    def test_empty_input_gives_empty_result(self) -> None:
        self.assertEqual(classify_runs([]), ())
        self.assertEqual(classify_runs(runs_of([])), ())

    def test_results_sorted_by_identifier(self) -> None:
        result = classify_runs(runs_of([case("b", "passed"), case("a", "passed")]))
        self.assertEqual([a.identifier for a in result], ["a", "b"])

    def test_duration_p95_nearest_rank(self) -> None:
        durations = [float(i) for i in range(1, 21)]  # 1..20
        history = [[case("a", "passed", d)] for d in durations]
        result = by_id(classify_runs(runs_of(*history)))
        self.assertEqual(result["a"].duration_p95, 19.0)

    def test_duration_p95_none_without_timed_executions(self) -> None:
        result = by_id(classify_runs(runs_of([case("a", "passed", None)])))
        self.assertIsNone(result["a"].duration_p95)

    def test_non_run_report_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            classify_runs(["not a run"])  # type: ignore[list-item]


class TestRendering(unittest.TestCase):
    def setUp(self) -> None:
        self.aggregates = classify_runs(
            runs_of(
                [case("z", "passed"), case("m", "failed"), case("q", "passed")],
                [case("z", "failed"), case("m", "failed"), case("q", "passed")],
            )
        )

    def test_json_is_sorted_and_ranked_by_flakiness(self) -> None:
        payload = json.loads(render_json(self.aggregates))
        ids = [row["identifier"] for row in payload["tests"]]
        self.assertEqual(ids, ["m", "z", "q"])
        self.assertEqual(payload["tests"][1]["flakiness"], 0.5)
        self.assertEqual(payload["tests"][1]["classification"], NEWLY_REGRESSED)
        self.assertEqual(payload["tests"][0]["classification"], STABLE_FAIL)

    def test_json_is_deterministic(self) -> None:
        self.assertEqual(render_json(self.aggregates), render_json(self.aggregates))

    def test_markdown_table_rows(self) -> None:
        text = render_markdown(self.aggregates)
        lines = text.strip().splitlines()
        self.assertEqual(len(lines), 5)
        self.assertTrue(lines[2].startswith("| 1 | m | stable_fail | 2 | 2 | 0.0000 | 1.0000 |"))
        self.assertTrue(lines[3].startswith("| 2 | z | newly_regressed | 2 | 1 | 0.5000 | 0.5000 |"))
        self.assertTrue(lines[4].startswith("| 3 | q | stable_pass | 2 | 0 | 1.0000 | 0.0000 |"))

    def test_markdown_empty_has_header_only(self) -> None:
        self.assertEqual(len(render_markdown([]).strip().splitlines()), 2)

    def test_render_rejects_wrong_types(self) -> None:
        with self.assertRaises(TypeError):
            render_json([{"identifier": "a"}])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            render_markdown([None])  # type: ignore[list-item]

    def test_ranking_breaks_ties_by_failures_then_identifier(self) -> None:
        # a and b both have flakiness 1.0 and 1 failure; c has flakiness 1.0
        # and 3 failures, so c ranks first, then a and b by identifier.
        # d has flakiness 0.5 and ranks last despite having 2 failures.
        aggs = [
            Aggregate("b", STABLE_FAIL, 1, 0, 1, 0, 0.0, None),
            Aggregate("d", FLAKY, 4, 2, 2, 0, 0.5, None),
            Aggregate("a", STABLE_FAIL, 1, 0, 1, 0, 0.0, None),
            Aggregate("c", STABLE_FAIL, 3, 0, 3, 0, 0.0, None),
        ]
        ids = [row["identifier"] for row in json.loads(render_json(aggs))["tests"]]
        self.assertEqual(ids, ["c", "a", "b", "d"])


if __name__ == "__main__":
    unittest.main()
