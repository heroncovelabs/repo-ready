import json
import unittest

from repo_ready.junit_flakiness_d25o6a_107 import (
    FLAKY,
    NEWLY_REGRESSED,
    STABLE_FAIL,
    STABLE_PASS,
    CaseRecord,
    RunReport,
    TestHistory,
    aggregate_runs,
    analyze_runs,
    duration_p95,
    parse_run_xml,
    render_json,
    render_markdown,
)


def suite(*cases: tuple[str, str, str]) -> str:
    """Build a JUnit testsuite from (name, status, time) triples."""
    parts = []
    for name, status, time in cases:
        attrs = f'classname="pkg" name="{name}" time="{time}"'
        if status == "fail":
            parts.append(f"<testcase {attrs}><failure/></testcase>")
        elif status == "skip":
            parts.append(f"<testcase {attrs}><skipped/></testcase>")
        else:
            parts.append(f"<testcase {attrs}/>")
    return "<testsuites><testsuite>" + "".join(parts) + "</testsuite></testsuites>"


def run(label: str, *statuses: tuple[str, str]) -> RunReport:
    return RunReport(
        label=label,
        cases=tuple(CaseRecord(name, status, 0.5) for name, status in statuses),
    )


class TestParseRunXml(unittest.TestCase):
    def test_statuses_and_durations(self) -> None:
        report = parse_run_xml(
            "r1",
            suite(("a", "pass", "1.5"), ("b", "fail", "0.25"), ("c", "skip", "")),
        )
        self.assertEqual(report.label, "r1")
        self.assertEqual(
            report.cases,
            (
                CaseRecord("pkg.a", "passed", 1.5),
                CaseRecord("pkg.b", "failed", 0.25),
                CaseRecord("pkg.c", "skipped", 0.0),
            ),
        )

    def test_empty_suite_has_no_cases(self) -> None:
        self.assertEqual(parse_run_xml("r", "<testsuites/>").cases, ())
        self.assertEqual(parse_run_xml("r", "   ").cases, ())

    def test_doctype_is_rejected(self) -> None:
        xml = (
            '<!DOCTYPE t [<!ENTITY x SYSTEM "file:///etc/passwd">]>'
            '<testsuite><testcase name="&x;"/></testsuite>'
        )
        with self.assertRaisesRegex(ValueError, "DOCTYPE"):
            parse_run_xml("r", xml)

    def test_malformed_xml_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_run_xml("r", "<testsuite>")

    def test_invalid_time_is_rejected(self) -> None:
        for bad in ("-1", "nan", "inf", "soon"):
            with self.assertRaises(ValueError):
                parse_run_xml("r", suite(("a", "pass", bad)))

    def test_empty_label_and_wrong_types(self) -> None:
        with self.assertRaises(ValueError):
            parse_run_xml("  ", "<testsuite/>")
        with self.assertRaises(TypeError):
            parse_run_xml(1, "<testsuite/>")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            parse_run_xml("r", b"<testsuite/>")  # type: ignore[arg-type]


class TestAggregateRuns(unittest.TestCase):
    def setUp(self) -> None:
        self.runs = [
            run(
                "1",
                ("always_pass", "passed"),
                ("always_fail", "failed"),
                ("flip", "passed"),
                ("regress", "passed"),
                ("recovered", "failed"),
                ("skipper", "skipped"),
            ),
            run(
                "2",
                ("always_pass", "passed"),
                ("always_fail", "failed"),
                ("flip", "failed"),
                ("regress", "passed"),
                ("recovered", "passed"),
                ("skipper", "skipped"),
            ),
            run(
                "3",
                ("always_pass", "passed"),
                ("always_fail", "failed"),
                ("flip", "passed"),
                ("regress", "failed"),
                ("skipper", "skipped"),
            ),
        ]

    def by_id(self, histories: tuple[TestHistory, ...]) -> dict[str, TestHistory]:
        return {history.identifier: history for history in histories}

    def test_transitions(self) -> None:
        histories = self.by_id(aggregate_runs(self.runs))
        self.assertEqual(histories["always_pass"].classification, STABLE_PASS)
        self.assertEqual(histories["always_fail"].classification, STABLE_FAIL)
        self.assertEqual(histories["flip"].classification, FLAKY)
        self.assertEqual(histories["regress"].classification, NEWLY_REGRESSED)
        self.assertEqual(histories["recovered"].classification, FLAKY)
        self.assertEqual(histories["skipper"].classification, STABLE_PASS)

    def test_exact_counts_and_pass_rates(self) -> None:
        histories = self.by_id(aggregate_runs(self.runs))
        flip = histories["flip"]
        self.assertEqual(
            (flip.runs_observed, flip.passed, flip.failed, flip.skipped),
            (3, 2, 1, 0),
        )
        self.assertEqual(flip.pass_rate, 0.6667)
        self.assertEqual(flip.failure_count, 1)
        self.assertEqual(histories["recovered"].pass_rate, 0.5)
        self.assertEqual(histories["always_fail"].pass_rate, 0.0)

    def test_skipped_only_test_has_no_pass_rate(self) -> None:
        skipper = self.by_id(aggregate_runs(self.runs))["skipper"]
        self.assertIsNone(skipper.pass_rate)
        self.assertEqual(skipper.skipped, 3)
        self.assertEqual(skipper.runs_observed, 3)

    def test_skipped_runs_do_not_break_regression(self) -> None:
        runs = [
            run("1", ("t", "passed")),
            run("2", ("t", "skipped")),
            run("3", ("t", "failed")),
        ]
        self.assertEqual(aggregate_runs(runs)[0].classification, NEWLY_REGRESSED)

    def test_failure_after_flaky_history_is_flaky(self) -> None:
        runs = [
            run("1", ("t", "failed")),
            run("2", ("t", "passed")),
            run("3", ("t", "failed")),
        ]
        self.assertEqual(aggregate_runs(runs)[0].classification, FLAKY)

    def test_ranking_by_flakiness_then_failures_then_name(self) -> None:
        identifiers = [h.identifier for h in aggregate_runs(self.runs)]
        self.assertEqual(
            identifiers,
            ["always_fail", "recovered", "flip", "regress", "always_pass", "skipper"],
        )

    def test_empty_and_wrong_inputs(self) -> None:
        self.assertEqual(aggregate_runs([]), ())
        with self.assertRaises(TypeError):
            aggregate_runs("runs")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            aggregate_runs([object()])  # type: ignore[list-item]


class TestDurationP95(unittest.TestCase):
    def test_nearest_rank(self) -> None:
        values = [i / 100 for i in range(1, 21)]  # 0.01 .. 0.20
        self.assertEqual(duration_p95(values), 0.19)
        self.assertEqual(duration_p95([0.3]), 0.3)
        self.assertEqual(duration_p95([]), 0.0)

    def test_invalid_values(self) -> None:
        with self.assertRaises(ValueError):
            duration_p95([1.0, -0.5])
        with self.assertRaises(ValueError):
            duration_p95([float("nan")])
        with self.assertRaises(TypeError):
            duration_p95("12")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            duration_p95([True])


class TestRendering(unittest.TestCase):
    def setUp(self) -> None:
        self.histories = aggregate_runs(
            [
                run("1", ("a|b", "passed"), ("c", "failed")),
                run("2", ("a|b", "failed"), ("c", "failed")),
            ]
        )

    def test_json_is_sorted_and_summarised(self) -> None:
        text = render_json(self.histories)
        self.assertEqual(text, render_json(self.histories))
        data = json.loads(text)
        self.assertEqual(data["summary"][STABLE_FAIL], 1)
        self.assertEqual(data["summary"][FLAKY], 0)
        self.assertEqual(data["tests"][0]["identifier"], "c")
        self.assertEqual(data["tests"][1]["pass_rate"], 0.5)

    def test_json_empty(self) -> None:
        data = json.loads(render_json([]))
        self.assertEqual(data["tests"], [])
        self.assertEqual(sum(data["summary"].values()), 0)

    def test_markdown_table(self) -> None:
        lines = render_markdown(self.histories).splitlines()
        self.assertEqual(lines[0].split("|")[1].strip(), "Test")
        self.assertEqual(lines[2], "| c | stable_fail | 2 | 0.0000 | 2 | 0.500 |")
        self.assertIn(r"a\|b", lines[3])

    def test_markdown_skipped_only_shows_na(self) -> None:
        histories = aggregate_runs([run("1", ("s", "skipped"))])
        self.assertIn("| n/a |", render_markdown(histories))

    def test_renderers_reject_wrong_types(self) -> None:
        with self.assertRaises(TypeError):
            render_json([object()])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            render_markdown([object()])  # type: ignore[list-item]


class TestAnalyzeRuns(unittest.TestCase):
    def test_end_to_end(self) -> None:
        histories = analyze_runs(
            [
                ("ci-1", suite(("t", "pass", "0.1"))),
                ("ci-2", suite(("t", "fail", "0.1"))),
            ]
        )
        self.assertEqual(histories[0].classification, NEWLY_REGRESSED)
        self.assertIsInstance(histories[0], TestHistory)

    def test_bad_pair_shape_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            analyze_runs([("only-label",)])  # type: ignore[list-item]


if __name__ == "__main__":
    unittest.main()
