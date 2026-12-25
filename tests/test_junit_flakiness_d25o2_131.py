import dataclasses
import json
import unittest

from repo_ready.junit_flakiness_d25o2_131 import (
    FLAKY,
    NEWLY_REGRESSED,
    STABLE_FAIL,
    STABLE_PASS,
    CaseResult,
    RunReport,
    classify_runs,
    parse_junit_run,
    render_json,
    render_markdown,
)


def _run(name: str, **outcomes: str) -> RunReport:
    cases = tuple(CaseResult(identifier=k, status=v) for k, v in outcomes.items())
    return RunReport(name=name, cases=cases)


def _case(report, identifier):
    for test in report.tests:
        if test.identifier == identifier:
            return test
    raise AssertionError(f"{identifier} not in report")


class TestParseJunitRun(unittest.TestCase):
    def test_counts_statuses_and_durations(self) -> None:
        xml = (
            '<testsuites><testsuite name="s">'
            '<testcase classname="C" name="ok" time="0.5"/>'
            '<testcase classname="C" name="bad" time="1.25"><failure/></testcase>'
            '<testcase name="err"><error/></testcase>'
            '<testcase classname="C" name="skip"><skipped/></testcase>'
            "</testsuite></testsuites>"
        )
        run = parse_junit_run("run-1", xml)
        self.assertEqual(run.name, "run-1")
        self.assertEqual(
            run.cases,
            (
                CaseResult("C.ok", "passed", 0.5),
                CaseResult("C.bad", "failed", 1.25),
                CaseResult("err", "failed", 0.0),
                CaseResult("C.skip", "skipped", 0.0),
            ),
        )

    def test_empty_inputs_yield_no_cases(self) -> None:
        self.assertEqual(parse_junit_run("r", "").cases, ())
        self.assertEqual(parse_junit_run("r", "  \n").cases, ())
        self.assertEqual(parse_junit_run("r", "<testsuites/>").cases, ())

    def test_blank_run_name_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_junit_run("  ", "<testsuite/>")

    def test_wrong_types_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_junit_run(1, "<testsuite/>")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            parse_junit_run("r", b"<testsuite/>")  # type: ignore[arg-type]

    def test_invalid_time_rejected(self) -> None:
        for bad in ("abc", "-1", "nan", "inf"):
            xml = f'<testsuite><testcase name="a" time="{bad}"/></testsuite>'
            with self.assertRaises(ValueError):
                parse_junit_run("r", xml)

    def test_doctype_and_entities_rejected(self) -> None:
        xml = (
            '<!DOCTYPE t [<!ENTITY xxe SYSTEM "file:///etc/passwd">]>'
            '<testsuite><testcase name="&xxe;"/></testsuite>'
        )
        with self.assertRaisesRegex(ValueError, "DOCTYPE"):
            parse_junit_run("r", xml)

    def test_undefined_entity_reference_rejected(self) -> None:
        # Without a DOCTYPE the entity is undefined, so parsing must fail closed.
        xml = '<testsuite><testcase name="&xxe;"/></testsuite>'
        with self.assertRaises(ValueError):
            parse_junit_run("r", xml)

    def test_malformed_xml_rejected_without_content(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            parse_junit_run("r", "<testsuite>token=hunter2")
        self.assertNotIn("hunter2", str(ctx.exception))


class TestClassifyTransitions(unittest.TestCase):
    def test_stable_pass_and_stable_fail(self) -> None:
        report = classify_runs(
            [
                _run("r1", a="passed", b="failed"),
                _run("r2", a="passed", b="failed"),
            ]
        )
        self.assertEqual(report.run_count, 2)
        a = _case(report, "a")
        self.assertEqual(a.classification, STABLE_PASS)
        self.assertEqual((a.runs_total, a.runs_passed, a.runs_failed), (2, 2, 0))
        self.assertEqual(a.pass_rate, 1.0)
        b = _case(report, "b")
        self.assertEqual(b.classification, STABLE_FAIL)
        self.assertEqual(b.pass_rate, 0.0)

    def test_flaky_when_both_outcomes_seen(self) -> None:
        report = classify_runs(
            [
                _run("r1", a="failed"),
                _run("r2", a="passed"),
                _run("r3", a="failed"),
                _run("r4", a="passed"),
            ]
        )
        a = _case(report, "a")
        self.assertEqual(a.classification, FLAKY)
        self.assertEqual((a.runs_passed, a.runs_failed), (2, 2))
        self.assertEqual(a.pass_rate, 0.5)

    def test_newly_regressed_only_when_last_run_fails_after_passes(self) -> None:
        report = classify_runs(
            [
                _run("r1", a="passed"),
                _run("r2", a="passed"),
                _run("r3", a="failed"),
            ]
        )
        a = _case(report, "a")
        self.assertEqual(a.classification, NEWLY_REGRESSED)
        self.assertEqual(a.pass_rate, 0.6667)

    def test_failure_then_recovery_is_flaky_not_regressed(self) -> None:
        report = classify_runs(
            [_run("r1", a="passed"), _run("r2", a="failed"), _run("r3", a="passed")]
        )
        self.assertEqual(_case(report, "a").classification, FLAKY)

    def test_single_failing_run_is_stable_fail(self) -> None:
        report = classify_runs([_run("r1", a="failed")])
        self.assertEqual(_case(report, "a").classification, STABLE_FAIL)

    def test_regression_then_fix_then_regression_is_flaky(self) -> None:
        report = classify_runs(
            [
                _run("r1", a="passed"),
                _run("r2", a="failed"),
                _run("r3", a="passed"),
                _run("r4", a="failed"),
            ]
        )
        self.assertEqual(_case(report, "a").classification, FLAKY)

    def test_test_absent_from_some_runs(self) -> None:
        report = classify_runs(
            [_run("r1", a="passed"), _run("r2"), _run("r3", a="passed")]
        )
        a = _case(report, "a")
        self.assertEqual((a.runs_total, a.runs_passed), (2, 2))
        self.assertEqual(a.classification, STABLE_PASS)

    def test_by_classification_filters_in_identifier_order(self) -> None:
        report = classify_runs([_run("r1", b="failed", a="passed", c="failed")])
        self.assertEqual(
            [t.identifier for t in report.by_classification(STABLE_FAIL)],
            ["b", "c"],
        )

    def test_empty_history(self) -> None:
        report = classify_runs([])
        self.assertEqual((report.run_count, report.tests), (0, ()))

    def test_run_with_no_cases(self) -> None:
        report = classify_runs([_run("r1")])
        self.assertEqual((report.run_count, report.tests), (1, ()))

    def test_wrong_run_type_rejected(self) -> None:
        with self.assertRaises(TypeError):
            classify_runs(["not a run"])  # type: ignore[list-item]


class TestSkippedAndMetrics(unittest.TestCase):
    def test_skipped_runs_excluded_from_pass_rate(self) -> None:
        report = classify_runs(
            [
                _run("r1", a="passed"),
                _run("r2", a="skipped"),
                _run("r3", a="failed"),
            ]
        )
        a = _case(report, "a")
        self.assertEqual((a.runs_total, a.runs_skipped), (3, 1))
        self.assertEqual((a.runs_passed, a.runs_failed), (1, 1))
        self.assertEqual(a.pass_rate, 0.5)
        self.assertEqual(a.classification, NEWLY_REGRESSED)

    def test_only_skipped_has_no_pass_rate_and_is_stable_pass(self) -> None:
        report = classify_runs([_run("r1", a="skipped"), _run("r2", a="skipped")])
        a = _case(report, "a")
        self.assertEqual(a.classification, STABLE_PASS)
        self.assertIsNone(a.pass_rate)
        self.assertIsNone(a.duration_p95)
        self.assertEqual((a.runs_passed, a.runs_failed, a.runs_skipped), (0, 0, 2))

    def test_skipped_durations_ignored_for_p95(self) -> None:
        runs = [
            RunReport("r1", (CaseResult("a", "passed", 1.0),)),
            RunReport("r2", (CaseResult("a", "skipped", 99.0),)),
        ]
        self.assertEqual(_case(classify_runs(runs), "a").duration_p95, 1.0)

    def test_nearest_rank_p95(self) -> None:
        durations = [float(i) for i in range(1, 21)]  # 1..20
        runs = [
            RunReport(f"r{i}", (CaseResult("a", "passed", d),))
            for i, d in enumerate(durations)
        ]
        # ceil(0.95 * 20) = 19 -> 19th smallest value
        self.assertEqual(_case(classify_runs(runs), "a").duration_p95, 19.0)

    def test_p95_single_value(self) -> None:
        runs = [RunReport("r1", (CaseResult("a", "failed", 0.25),))]
        self.assertEqual(_case(classify_runs(runs), "a").duration_p95, 0.25)

    def test_pass_rate_rounded_to_four_places(self) -> None:
        report = classify_runs(
            [_run("r1", a="passed"), _run("r2", a="passed"), _run("r3", a="failed")]
        )
        self.assertEqual(_case(report, "a").pass_rate, 0.6667)


class TestRendering(unittest.TestCase):
    def _report(self):
        return classify_runs(
            [
                _run("r1", a="passed", b="failed", c="passed"),
                _run("r2", a="failed", b="failed", c="passed"),
            ]
        )

    def test_json_is_sorted_and_exact(self) -> None:
        text = render_json(self._report())
        self.assertEqual(text, render_json(self._report()))
        payload = json.loads(text)
        self.assertEqual(payload["run_count"], 2)
        first = payload["tests"][0]
        self.assertEqual(
            first,
            {
                "identifier": "a",
                "classification": NEWLY_REGRESSED,
                "runs_total": 2,
                "runs_passed": 1,
                "runs_failed": 1,
                "runs_skipped": 0,
                "pass_rate": 0.5,
                "duration_p95": 0.0,
            },
        )

    def test_markdown_ranks_by_flakiness_then_failures(self) -> None:
        md = render_markdown(self._report())
        # Data rows start with a digit rank; header and separator rows do not.
        rows = [line for line in md.splitlines() if line[:2] == "| " and line[2:3].isdigit()]
        # b: stable fail, flakiness 1.0; a: newly regressed, 0.5; c: stable pass, 0.0
        self.assertEqual(len(rows), 3)
        self.assertIn("| 1 | b |", rows[0])
        self.assertIn("| 2 | a |", rows[1])
        self.assertIn("| 3 | c |", rows[2])

    def test_markdown_empty_report(self) -> None:
        md = render_markdown(classify_runs([]))
        self.assertTrue(md.startswith("# Flaky test triage (0 runs)"))

    def test_markdown_tie_broken_by_failure_count(self) -> None:
        # x and y are both stable failures (flakiness 1.0); y fails twice, x once.
        report = classify_runs(
            [_run("r1", x="failed", y="failed"), _run("r2", y="failed")]
        )
        rows = [
            line
            for line in render_markdown(report).splitlines()
            if line[:2] == "| " and line[2:3].isdigit()
        ]
        self.assertIn("| 1 | y |", rows[0])
        self.assertIn("| 2 | x |", rows[1])

    def test_results_are_frozen(self) -> None:
        test = _case(self._report(), "a")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            test.runs_total = 9  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
