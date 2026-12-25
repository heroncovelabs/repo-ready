import dataclasses
import json
import unittest

from repo_ready.junit_flakiness_d25o4_195 import (
    FLAKY,
    NEWLY_REGRESSED,
    SKIPPED_ONLY,
    STABLE_FAIL,
    STABLE_PASS,
    JUnitRun,
    aggregate_runs,
    classify_history,
)


def suite(*cases: str) -> str:
    return "<testsuite>" + "".join(cases) + "</testsuite>"


def ok(name: str, time: str = "1.0") -> str:
    return f'<testcase classname="C" name="{name}" time="{time}"/>'


def bad(name: str, time: str = "1.0") -> str:
    return f'<testcase classname="C" name="{name}" time="{time}"><failure/></testcase>'


def skip(name: str) -> str:
    return f'<testcase classname="C" name="{name}"><skipped/></testcase>'


def run(run_id: str, *cases: str) -> JUnitRun:
    return JUnitRun(run_id, suite(*cases))


def by_id(report, identifier: str):
    matches = [t for t in report.tests if t.identifier == identifier]
    assert len(matches) == 1, identifier
    return matches[0]


class TestClassifyHistory(unittest.TestCase):
    def test_stable_pass_and_stable_fail(self) -> None:
        self.assertEqual(classify_history(["passed", "passed"]), STABLE_PASS)
        self.assertEqual(classify_history(["failed", "failed"]), STABLE_FAIL)

    def test_single_run_is_stable(self) -> None:
        self.assertEqual(classify_history(["passed"]), STABLE_PASS)
        self.assertEqual(classify_history(["failed"]), STABLE_FAIL)

    def test_newly_regressed_after_passing_runs(self) -> None:
        self.assertEqual(
            classify_history(["passed", "passed", "failed", "failed"]),
            NEWLY_REGRESSED,
        )

    def test_failure_then_pass_is_flaky(self) -> None:
        self.assertEqual(classify_history(["failed", "passed"]), FLAKY)

    def test_pass_fail_pass_is_flaky(self) -> None:
        self.assertEqual(classify_history(["passed", "failed", "passed"]), FLAKY)

    def test_recovery_after_regression_is_flaky(self) -> None:
        self.assertEqual(
            classify_history(["passed", "failed", "passed", "failed"]), FLAKY
        )

    def test_skipped_runs_are_ignored(self) -> None:
        self.assertEqual(classify_history(["passed", "skipped", "passed"]), STABLE_PASS)
        self.assertEqual(
            classify_history(["passed", "skipped", "failed"]), NEWLY_REGRESSED
        )

    def test_only_skipped_or_empty_history(self) -> None:
        self.assertEqual(classify_history(["skipped", "skipped"]), SKIPPED_ONLY)
        self.assertEqual(classify_history([]), SKIPPED_ONLY)


class TestJUnitRun(unittest.TestCase):
    def test_empty_run_id_rejected(self) -> None:
        with self.assertRaises(ValueError):
            JUnitRun("   ", "<testsuite/>")

    def test_non_string_fields_rejected(self) -> None:
        with self.assertRaises(TypeError):
            JUnitRun(1, "<testsuite/>")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            JUnitRun("r1", b"<testsuite/>")  # type: ignore[arg-type]


class TestAggregateRuns(unittest.TestCase):
    def test_multi_run_transitions(self) -> None:
        report = aggregate_runs(
            [
                run("r1", ok("stable"), ok("flip"), ok("reg"), bad("broken")),
                run("r2", ok("stable"), bad("flip"), ok("reg"), bad("broken")),
                run("r3", ok("stable"), ok("flip"), bad("reg"), bad("broken")),
                run("r4", ok("stable"), bad("flip"), bad("reg"), bad("broken")),
            ]
        )
        self.assertEqual(report.run_ids, ("r1", "r2", "r3", "r4"))
        self.assertEqual(by_id(report, "C.stable").category, STABLE_PASS)
        self.assertEqual(by_id(report, "C.flip").category, FLAKY)
        self.assertEqual(by_id(report, "C.reg").category, NEWLY_REGRESSED)
        self.assertEqual(by_id(report, "C.broken").category, STABLE_FAIL)

    def test_exact_pass_rate_and_scores(self) -> None:
        report = aggregate_runs(
            [
                run("r1", ok("t")),
                run("r2", bad("t")),
                run("r3", ok("t")),
            ]
        )
        test = by_id(report, "C.t")
        self.assertEqual((test.passed, test.failed, test.skipped), (2, 1, 0))
        self.assertEqual(test.executed, 3)
        self.assertEqual(test.pass_rate, 0.6667)
        self.assertEqual(test.flakiness_score, 0.3333)
        self.assertEqual(test.category, FLAKY)

    def test_skipped_runs_do_not_change_pass_rate(self) -> None:
        report = aggregate_runs(
            [run("r1", ok("t")), run("r2", skip("t")), run("r3", bad("t"))]
        )
        test = by_id(report, "C.t")
        self.assertEqual((test.passed, test.failed, test.skipped), (1, 1, 1))
        self.assertEqual(test.pass_rate, 0.5)
        self.assertEqual(test.category, NEWLY_REGRESSED)

    def test_only_skipped_has_no_pass_rate(self) -> None:
        report = aggregate_runs([run("r1", skip("t")), run("r2", skip("t"))])
        test = by_id(report, "C.t")
        self.assertEqual(test.category, SKIPPED_ONLY)
        self.assertIsNone(test.pass_rate)
        self.assertEqual(test.flakiness_score, 0.0)
        self.assertEqual(test.skipped, 2)

    def test_test_absent_from_some_runs(self) -> None:
        report = aggregate_runs([run("r1", ok("late")), run("r2", ok("x"))])
        self.assertEqual(by_id(report, "C.late").passed, 1)
        self.assertEqual(by_id(report, "C.late").category, STABLE_PASS)

    def test_duration_p95_nearest_rank(self) -> None:
        times = [str(v) for v in range(1, 21)]  # 1..20 seconds
        report = aggregate_runs(
            [run(f"r{i}", ok("t", time=t)) for i, t in enumerate(times)]
        )
        # ceil(0.95 * 20) = 19 -> 19th smallest value
        self.assertEqual(by_id(report, "C.t").duration_p95, 19.0)

    def test_missing_time_counts_as_zero(self) -> None:
        report = aggregate_runs(
            [
                JUnitRun("r1", "<testsuite><testcase classname='C' name='t'/></testsuite>"),
                run("r2", ok("t", time="2.5")),
            ]
        )
        self.assertEqual(by_id(report, "C.t").duration_p95, 2.5)

    def test_duplicate_identifier_in_one_run_uses_failure(self) -> None:
        report = aggregate_runs([run("r1", ok("t"), bad("t")), run("r2", ok("t"))])
        test = by_id(report, "C.t")
        self.assertEqual((test.passed, test.failed), (1, 1))
        self.assertEqual(test.category, FLAKY)

    def test_empty_inputs(self) -> None:
        empty = aggregate_runs([])
        self.assertEqual(empty.run_ids, ())
        self.assertEqual(empty.tests, ())
        self.assertEqual(aggregate_runs([run("r1")]).tests, ())
        self.assertEqual(
            JUnitRun("r1", "").xml_text, ""
        )
        self.assertEqual(aggregate_runs([JUnitRun("r1", "")]).tests, ())

    def test_non_junit_run_rejected(self) -> None:
        with self.assertRaises(TypeError):
            aggregate_runs(["<testsuite/>"])  # type: ignore[list-item]

    def test_doctype_in_run_is_rejected(self) -> None:
        payload = (
            '<!DOCTYPE t [<!ENTITY a "x">]><testsuite><testcase name="&a;"/></testsuite>'
        )
        with self.assertRaisesRegex(ValueError, "DOCTYPE"):
            aggregate_runs([run("r1", ok("t")), JUnitRun("r2", payload)])

    def test_external_and_nested_entity_payloads_are_rejected(self) -> None:
        external = (
            '<!DOCTYPE t [<!ENTITY xxe SYSTEM "file:///etc/passwd">]>'
            '<testsuite><testcase name="&xxe;"/></testsuite>'
        )
        laughs = (
            '<!DOCTYPE t [<!ENTITY a "aaaa"><!ENTITY b "&a;&a;&a;&a;">]>'
            "<testsuite><testcase name='&b;'/></testsuite>"
        )
        for payload in (external, laughs):
            with self.subTest(payload=payload[:30]):
                with self.assertRaisesRegex(ValueError, "DOCTYPE"):
                    aggregate_runs([JUnitRun("r1", payload)])

    def test_malformed_xml_is_rejected_with_run_id(self) -> None:
        with self.assertRaisesRegex(ValueError, "r9"):
            aggregate_runs([JUnitRun("r9", "<testsuite>")])

    def test_bad_time_attribute_is_rejected(self) -> None:
        for value in ("abc", "-1", "nan", "inf"):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    aggregate_runs([run("r1", ok("t", time=value))])

    def test_deterministic(self) -> None:
        runs = [run("r1", bad("b"), ok("a")), run("r2", ok("b"), bad("a"))]
        self.assertEqual(aggregate_runs(runs), aggregate_runs(runs))


class TestReportOutput(unittest.TestCase):
    def sample_report(self):
        return aggregate_runs(
            [
                run("r1", ok("steady"), ok("flip"), ok("reg"), bad("broken"), skip("never")),
                run("r2", ok("steady"), bad("flip"), bad("reg"), bad("broken"), skip("never")),
                run("r3", ok("steady"), ok("flip"), bad("reg"), bad("broken"), skip("never")),
            ]
        )

    def test_category_counts_always_lists_every_category(self) -> None:
        counts = aggregate_runs([]).category_counts()
        self.assertEqual(
            counts,
            {STABLE_PASS: 0, STABLE_FAIL: 0, FLAKY: 0, NEWLY_REGRESSED: 0, SKIPPED_ONLY: 0},
        )

    def test_category_counts(self) -> None:
        counts = self.sample_report().category_counts()
        self.assertEqual(counts[STABLE_PASS], 1)
        self.assertEqual(counts[STABLE_FAIL], 1)
        self.assertEqual(counts[FLAKY], 1)
        self.assertEqual(counts[NEWLY_REGRESSED], 1)
        self.assertEqual(counts[SKIPPED_ONLY], 1)

    def test_ranking_by_flakiness_then_failures_then_identifier(self) -> None:
        report = self.sample_report()
        order = [t.identifier for t in report.ranked()]
        # reg and flip both score 1/3; reg has 2 failures, flip has 1.
        # broken (3 failures), never (skipped only) and steady score 0;
        # among those, failure count then identifier decide.
        self.assertEqual(
            order,
            ["C.reg", "C.flip", "C.broken", "C.never", "C.steady"],
        )

    def test_json_is_sorted_and_deterministic(self) -> None:
        report = self.sample_report()
        text = report.to_json()
        self.assertEqual(text, report.to_json())
        data = json.loads(text)
        self.assertEqual(data["run_ids"], ["r1", "r2", "r3"])
        self.assertEqual(data["tests"][0]["identifier"], "C.reg")
        self.assertEqual(data["tests"][0]["pass_rate"], 0.3333)
        self.assertIsNone(data["tests"][3]["pass_rate"])
        self.assertEqual(list(data["tests"][0].keys()), sorted(data["tests"][0].keys()))
        self.assertEqual(text, json.dumps(data, sort_keys=True, indent=2) + "\n")

    def test_markdown_table_rows_follow_ranking(self) -> None:
        lines = self.sample_report().to_markdown().splitlines()
        self.assertEqual(len(lines), 2 + 5)
        self.assertTrue(lines[0].startswith("| Rank | Test |"))
        self.assertEqual(lines[2], "| 1 | C.reg | newly_regressed | 1 | 2 | 0 | 0.3333 | 1.000 | 0.3333 |")
        self.assertEqual(lines[3], "| 2 | C.flip | flaky | 2 | 1 | 0 | 0.6667 | 1.000 | 0.3333 |")
        self.assertEqual(lines[4], "| 3 | C.broken | stable_fail | 0 | 3 | 0 | 0.0000 | 1.000 | 0.0000 |")
        self.assertIn("| 5 | C.steady | stable_pass | 3 | 0 | 0 | 1.0000 | 1.000 | 0.0000 |", lines)

    def test_markdown_escapes_pipes_and_marks_missing_rate(self) -> None:
        report = aggregate_runs([run("r1", skip("a|b"))])
        self.assertIn("| C.a\\|b |", report.to_markdown())
        self.assertIn("| n/a |", report.to_markdown())

    def test_empty_report_renders(self) -> None:
        report = aggregate_runs([])
        self.assertEqual(len(report.to_markdown().splitlines()), 2)
        self.assertEqual(json.loads(report.to_json())["tests"], [])

    def test_test_flakiness_is_frozen(self) -> None:
        test = by_id(self.sample_report(), "C.flip")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            test.passed = 9  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
