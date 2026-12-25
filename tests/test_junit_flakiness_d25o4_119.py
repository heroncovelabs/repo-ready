import json
import unittest

from repo_ready.junit_flakiness_d25o4_119 import (
    FLAKY,
    NEWLY_REGRESSED,
    SKIPPED_ONLY,
    STABLE_FAIL,
    STABLE_PASS,
    RunInput,
    TestHistory,
    build_report,
    classify_history,
    classify_outcomes,
    collect_histories,
    duration_p95,
    pass_rate,
    report_to_json,
    report_to_markdown,
)


def suite(*cases: str) -> str:
    return "<testsuite>" + "".join(cases) + "</testsuite>"


def ok(name: str, time: str | None = None) -> str:
    attr = f' time="{time}"' if time is not None else ""
    return f'<testcase classname="m" name="{name}"{attr}/>'


def bad(name: str) -> str:
    return f'<testcase classname="m" name="{name}"><failure/></testcase>'


def skip(name: str) -> str:
    return f'<testcase classname="m" name="{name}"><skipped/></testcase>'


class TestClassifyOutcomes(unittest.TestCase):
    def test_stable_pass_and_fail(self) -> None:
        self.assertEqual(classify_outcomes(["passed", "passed"]), STABLE_PASS)
        self.assertEqual(classify_outcomes(["failed"]), STABLE_FAIL)

    def test_newly_regressed_pass_then_fail(self) -> None:
        self.assertEqual(
            classify_outcomes(["passed", "passed", "failed"]), NEWLY_REGRESSED
        )

    def test_flaky_fail_then_pass(self) -> None:
        self.assertEqual(classify_outcomes(["failed", "passed"]), FLAKY)

    def test_flaky_alternating(self) -> None:
        self.assertEqual(
            classify_outcomes(["passed", "failed", "passed", "failed"]), FLAKY
        )

    def test_fail_then_pass_then_fail_is_flaky_not_regressed(self) -> None:
        self.assertEqual(
            classify_outcomes(["failed", "passed", "failed"]), FLAKY
        )

    def test_skipped_runs_are_ignored_for_classification(self) -> None:
        self.assertEqual(
            classify_outcomes(["passed", "skipped", "failed"]), NEWLY_REGRESSED
        )
        self.assertEqual(classify_outcomes(["skipped", "passed"]), STABLE_PASS)
        self.assertEqual(classify_outcomes(["skipped"]), SKIPPED_ONLY)
        self.assertEqual(classify_outcomes(["skipped", "skipped"]), SKIPPED_ONLY)

    def test_empty_history_and_unknown_status_raise(self) -> None:
        with self.assertRaises(ValueError):
            classify_outcomes([])
        with self.assertRaises(ValueError):
            classify_outcomes(["passed", "broken"])


class TestPassRateAndP95(unittest.TestCase):
    def test_pass_rate_exact_and_rounded(self) -> None:
        self.assertEqual(pass_rate(2, 1), 0.666667)
        self.assertEqual(pass_rate(3, 0), 1.0)
        self.assertEqual(pass_rate(0, 4), 0.0)

    def test_pass_rate_none_without_executed_runs(self) -> None:
        self.assertIsNone(pass_rate(0, 0))

    def test_pass_rate_rejects_negative(self) -> None:
        with self.assertRaises(ValueError):
            pass_rate(-1, 2)

    def test_p95_nearest_rank(self) -> None:
        self.assertIsNone(duration_p95([]))
        self.assertEqual(duration_p95([3.0]), 3.0)
        self.assertEqual(duration_p95([5.0, 1.0, 2.0]), 5.0)
        self.assertEqual(duration_p95([float(i) for i in range(1, 21)]), 19.0)
        self.assertEqual(duration_p95([float(i) for i in range(1, 11)]), 10.0)

    def test_p95_rejects_bad_values(self) -> None:
        with self.assertRaises(ValueError):
            duration_p95([1.0, -0.5])
        with self.assertRaises(ValueError):
            duration_p95([float("nan")])


class TestCollectHistories(unittest.TestCase):
    def test_multi_run_transitions_and_durations(self) -> None:
        runs = [
            RunInput("r1", suite(ok("a", "1.5"), bad("b"), ok("c"))),
            RunInput("r2", suite(ok("a", "2.5"), ok("b", "0.5"), bad("c"))),
            RunInput("r3", suite(bad("a", ), ok("b", "1.0"))),
        ]
        histories = {h.identifier: h for h in collect_histories(runs)}
        self.assertEqual(
            histories["m.a"],
            TestHistory("m.a", ("passed", "passed", "failed"), (1.5, 2.5)),
        )
        self.assertEqual(histories["m.b"].outcomes, ("failed", "passed", "passed"))
        self.assertEqual(histories["m.b"].durations, (0.5, 1.0))
        self.assertEqual(histories["m.c"].outcomes, ("passed", "failed"))

    def test_absent_test_contributes_no_outcome(self) -> None:
        histories = {
            h.identifier: h
            for h in collect_histories(
                [RunInput("r1", suite(ok("a"))), RunInput("r2", suite(bad("b")))]
            )
        }
        self.assertEqual(histories["m.a"].outcomes, ("passed",))
        self.assertEqual(histories["m.b"].outcomes, ("failed",))

    def test_duplicate_case_in_one_run_failure_wins(self) -> None:
        histories = collect_histories(
            [RunInput("r1", suite(ok("a"), bad("a")))]
        )
        self.assertEqual(histories[0].outcomes, ("failed",))

    def test_validation_errors(self) -> None:
        with self.assertRaises(ValueError):
            collect_histories([])
        with self.assertRaises(ValueError):
            collect_histories([RunInput("  ", suite(ok("a")))])
        with self.assertRaises(ValueError):
            collect_histories(
                [RunInput("r1", suite(ok("a"))), RunInput("r1", suite(ok("a")))]
            )
        with self.assertRaises(TypeError):
            collect_histories([RunInput(3, suite(ok("a")))])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            collect_histories([("r1", suite(ok("a")))])  # type: ignore[list-item]

    def test_doctype_report_is_rejected(self) -> None:
        xml = '<!DOCTYPE t [<!ENTITY x "y">]><testsuite><testcase name="&x;"/></testsuite>'
        with self.assertRaisesRegex(ValueError, "DOCTYPE"):
            collect_histories([RunInput("r1", xml)])

    def test_empty_suites_give_no_tests(self) -> None:
        self.assertEqual(
            collect_histories([RunInput("r1", "<testsuites/>"), RunInput("r2", "")]),
            (),
        )


class TestBuildReport(unittest.TestCase):
    def setUp(self) -> None:
        self.runs = [
            RunInput("run-1", suite(ok("steady"), bad("broken"), ok("wobbly"), skip("off"))),
            RunInput("run-2", suite(ok("steady"), bad("broken"), bad("wobbly"), skip("off"))),
            RunInput("run-3", suite(ok("steady"), bad("broken"), ok("wobbly"), ok("off"))),
            RunInput("run-4", suite(ok("steady"), bad("broken"), ok("wobbly"))),
            RunInput("run-5", suite(ok("steady"), bad("reg"), ok("wobbly"))),
        ]

    def test_classifications(self) -> None:
        report = build_report(self.runs)
        by_name = {test.identifier: test for test in report.tests}
        self.assertEqual(by_name["m.steady"].classification, STABLE_PASS)
        self.assertEqual(by_name["m.broken"].classification, STABLE_FAIL)
        self.assertEqual(by_name["m.wobbly"].classification, FLAKY)
        self.assertEqual(by_name["m.off"].classification, STABLE_PASS)
        self.assertEqual(report.run_labels, ("run-1", "run-2", "run-3", "run-4", "run-5"))

    def test_exact_numbers_for_flaky_test(self) -> None:
        test = {t.identifier: t for t in build_report(self.runs).tests}["m.wobbly"]
        self.assertEqual(test.runs, 5)
        self.assertEqual((test.passed, test.failed, test.skipped), (4, 1, 0))
        self.assertEqual(test.pass_rate, 0.8)
        self.assertEqual(test.failure_count, 1)
        self.assertIsNone(test.duration_p95)

    def test_skipped_counts_and_pass_rate_excludes_skips(self) -> None:
        test = {t.identifier: t for t in build_report(self.runs).tests}["m.off"]
        self.assertEqual((test.runs, test.passed, test.failed, test.skipped), (3, 1, 0, 2))
        self.assertEqual(test.pass_rate, 1.0)

    def test_newly_regressed_is_classified(self) -> None:
        test = {t.identifier: t for t in build_report(self.runs).tests}
        self.assertEqual(test["m.reg"].classification, STABLE_FAIL)
        runs = [RunInput("a", suite(ok("x"))), RunInput("b", suite(ok("x"))),
                RunInput("c", suite(bad("x")))]
        self.assertEqual(build_report(runs).tests[0].classification, NEWLY_REGRESSED)

    def test_ranking_flaky_first_then_failures(self) -> None:
        names = [t.identifier for t in build_report(self.runs).tests]
        self.assertEqual(names[0], "m.wobbly")
        self.assertLess(names.index("m.broken"), names.index("m.steady"))

    def test_all_skipped_test_is_skipped_only(self) -> None:
        report = build_report([RunInput("a", suite(skip("s")))])
        self.assertEqual(report.tests[0].classification, SKIPPED_ONLY)
        self.assertIsNone(report.tests[0].pass_rate)
        self.assertEqual(report.count(SKIPPED_ONLY), 1)

    def test_classify_history_direct(self) -> None:
        result = classify_history(TestHistory("x", ("failed", "failed"), ()))
        self.assertEqual(result.classification, STABLE_FAIL)
        self.assertEqual(result.pass_rate, 0.0)
        self.assertEqual(result.failure_count, 2)

    def test_entity_expansion_payload_is_rejected_by_build_report(self) -> None:
        laughs = (
            '<!DOCTYPE t [<!ENTITY a "aaaa"><!ENTITY b "&a;&a;&a;&a;">]>'
            "<testsuite><testcase name='&b;'/></testsuite>"
        )
        with self.assertRaisesRegex(ValueError, "DOCTYPE"):
            build_report([RunInput("r1", suite(ok("a"))), RunInput("r2", laughs)])

    def test_empty_suites_only_report(self) -> None:
        report = build_report([RunInput("a", "<testsuite/>")])
        self.assertEqual(report.tests, ())
        self.assertEqual(report.run_labels, ("a",))


class TestRendering(unittest.TestCase):
    def setUp(self) -> None:
        self.report = build_report(
            [
                RunInput("r1", suite(ok("a", "1"), bad("b"))),
                RunInput("r2", suite(bad("a", ), ok("b", "2"))),
            ]
        )

    def test_json_is_sorted_and_deterministic(self) -> None:
        text = report_to_json(self.report)
        self.assertEqual(text, report_to_json(self.report))
        data = json.loads(text)
        self.assertEqual(
            list(data),
            ["run_labels", "summary", "tests"],
        )
        self.assertEqual(data["summary"][FLAKY], 1)
        self.assertEqual(data["summary"][NEWLY_REGRESSED], 1)
        self.assertEqual(data["tests"][0]["pass_rate"], 0.5)
        self.assertEqual(data["tests"][0]["duration_p95"], 1.0)

    def test_markdown_table_rows_in_rank_order(self) -> None:
        text = report_to_markdown(self.report)
        lines = text.splitlines()
        self.assertEqual(lines[0], "# Flaky test triage")
        self.assertIn(
            "| 1 | m.a | newly_regressed | 2 | 1 | 1 | 0 | 0.500000 | 1 | 1.000000 |",
            lines,
        )
        self.assertIn("| 2 | m.b | flaky | 2 | 1 | 1 | 0 | 0.500000 | 1 | 2.000000 |", lines)


if __name__ == "__main__":
    unittest.main()
