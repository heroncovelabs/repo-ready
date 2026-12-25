import json
import unittest

from repo_ready.junit_flakiness_d25o6a_055 import (
    CATEGORIES,
    FLAKY,
    NEWLY_REGRESSED,
    STABLE_FAIL,
    STABLE_PASS,
    aggregate_runs,
    parse_junit_cases,
    render_json,
    render_markdown,
)


def suite(*cases: str) -> str:
    return '<?xml version="1.0"?>\n<testsuites><testsuite name="s">' + "".join(cases) + "</testsuite></testsuites>"


def ok(name: str, time: str | None = None) -> str:
    attr = "" if time is None else f' time="{time}"'
    return f'<testcase classname="pkg" name="{name}"{attr}/>'


def bad(name: str, time: str | None = None) -> str:
    attr = "" if time is None else f' time="{time}"'
    return f'<testcase classname="pkg" name="{name}"{attr}><failure message="m">secret=hunter2</failure></testcase>'


def skip(name: str) -> str:
    return f'<testcase classname="pkg" name="{name}"><skipped/></testcase>'


def run_of(*cases: str) -> str:
    return suite(*cases)


def classify(*runs: str):
    report = aggregate_runs([(f"r{i}", xml) for i, xml in enumerate(runs, start=1)])
    return {t.identifier: t for t in report.tests}, report


class TestParseJunitXml(unittest.TestCase):
    def test_parses_testsuites_with_durations_and_statuses(self) -> None:
        cases = parse_junit_cases(suite(ok("a", "0.5"), bad("b"), skip("c")))
        self.assertEqual(
            [(c.identifier, c.status, c.duration_seconds) for c in cases],
            [("pkg.a", "passed", 0.5), ("pkg.b", "failed", None), ("pkg.c", "skipped", None)],
        )

    def test_rejects_doctype_fail_closed(self) -> None:
        payload = '<?xml version="1.0"?><!DOCTYPE testsuites><testsuites/>'
        with self.assertRaises(ValueError):
            parse_junit_cases(payload)

    def test_rejects_entity_expansion_payload(self) -> None:
        payload = (
            '<?xml version="1.0"?>\n'
            '<!DOCTYPE lolz [<!ENTITY lol "lol"><!ENTITY lol2 "&lol;&lol;">]>\n'
            "<testsuites><testsuite><testcase name=\"&lol2;\"/></testsuite></testsuites>"
        )
        with self.assertRaises(ValueError) as ctx:
            parse_junit_cases(payload)
        self.assertNotIn("lol", str(ctx.exception))

    def test_rejects_external_entity_declared_without_doctype_case_variant(self) -> None:
        payload = '<testsuites><!entity x SYSTEM "file:///etc/passwd"><testsuite/></testsuites>'
        with self.assertRaises(ValueError):
            parse_junit_cases(payload)

    def test_rejects_malformed_and_wrong_root(self) -> None:
        with self.assertRaises(ValueError):
            parse_junit_cases("<testsuites><testsuite></testsuites>")
        with self.assertRaises(ValueError):
            parse_junit_cases("<report/>")

    def test_rejects_blank_document_and_non_string(self) -> None:
        with self.assertRaises(ValueError):
            parse_junit_cases("   \n")
        with self.assertRaises(TypeError):
            parse_junit_cases(b"<testsuites/>")  # type: ignore[arg-type]

    def test_rejects_invalid_time_attribute(self) -> None:
        with self.assertRaises(ValueError):
            parse_junit_cases(suite(ok("a", "soon")))
        with self.assertRaises(ValueError):
            parse_junit_cases(suite(ok("a", "-1")))
        with self.assertRaises(ValueError):
            parse_junit_cases(suite(ok("a", "nan")))


class TestMultiRunTransitions(unittest.TestCase):
    def test_stable_pass(self) -> None:
        tests, _ = classify(run_of(ok("t")), run_of(ok("t")), run_of(ok("t")))
        self.assertEqual(tests["pkg.t"].category, STABLE_PASS)
        self.assertEqual(tests["pkg.t"].pass_rate, 1.0)
        self.assertEqual(tests["pkg.t"].flip_rate, 0.0)

    def test_stable_fail(self) -> None:
        tests, _ = classify(run_of(bad("t")), run_of(bad("t")))
        self.assertEqual(tests["pkg.t"].category, STABLE_FAIL)
        self.assertEqual(tests["pkg.t"].pass_rate, 0.0)

    def test_newly_regressed_pass_then_fail_streak(self) -> None:
        tests, _ = classify(run_of(ok("t")), run_of(ok("t")), run_of(bad("t")), run_of(bad("t")))
        self.assertEqual(tests["pkg.t"].category, NEWLY_REGRESSED)
        self.assertEqual((tests["pkg.t"].passed, tests["pkg.t"].failed), (2, 2))

    def test_single_failure_after_passes_is_newly_regressed(self) -> None:
        tests, _ = classify(run_of(ok("t")), run_of(bad("t")))
        self.assertEqual(tests["pkg.t"].category, NEWLY_REGRESSED)

    def test_fail_then_pass_is_flaky_not_regressed(self) -> None:
        tests, _ = classify(run_of(bad("t")), run_of(ok("t")))
        self.assertEqual(tests["pkg.t"].category, FLAKY)

    def test_alternating_outcomes_are_flaky_with_exact_flip_rate(self) -> None:
        tests, _ = classify(run_of(ok("t")), run_of(bad("t")), run_of(ok("t")), run_of(ok("t")))
        history = tests["pkg.t"]
        self.assertEqual(history.category, FLAKY)
        self.assertEqual(history.flip_rate, 2 / 3)
        self.assertEqual((history.passed, history.runs_executed), (3, 4))
        self.assertEqual(history.pass_rate, 0.75)

    def test_regression_after_earlier_failure_is_flaky(self) -> None:
        tests, _ = classify(run_of(bad("t")), run_of(ok("t")), run_of(bad("t")))
        self.assertEqual(tests["pkg.t"].category, FLAKY)

    def test_absent_runs_are_not_counted(self) -> None:
        tests, _ = classify(run_of(ok("t")), run_of(), run_of(bad("t")))
        self.assertEqual(tests["pkg.t"].category, NEWLY_REGRESSED)
        self.assertEqual(tests["pkg.t"].outcomes, ("passed", "absent", "failed"))
        self.assertEqual(tests["pkg.t"].runs_executed, 2)

    def test_run_order_drives_classification(self) -> None:
        forward, _ = classify(run_of(ok("t")), run_of(bad("t")))
        backward, _ = classify(run_of(bad("t")), run_of(ok("t")))
        self.assertEqual(forward["pkg.t"].category, NEWLY_REGRESSED)
        self.assertEqual(backward["pkg.t"].category, FLAKY)

    def test_duplicate_identifier_in_one_run_fails_if_any_copy_fails(self) -> None:
        tests, _ = classify(run_of(ok("t"), bad("t")), run_of(ok("t")))
        self.assertEqual(tests["pkg.t"].outcomes, ("failed", "passed"))

    def test_duplicate_run_id_rejected(self) -> None:
        with self.assertRaises(ValueError):
            aggregate_runs([("r1", run_of(ok("t"))), ("r1", run_of(ok("t")))])


class TestSkippedAndEmpty(unittest.TestCase):
    def test_skipped_outcomes_excluded_from_pass_rate(self) -> None:
        tests, _ = classify(run_of(skip("t")), run_of(ok("t")), run_of(skip("t")), run_of(ok("t")))
        history = tests["pkg.t"]
        self.assertEqual(history.category, STABLE_PASS)
        self.assertEqual(history.skipped, 2)
        self.assertEqual(history.runs_executed, 2)
        self.assertEqual(history.pass_rate, 1.0)

    def test_skipped_between_pass_and_fail_does_not_break_transition(self) -> None:
        tests, _ = classify(run_of(ok("t")), run_of(skip("t")), run_of(bad("t")))
        self.assertEqual(tests["pkg.t"].category, NEWLY_REGRESSED)

    def test_test_only_skipped_is_not_classified(self) -> None:
        _, report = classify(run_of(skip("t")), run_of(skip("t")))
        self.assertEqual(report.tests, ())
        self.assertEqual(report.not_executed, ("pkg.t",))

    def test_empty_suites_yield_no_tests(self) -> None:
        _, report = classify("<testsuites/>", "<testsuites><testsuite/></testsuites>")
        self.assertEqual(report.tests, ())
        self.assertEqual(report.not_executed, ())
        self.assertEqual(report.counts, {c: 0 for c in CATEGORIES})
        self.assertEqual(report.run_ids, ("r1", "r2"))

    def test_no_runs_is_empty_report(self) -> None:
        report = aggregate_runs([])
        self.assertEqual(report.tests, ())
        self.assertEqual(report.run_ids, ())


class TestPercentilesAndRanking(unittest.TestCase):
    def test_p95_nearest_rank_over_executed_durations(self) -> None:
        runs = [run_of(ok("t", str(d))) for d in range(1, 21)]  # 1..20 seconds
        tests, _ = classify(*runs)
        # ceil(0.95 * 20) = 19 -> 19th smallest value
        self.assertEqual(tests["pkg.t"].p95_duration_seconds, 19.0)

    def test_p95_single_value_and_missing_durations(self) -> None:
        tests, _ = classify(run_of(ok("t", "0.25")), run_of(bad("u")))
        self.assertEqual(tests["pkg.t"].p95_duration_seconds, 0.25)
        self.assertIsNone(tests["pkg.u"].p95_duration_seconds)

    def test_ranked_by_flakiness_then_failure_count(self) -> None:
        # flaky: flip 1.0; newly regressed (2 fails): flip 0.5; stable_fail: flip 0
        runs = [
            suite(ok("flaky"), bad("stable"), ok("reg")),
            suite(bad("flaky"), bad("stable"), bad("reg")),
            suite(ok("flaky"), bad("stable"), bad("reg")),
        ]
        _, report = classify(*runs)
        order = [t.identifier for t in report.tests]
        self.assertEqual(order, ["pkg.flaky", "pkg.reg", "pkg.stable"])

    def test_tie_broken_by_failure_count_then_name(self) -> None:
        runs = [suite(bad("b"), bad("a"), ok("c")), suite(bad("b"), bad("a"), ok("c"))]
        _, report = classify(*runs)
        self.assertEqual([t.identifier for t in report.tests], ["pkg.a", "pkg.b", "pkg.c"])


class TestDeterministicOutput(unittest.TestCase):
    def setUp(self) -> None:
        self.runs = [
            (
                "run-1",
                suite(ok("a", "1.0"), bad("b"), skip("c"), ok("d")),
            ),
            ("run-2", suite(bad("a", "2.0"), bad("b"), skip("c"))),
            ("run-3", suite(ok("a", "3.0"), bad("b"), ok("e|pipe"))),
        ]

    def test_json_is_sorted_and_stable(self) -> None:
        first = render_json(aggregate_runs(self.runs))
        second = render_json(aggregate_runs(self.runs))
        self.assertEqual(first, second)
        data = json.loads(first)
        self.assertEqual(list(data.keys()), sorted(data.keys()))
        self.assertEqual(data["schema"], "junit-flakiness/1")
        self.assertEqual(data["runs"], ["run-1", "run-2", "run-3"])
        self.assertEqual(data["not_executed"], ["pkg.c"])
        self.assertEqual(data["counts"]["stable_fail"], 1)
        self.assertEqual(data["counts"]["flaky"], 1)
        self.assertEqual(data["counts"]["newly_regressed"], 0)
        self.assertEqual(data["counts"]["stable_pass"], 2)  # d and e each executed once
        self.assertEqual(list(data["counts"]), sorted(data["counts"]))

    def test_markdown_ranks_rows_and_escapes_pipes(self) -> None:
        text = render_markdown(aggregate_runs(self.runs))
        table_rows = [line for line in text.splitlines() if line.startswith("| ") and line[2:3].isdigit()]
        self.assertEqual(len(table_rows), 4)
        self.assertIn("pkg.a", table_rows[0])
        self.assertIn("e\\|pipe", text)
        self.assertIn("Not executed in any run: `pkg.c`", text)
        self.assertEqual(text, render_markdown(aggregate_runs(self.runs)))

    def test_reports_never_leak_failure_messages(self) -> None:
        report = aggregate_runs([("r1", suite(bad("t"))), ("r2", suite(ok("t")))])
        self.assertNotIn("hunter2", render_json(report))
        self.assertNotIn("hunter2", render_markdown(report))


if __name__ == "__main__":
    unittest.main()
