import json
import unittest

from repo_ready.junit_flakiness_m23_d01 import (
    FLAKY,
    NEWLY_REGRESSED,
    SKIPPED_ONLY,
    STABLE_FAIL,
    STABLE_PASS,
    RunCase,
    classify_runs,
    parse_junit_run,
    report_to_json,
    report_to_markdown,
)


def run_xml(*cases: str) -> str:
    return "<testsuites><testsuite name='s'>" + "".join(cases) + "</testsuite></testsuites>"


def ok(name: str, time: str = "1.0") -> str:
    return f"<testcase classname='C' name='{name}' time='{time}'/>"


def bad(name: str, time: str = "1.0") -> str:
    return f"<testcase classname='C' name='{name}' time='{time}'><failure/></testcase>"


def skip(name: str) -> str:
    return f"<testcase classname='C' name='{name}'><skipped/></testcase>"


def case(identifier: str, status: str, duration: float | None = 1.0) -> RunCase:
    return RunCase(identifier, status, duration)


def by_id(report, identifier):
    return next(t for t in report.tests if t.identifier == identifier)


class TestParseJunitRun(unittest.TestCase):
    def test_statuses_and_durations(self) -> None:
        cases = parse_junit_run(run_xml(ok("a", "0.5"), bad("b"), skip("c")))
        self.assertEqual(
            cases,
            (
                RunCase("C.a", "passed", 0.5),
                RunCase("C.b", "failed", 1.0),
                RunCase("C.c", "skipped", None),
            ),
        )

    def test_missing_or_invalid_time_is_none(self) -> None:
        xml = (
            "<testsuite><testcase name='x'/>"
            "<testcase name='y' time='abc'/>"
            "<testcase name='z' time='-2'/>"
            "<testcase name='w' time='nan'/></testsuite>"
        )
        self.assertEqual([c.duration for c in parse_junit_run(xml)], [None] * 4)

    def test_empty_and_whitespace_input_yield_no_cases(self) -> None:
        self.assertEqual(parse_junit_run(""), ())
        self.assertEqual(parse_junit_run("  \n"), ())
        self.assertEqual(parse_junit_run("<testsuites/>"), ())

    def test_doctype_and_entities_are_rejected(self) -> None:
        payload = (
            '<!DOCTYPE t [<!ENTITY xxe SYSTEM "file:///etc/passwd">]>'
            "<testsuite><testcase name='&xxe;'/></testsuite>"
        )
        with self.assertRaisesRegex(ValueError, "DOCTYPE"):
            parse_junit_run(payload)
        with self.assertRaisesRegex(ValueError, "DOCTYPE"):
            parse_junit_run("<?xml version='1.0'?>\n" + payload)

    def test_malformed_xml_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_junit_run("<testsuite>")

    def test_type_error_for_non_string(self) -> None:
        with self.assertRaises(TypeError):
            parse_junit_run(b"<testsuite/>")  # type: ignore[arg-type]


class TestClassifyRuns(unittest.TestCase):
    def test_stable_pass_and_stable_fail(self) -> None:
        runs = [
            parse_junit_run(run_xml(ok("a"), bad("b"))),
            parse_junit_run(run_xml(ok("a"), bad("b"))),
        ]
        report = classify_runs(runs)
        self.assertEqual(report.run_count, 2)
        a = by_id(report, "C.a")
        self.assertEqual(a.classification, STABLE_PASS)
        self.assertEqual((a.runs, a.passed, a.failed, a.pass_rate), (2, 2, 0, 1.0))
        self.assertEqual(a.transitions, 0)
        b = by_id(report, "C.b")
        self.assertEqual(b.classification, STABLE_FAIL)
        self.assertEqual((b.failed, b.failing_runs, b.pass_rate), (2, 2, 0.0))

    def test_newly_regressed_on_final_failure_after_passes(self) -> None:
        runs = [
            parse_junit_run(run_xml(ok("a"))),
            parse_junit_run(run_xml(ok("a"))),
            parse_junit_run(run_xml(bad("a"))),
        ]
        a = by_id(classify_runs(runs), "C.a")
        self.assertEqual(a.classification, NEWLY_REGRESSED)
        self.assertEqual((a.passed, a.failed, a.transitions), (2, 1, 1))
        self.assertEqual(a.pass_rate, 0.6667)

    def test_flaky_when_failure_is_followed_by_pass(self) -> None:
        runs = [
            parse_junit_run(run_xml(ok("a"))),
            parse_junit_run(run_xml(bad("a"))),
            parse_junit_run(run_xml(ok("a"))),
        ]
        a = by_id(classify_runs(runs), "C.a")
        self.assertEqual(a.classification, FLAKY)
        self.assertEqual((a.transitions, a.pass_rate), (2, 0.6667))

    def test_failure_then_pass_then_fail_is_flaky_not_regressed(self) -> None:
        runs = [
            parse_junit_run(run_xml(bad("a"))),
            parse_junit_run(run_xml(ok("a"))),
            parse_junit_run(run_xml(bad("a"))),
        ]
        a = by_id(classify_runs(runs), "C.a")
        self.assertEqual(a.classification, FLAKY)
        self.assertEqual(a.transitions, 2)

    def test_skipped_runs_are_not_executed(self) -> None:
        runs = [
            parse_junit_run(run_xml(ok("a"))),
            parse_junit_run(run_xml(skip("a"))),
            parse_junit_run(run_xml(ok("a"))),
        ]
        a = by_id(classify_runs(runs), "C.a")
        self.assertEqual(a.classification, STABLE_PASS)
        self.assertEqual((a.runs, a.passed, a.skipped, a.pass_rate), (2, 2, 1, 1.0))

    def test_only_skipped_is_skipped_only(self) -> None:
        runs = [parse_junit_run(run_xml(skip("a"))), parse_junit_run(run_xml(skip("a")))]
        a = by_id(classify_runs(runs), "C.a")
        self.assertEqual(a.classification, SKIPPED_ONLY)
        self.assertEqual((a.runs, a.skipped, a.pass_rate, a.duration_p95), (0, 2, None, None))

    def test_test_missing_from_some_runs_uses_present_runs(self) -> None:
        runs = [parse_junit_run(run_xml(ok("a"))), parse_junit_run(run_xml(bad("b")))]
        report = classify_runs(runs)
        self.assertEqual(by_id(report, "C.a").runs, 1)
        self.assertEqual(by_id(report, "C.b").classification, STABLE_FAIL)

    def test_empty_runs(self) -> None:
        report = classify_runs([])
        self.assertEqual((report.run_count, report.tests), (0, ()))
        report = classify_runs([(), ()])
        self.assertEqual((report.run_count, report.tests), (2, ()))

    def test_duration_p95_nearest_rank(self) -> None:
        durations = [float(i) for i in range(1, 21)]
        runs = [[case("t", "passed", d)] for d in durations]
        self.assertEqual(by_id(classify_runs(runs), "t").duration_p95, 19.0)

    def test_duration_p95_single_value(self) -> None:
        report = classify_runs([[case("t", "passed", 2.5)]])
        self.assertEqual(by_id(report, "t").duration_p95, 2.5)

    def test_ranking_by_transitions_then_failures_then_name(self) -> None:
        runs = [
            [case("calm", "passed"), case("bad", "failed"), case("z", "failed")],
            [case("calm", "passed"), case("bad", "passed"), case("z", "failed")],
        ]
        report = classify_runs(runs)
        self.assertEqual(
            [t.identifier for t in report.tests], ["bad", "z", "calm"]
        )

    def test_counts_always_has_every_key(self) -> None:
        report = classify_runs([[case("a", "passed")]])
        self.assertEqual(
            report.counts(),
            {STABLE_PASS: 1, STABLE_FAIL: 0, FLAKY: 0, NEWLY_REGRESSED: 0, SKIPPED_ONLY: 0},
        )

    def test_invalid_inputs_raise_type_error(self) -> None:
        with self.assertRaises(TypeError):
            classify_runs(["not cases"])
        with self.assertRaises(TypeError):
            classify_runs([[("C.a", "passed", 1.0)]])


class TestRendering(unittest.TestCase):
    def setUp(self) -> None:
        self.report = classify_runs(
            [
                parse_junit_run(run_xml(ok("a"), bad("b"))),
                parse_junit_run(run_xml(ok("a"), ok("b"))),
            ]
        )

    def test_json_is_sorted_and_exact(self) -> None:
        text = report_to_json(self.report)
        data = json.loads(text)
        self.assertEqual(data["run_count"], 2)
        self.assertEqual(data["counts"][STABLE_PASS], 1)
        self.assertEqual(data["tests"][0]["identifier"], "C.b")
        self.assertEqual(data["tests"][0]["classification"], FLAKY)
        self.assertEqual(data["tests"][0]["pass_rate"], 0.5)
        self.assertEqual(text, report_to_json(self.report))
        self.assertEqual(text, json.dumps(data, sort_keys=True, indent=2) + "\n")

    def test_markdown_table_rows_in_rank_order(self) -> None:
        lines = report_to_markdown(self.report).splitlines()
        self.assertEqual(lines[0], "# Flaky test triage (2 runs)")
        self.assertTrue(lines[4].startswith("| 1 | C.b | flaky | 0.5000 | 1 | 1 |"))
        self.assertTrue(lines[5].startswith("| 2 | C.a | stable_pass | 1.0000 | 0 | 0 |"))


if __name__ == "__main__":
    unittest.main()
