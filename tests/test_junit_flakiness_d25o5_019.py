import json
import unittest

from repo_ready.junit_flakiness_d25o5_019 import (
    FLAKY,
    NEWLY_REGRESSED,
    STABLE_FAIL,
    STABLE_PASS,
    CaseRun,
    analyze_runs,
    parse_junit_run,
    report_to_json,
    report_to_markdown,
)


def case(identifier: str, status: str, duration: float = 0.0) -> CaseRun:
    return CaseRun(identifier, status, duration)


def suite(*cases: str) -> str:
    return "<testsuite>" + "".join(cases) + "</testsuite>"


class TestParseJunitRun(unittest.TestCase):
    def test_statuses_and_durations(self) -> None:
        xml = suite(
            '<testcase classname="C" name="ok" time="0.5"/>',
            '<testcase classname="C" name="bad" time="1.25"><failure/></testcase>',
            '<testcase name="err"><error/></testcase>',
            '<testcase name="skip" time="2"><skipped/></testcase>',
        )
        self.assertEqual(
            parse_junit_run(xml),
            (
                CaseRun("C.ok", "passed", 0.5),
                CaseRun("C.bad", "failed", 1.25),
                CaseRun("err", "failed", 0.0),
                CaseRun("skip", "skipped", 2.0),
            ),
        )

    def test_empty_and_whitespace_inputs_yield_no_cases(self) -> None:
        self.assertEqual(parse_junit_run(""), ())
        self.assertEqual(parse_junit_run(" \n\t"), ())
        self.assertEqual(parse_junit_run("<testsuites/>"), ())

    def test_namespaced_and_nested_cases(self) -> None:
        xml = (
            '<t:testsuites xmlns:t="urn:x"><t:testsuite>'
            '<t:testcase classname="A" name="n"><t:failure/></t:testcase>'
            "</t:testsuite></t:testsuites>"
        )
        self.assertEqual(parse_junit_run(xml), (CaseRun("A.n", "failed", 0.0),))

    def test_doctype_is_rejected(self) -> None:
        xml = (
            '<!DOCTYPE t [<!ENTITY xxe SYSTEM "file:///etc/passwd">]>'
            '<testsuite><testcase name="&xxe;"/></testsuite>'
        )
        with self.assertRaisesRegex(ValueError, "DOCTYPE"):
            parse_junit_run(xml)

    def test_malformed_xml_is_rejected_without_content(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            parse_junit_run("<testsuite><testcase name='hunter2'></testsuite>")
        self.assertNotIn("hunter2", str(ctx.exception))

    def test_invalid_time_is_rejected(self) -> None:
        for value in ("abc", "-1", "nan", "inf"):
            xml = suite(f'<testcase name="a" time="{value}"/>')
            with self.assertRaises(ValueError):
                parse_junit_run(xml)

    def test_non_string_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_junit_run(b"<testsuite/>")  # type: ignore[arg-type]


class TestAnalyzeTransitions(unittest.TestCase):
    def setUp(self) -> None:
        self.runs = [
            (
                case("a", "passed", 0.1),
                case("b", "failed", 0.2),
                case("c", "skipped"),
                case("d", "passed", 0.1),
                case("e", "failed", 0.1),
            ),
            (
                case("a", "passed", 0.3),
                case("b", "passed", 0.2),
                case("c", "skipped"),
                case("d", "passed", 0.2),
                case("e", "failed", 0.1),
            ),
            (
                case("a", "failed", 0.5),
                case("b", "passed", 0.2),
                case("c", "skipped"),
                case("d", "passed", 0.3),
                case("e", "failed", 0.1),
            ),
        ]
        self.report = analyze_runs(self.runs)
        self.by_name = {h.identifier: h for h in self.report.tests}

    def test_run_count_and_unexecuted(self) -> None:
        self.assertEqual(self.report.run_count, 3)
        self.assertEqual(self.report.unexecuted, ("c",))

    def test_newly_regressed(self) -> None:
        a = self.by_name["a"]
        self.assertEqual(a.classification, NEWLY_REGRESSED)
        self.assertEqual((a.executed_runs, a.passed_runs, a.failed_runs), (3, 2, 1))
        self.assertEqual(a.pass_rate, 0.6667)
        self.assertEqual(a.flakiness, 0.3333)
        self.assertEqual(a.duration_p95, 0.5)

    def test_flaky_when_failure_is_followed_by_pass(self) -> None:
        b = self.by_name["b"]
        self.assertEqual(b.classification, FLAKY)
        self.assertEqual((b.passed_runs, b.failed_runs, b.skipped_runs), (2, 1, 0))
        self.assertEqual(b.flakiness, 0.3333)

    def test_stable_pass_with_skipped_run(self) -> None:
        d = self.by_name["d"]
        self.assertEqual(d.classification, STABLE_PASS)
        self.assertEqual(d.pass_rate, 1.0)
        self.assertEqual(d.flakiness, 0.0)
        self.assertEqual(d.duration_p95, 0.3)

    def test_stable_fail(self) -> None:
        e = self.by_name["e"]
        self.assertEqual(e.classification, STABLE_FAIL)
        self.assertEqual((e.passed_runs, e.failed_runs), (0, 3))
        self.assertEqual(e.pass_rate, 0.0)

    def test_skipped_only_test_is_not_classified(self) -> None:
        self.assertNotIn("c", self.by_name)

    def test_ranking_by_flakiness_then_failures_then_name(self) -> None:
        self.assertEqual([h.identifier for h in self.report.tests], ["a", "b", "e", "d"])

    def test_test_missing_from_earlier_run_counts_as_not_executed(self) -> None:
        report = analyze_runs([(), (case("x", "failed"),)])
        x = report.tests[0]
        self.assertEqual((x.executed_runs, x.skipped_runs), (1, 1))
        self.assertEqual(x.classification, STABLE_FAIL)

    def test_skipped_then_passed_is_stable_pass(self) -> None:
        report = analyze_runs([(case("t", "skipped"),), (case("t", "passed"),)])
        self.assertEqual(report.tests[0].classification, STABLE_PASS)
        self.assertEqual(report.tests[0].skipped_runs, 1)

    def test_repeated_identifier_in_one_run_is_merged(self) -> None:
        report = analyze_runs([(case("t", "passed", 1.0), case("t", "failed", 2.0))])
        t = report.tests[0]
        self.assertEqual(t.classification, STABLE_FAIL)
        self.assertEqual(t.duration_p95, 3.0)

    def test_fail_pass_fail_is_flaky_not_newly_regressed(self) -> None:
        report = analyze_runs(
            [(case("t", "failed"),), (case("t", "passed"),), (case("t", "failed"),)]
        )
        self.assertEqual(report.tests[0].classification, FLAKY)

    def test_single_run_is_stable(self) -> None:
        report = analyze_runs([(case("p", "passed"),)])
        self.assertEqual(report.tests[0].classification, STABLE_PASS)
        self.assertEqual(report.tests[0].flakiness, 0.0)

    def test_empty_runs_raise(self) -> None:
        with self.assertRaises(ValueError):
            analyze_runs([])

    def test_bad_inputs_raise(self) -> None:
        with self.assertRaises(TypeError):
            analyze_runs("abc")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            analyze_runs([["not a case"]])  # type: ignore[list-item]
        with self.assertRaises(ValueError):
            analyze_runs([(case("t", "error"),)])


class TestRendering(unittest.TestCase):
    def setUp(self) -> None:
        self.report = analyze_runs(
            [
                (case("a.b", "passed", 0.1), case("z", "skipped")),
                (case("a.b", "failed", 0.2), case("z", "skipped")),
            ]
        )

    def test_json_is_sorted_and_deterministic(self) -> None:
        text = report_to_json(self.report)
        self.assertEqual(text, report_to_json(self.report))
        data = json.loads(text)
        self.assertEqual(data["run_count"], 2)
        self.assertEqual(data["unexecuted"], ["z"])
        self.assertEqual(data["tests"][0]["classification"], NEWLY_REGRESSED)
        self.assertEqual(data["tests"][0]["pass_rate"], 0.5)
        self.assertEqual(list(data["tests"][0]), sorted(data["tests"][0]))

    def test_markdown_table(self) -> None:
        text = report_to_markdown(self.report)
        self.assertIn("# Flaky test triage (2 runs)", text)
        self.assertIn(
            "| 1 | a.b | newly_regressed | 0.5000 | 0.5000 | 1 | 0.200000 |", text
        )
        self.assertIn("Never executed (only skipped): z", text)


if __name__ == "__main__":
    unittest.main()
