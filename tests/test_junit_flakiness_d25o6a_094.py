import json
import unittest

from repo_ready.junit_flakiness_d25o6a_094 import (
    FLAKY,
    NEWLY_REGRESSED,
    STABLE_FAIL,
    STABLE_PASS,
    RunCase,
    analyze_runs,
    parse_junit_run,
    report_to_json,
    report_to_markdown,
)


class TestParseJunitRun(unittest.TestCase):
    def test_outcomes_and_durations(self) -> None:
        xml = (
            '<testsuites><testsuite>'
            '<testcase classname="C" name="ok" time="0.5"/>'
            '<testcase classname="C" name="bad" time="1.25"><failure/></testcase>'
            '<testcase name="err"><error/></testcase>'
            '<testcase classname="C" name="skip"><skipped/></testcase>'
            "</testsuite></testsuites>"
        )
        self.assertEqual(
            parse_junit_run(xml),
            (
                RunCase("C.ok", "passed", 0.5),
                RunCase("C.bad", "failed", 1.25),
                RunCase("err", "failed", 0.0),
                RunCase("C.skip", "skipped", 0.0),
            ),
        )

    def test_empty_inputs(self) -> None:
        self.assertEqual(parse_junit_run(""), ())
        self.assertEqual(parse_junit_run("  \n"), ())
        self.assertEqual(parse_junit_run("<testsuites/>"), ())

    def test_doctype_is_rejected(self) -> None:
        xml = '<!DOCTYPE t [<!ENTITY a "x">]><testsuite><testcase name="&a;"/></testsuite>'
        with self.assertRaisesRegex(ValueError, "DOCTYPE"):
            parse_junit_run(xml)

    def test_entity_payloads_are_rejected_fail_closed(self) -> None:
        payloads = (
            '<?xml version="1.0"?><!-- lead --><!DOCTYPE t ['
            '<!ENTITY xxe SYSTEM "file:///etc/passwd">]>'
            '<testsuite><testcase name="&xxe;"/></testsuite>',
            '<!DOCTYPE t [<!ENTITY a "aaaa"><!ENTITY b "&a;&a;&a;&a;">]>'
            "<testsuite><testcase name='&b;'/></testsuite>",
            '<!DOCTYPE t [<!ENTITY e "x">]><testsuite/>',
        )
        for xml in payloads:
            with self.subTest(xml=xml[:30]):
                with self.assertRaisesRegex(ValueError, "DOCTYPE"):
                    parse_junit_run(xml)

    def test_malformed_xml_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_junit_run("<testsuite>")

    def test_invalid_time_is_rejected(self) -> None:
        for raw in ("-1", "nan", "inf", "fast"):
            xml = f'<testsuite><testcase name="a" time="{raw}"/></testsuite>'
            with self.assertRaises(ValueError):
                parse_junit_run(xml)

    def test_non_string_input_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_junit_run(b"<testsuite/>")  # type: ignore[arg-type]


def run(*cases: str) -> str:
    """Build a JUnit document from (name, status[, time]) tuples."""
    parts = []
    for case in cases:
        name, status, time = (case.split(":") + ["0"])[:3]
        body = {
            "pass": "",
            "fail": "<failure/>",
            "skip": "<skipped/>",
        }[status]
        parts.append(f'<testcase name="{name}" time="{time}">{body}</testcase>')
    return "<testsuite>" + "".join(parts) + "</testsuite>"


class TestAnalyzeRuns(unittest.TestCase):
    def test_classifies_transitions(self) -> None:
        runs = [
            run("steady:pass", "broken:pass", "flip:pass", "mend:fail", "bad:fail", "late:pass"),
            run("steady:pass", "broken:fail", "flip:fail", "mend:pass", "bad:fail", "late:pass"),
            run("steady:pass", "broken:fail", "flip:pass", "mend:pass", "bad:fail", "late:fail"),
        ]
        report = analyze_runs(runs)
        by_name = {t.identifier: t for t in report.tests}
        self.assertEqual(by_name["steady"].classification, STABLE_PASS)
        self.assertEqual(by_name["broken"].classification, FLAKY)
        self.assertEqual(by_name["flip"].classification, FLAKY)
        self.assertEqual(by_name["mend"].classification, FLAKY)
        self.assertEqual(by_name["bad"].classification, STABLE_FAIL)
        self.assertEqual(by_name["late"].classification, NEWLY_REGRESSED)
        self.assertEqual(report.run_count, 3)
        self.assertEqual(report.never_executed, 0)

    def test_newly_regressed_requires_passing_history(self) -> None:
        report = analyze_runs([run("a:fail"), run("a:pass"), run("a:fail")])
        self.assertEqual(report.tests[0].classification, FLAKY)
        report = analyze_runs([run("a:pass"), run("a:fail")])
        self.assertEqual(report.tests[0].classification, NEWLY_REGRESSED)

    def test_single_run_passing_or_failing(self) -> None:
        self.assertEqual(analyze_runs([run("a:pass")]).tests[0].classification, STABLE_PASS)
        self.assertEqual(analyze_runs([run("a:fail")]).tests[0].classification, STABLE_FAIL)

    def test_exact_rates_and_p95(self) -> None:
        runs = [
            run("a:pass:1"),
            run("a:fail:2"),
            run("a:pass:3"),
            run("a:pass:4"),
        ]
        test = analyze_runs(runs).tests[0]
        self.assertEqual(test.executed_runs, 4)
        self.assertEqual(test.passed_runs, 3)
        self.assertEqual(test.failed_runs, 1)
        self.assertEqual(test.pass_rate, 0.75)
        self.assertEqual(test.flip_rate, 2 / 3)
        self.assertEqual(test.duration_p95, 4.0)

    def test_skipped_runs_do_not_count_as_executed(self) -> None:
        runs = [run("a:skip"), run("a:pass"), run("a:skip"), run("a:fail")]
        test = analyze_runs(runs).tests[0]
        self.assertEqual(test.skipped_runs, 2)
        self.assertEqual(test.executed_runs, 2)
        self.assertEqual(test.classification, NEWLY_REGRESSED)
        self.assertEqual(test.pass_rate, 0.5)

    def test_test_skipped_everywhere_is_never_executed(self) -> None:
        report = analyze_runs([run("a:skip", "b:pass"), run("a:skip", "b:pass")])
        self.assertEqual(report.never_executed, 1)
        self.assertEqual([t.identifier for t in report.tests], ["b"])

    def test_empty_suites(self) -> None:
        report = analyze_runs(["<testsuites/>", ""])
        self.assertEqual(report.run_count, 2)
        self.assertEqual(report.never_executed, 0)
        self.assertEqual(report.tests, ())

    def test_ranking_by_flakiness_then_failures_then_name(self) -> None:
        runs = [
            run("z:pass", "a:fail", "m:pass", "b:pass"),
            run("z:fail", "a:fail", "m:pass", "b:fail"),
            run("z:pass", "a:fail", "m:fail", "b:pass"),
        ]
        report = analyze_runs(runs)
        self.assertEqual(
            [t.identifier for t in report.tests], ["b", "z", "m", "a"]
        )

    def test_rejects_bad_inputs(self) -> None:
        with self.assertRaises(ValueError):
            analyze_runs([])
        with self.assertRaises(TypeError):
            analyze_runs("<testsuite/>")
        with self.assertRaises(ValueError):
            analyze_runs(["<!DOCTYPE t><testsuite/>"])

    def test_json_and_markdown_are_deterministic(self) -> None:
        runs = [run("a:pass:0.5", "b:fail"), run("a:fail:0.5", "b:fail")]
        report = analyze_runs(runs)
        self.assertEqual(report_to_json(report), report_to_json(analyze_runs(runs)))
        data = json.loads(report_to_json(report))
        self.assertEqual(data["counts"][NEWLY_REGRESSED], 1)
        self.assertEqual(data["counts"][STABLE_FAIL], 1)
        markdown = report_to_markdown(report)
        self.assertIn("| 1 | a | newly_regressed |", markdown)
        self.assertIn("| 2 | b | stable_fail |", markdown)


if __name__ == "__main__":
    unittest.main()
