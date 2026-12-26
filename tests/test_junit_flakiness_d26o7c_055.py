import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d26o7c_055 import (
    FLAKY,
    NEWLY_REGRESSED,
    STABLE_FAIL,
    STABLE_PASS,
    classify_runs,
    parse_run_cases,
    report_to_json,
    report_to_markdown,
)


def run(*cases: tuple[str, str, str, str]) -> str:
    """Build a JUnit document from (classname, name, status, time) tuples."""
    parts = []
    for classname, name, status, time in cases:
        attrs = f'classname="{classname}" name="{name}" time="{time}"'
        if status == "passed":
            parts.append(f"<testcase {attrs}/>")
        elif status == "failed":
            parts.append(f"<testcase {attrs}><failure/></testcase>")
        else:
            parts.append(f"<testcase {attrs}><skipped/></testcase>")
    return "<testsuites><testsuite>" + "".join(parts) + "</testsuite></testsuites>"


RUN1 = run(
    ("m", "stable", "passed", "0.5"),
    ("m", "bad", "failed", "1"),
    ("m", "flip", "passed", "2"),
    ("m", "reg", "passed", "1"),
    ("m", "part", "skipped", "0"),
    ("m", "never", "skipped", "0"),
)
RUN2 = run(
    ("m", "stable", "passed", "0.25"),
    ("m", "bad", "failed", "1"),
    ("m", "flip", "failed", "2"),
    ("m", "reg", "passed", "1"),
    ("m", "part", "passed", "3"),
    ("m", "never", "skipped", "0"),
)
RUN3 = run(
    ("m", "stable", "passed", "1.0"),
    ("m", "bad", "failed", "1"),
    ("m", "flip", "passed", "4"),
    ("m", "reg", "failed", "1"),
    ("m", "part", "passed", "5"),
    ("m", "never", "skipped", "0"),
)


def by_id(report, identifier):
    return next(t for t in report.tests if t.identifier == identifier)


class TestParseRunCases(unittest.TestCase):
    def test_outcomes_sorted_by_identifier(self) -> None:
        cases = parse_run_cases(RUN1)
        self.assertEqual(
            [(c.identifier, c.status) for c in cases],
            [
                ("m.bad", "failed"),
                ("m.flip", "passed"),
                ("m.never", "skipped"),
                ("m.part", "skipped"),
                ("m.reg", "passed"),
                ("m.stable", "passed"),
            ],
        )
        self.assertEqual(cases[1].duration, 2.0)

    def test_empty_and_whitespace_input(self) -> None:
        self.assertEqual(parse_run_cases(""), ())
        self.assertEqual(parse_run_cases("  \n"), ())

    def test_empty_suite_has_no_cases(self) -> None:
        self.assertEqual(parse_run_cases("<testsuites/>"), ())

    def test_repeated_identifier_in_one_run(self) -> None:
        xml = run(("m", "t", "skipped", "1"), ("m", "t", "passed", "2"))
        (case,) = parse_run_cases(xml)
        self.assertEqual((case.status, case.duration), ("passed", 3.0))
        xml = run(("m", "t", "passed", "1"), ("m", "t", "failed", "1"))
        self.assertEqual(parse_run_cases(xml)[0].status, "failed")

    def test_missing_time_counts_as_zero(self) -> None:
        self.assertEqual(parse_run_cases("<testsuite><testcase name='a'/></testsuite>")[0].duration, 0.0)

    def test_invalid_time_is_rejected(self) -> None:
        for bad in ("abc", "-1", "nan", "inf"):
            xml = f"<testsuite><testcase name='a' time='{bad}'/></testsuite>"
            with self.assertRaises(ValueError):
                parse_run_cases(xml)

    def test_doctype_and_entities_are_rejected(self) -> None:
        bomb = (
            '<!DOCTYPE t [<!ENTITY a "aaaa"><!ENTITY b "&a;&a;&a;">]>'
            "<testsuite><testcase name='&b;'/></testsuite>"
        )
        inline = (
            "<testsuite><!-- x --><testcase name='a'/>"
            '<!ENTITY e "boom"></testsuite>'
        )
        for text in (bomb, inline):
            with self.assertRaises(ValueError):
                parse_run_cases(text)

    def test_malformed_xml_is_rejected_without_content(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            parse_run_cases("<testsuite><testcase name='hunter2'>")
        self.assertNotIn("hunter2", str(ctx.exception))

    def test_non_string_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_run_cases(b"<testsuite/>")  # type: ignore[arg-type]


class TestClassifyRuns(unittest.TestCase):
    def setUp(self) -> None:
        self.report = classify_runs([RUN1, RUN2, RUN3])

    def test_run_count_and_skipped_only(self) -> None:
        self.assertEqual(self.report.run_count, 3)
        self.assertEqual(self.report.skipped_only, ("m.never",))

    def test_stable_pass(self) -> None:
        test = by_id(self.report, "m.stable")
        self.assertEqual(test.classification, STABLE_PASS)
        self.assertEqual((test.executed_runs, test.passed, test.failed), (3, 3, 0))
        self.assertEqual(test.transitions, 0)
        self.assertEqual(test.pass_rate, Fraction(1, 1))
        # sorted durations 0.25, 0.5, 1.0 -> nearest rank 3 -> 1.0
        self.assertEqual(test.duration_p95, 1.0)

    def test_stable_fail(self) -> None:
        test = by_id(self.report, "m.bad")
        self.assertEqual(test.classification, STABLE_FAIL)
        self.assertEqual((test.failed, test.transitions), (3, 0))
        self.assertEqual(test.pass_rate, Fraction(0, 1))

    def test_flaky_passes_fail_pass(self) -> None:
        test = by_id(self.report, "m.flip")
        self.assertEqual(test.classification, FLAKY)
        self.assertEqual((test.passed, test.failed, test.transitions), (2, 1, 2))
        self.assertEqual(test.pass_rate, Fraction(2, 3))

    def test_newly_regressed_passes_then_fail(self) -> None:
        test = by_id(self.report, "m.reg")
        self.assertEqual(test.classification, NEWLY_REGRESSED)
        self.assertEqual((test.transitions, test.pass_rate), (1, Fraction(2, 3)))

    def test_skipped_runs_do_not_count_as_executed(self) -> None:
        test = by_id(self.report, "m.part")
        self.assertEqual(test.classification, STABLE_PASS)
        self.assertEqual((test.executed_runs, test.skipped), (2, 1))
        self.assertEqual(test.pass_rate, Fraction(1, 1))

    def test_fail_then_pass_is_flaky_not_regressed(self) -> None:
        report = classify_runs([run(("m", "t", "failed", "1")), run(("m", "t", "passed", "1"))])
        self.assertEqual(by_id(report, "m.t").classification, FLAKY)

    def test_single_run_is_stable(self) -> None:
        report = classify_runs([RUN1])
        self.assertEqual(by_id(report, "m.reg").classification, STABLE_PASS)

    def test_ranking_by_transitions_then_failures_then_identifier(self) -> None:
        self.assertEqual(
            [t.identifier for t in self.report.tests],
            ["m.flip", "m.reg", "m.bad", "m.part", "m.stable"],
        )

    def test_p95_nearest_rank_over_twenty_values(self) -> None:
        runs = [run(("m", "t", "passed", str(i))) for i in range(1, 21)]
        test = by_id(classify_runs(runs), "m.t")
        self.assertEqual(test.duration_p95, 19.0)

    def test_empty_run_list(self) -> None:
        report = classify_runs([])
        self.assertEqual((report.run_count, report.tests, report.skipped_only), (0, (), ()))

    def test_empty_suite_run(self) -> None:
        report = classify_runs(["<testsuites/>", ""])
        self.assertEqual((report.run_count, report.tests), (2, ()))

    def test_rejects_bad_inputs(self) -> None:
        with self.assertRaises(TypeError):
            classify_runs("<testsuite/>")
        with self.assertRaises(TypeError):
            classify_runs([RUN1, b"x"])  # type: ignore[list-item]
        with self.assertRaises(ValueError):
            classify_runs([RUN1, "<!DOCTYPE x><testsuite/>"])

    def test_deterministic(self) -> None:
        self.assertEqual(report_to_json(self.report), report_to_json(classify_runs([RUN1, RUN2, RUN3])))


class TestRendering(unittest.TestCase):
    def setUp(self) -> None:
        self.report = classify_runs([RUN1, RUN2, RUN3])

    def test_json_is_sorted_and_exact(self) -> None:
        text = report_to_json(self.report)
        data = json.loads(text)
        self.assertEqual(data["run_count"], 3)
        self.assertEqual(data["skipped_only"], ["m.never"])
        flip = data["tests"][0]
        self.assertEqual(flip["identifier"], "m.flip")
        self.assertEqual(flip["pass_rate"], "2/3")
        self.assertEqual(flip["classification"], FLAKY)
        self.assertEqual(list(flip), sorted(flip))

    def test_markdown_table_ranked(self) -> None:
        lines = report_to_markdown(self.report).splitlines()
        self.assertTrue(lines[0].startswith("| Rank | Test |"))
        self.assertEqual(lines[2], "| 1 | m.flip | flaky | 2/3 | 1 | 2 | 4.000 |")
        self.assertEqual(lines[-1], "Skipped in every run: m.never")

    def test_markdown_empty_report(self) -> None:
        lines = report_to_markdown(classify_runs([])).splitlines()
        self.assertEqual(len(lines), 2)


if __name__ == "__main__":
    unittest.main()
