import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d25o6a_043 import (
    FLAKY,
    NEWLY_REGRESSED,
    STABLE_FAIL,
    STABLE_PASS,
    analyze_runs,
    parse_run_xml,
    ranked,
    to_json,
    to_markdown,
)


def run(*cases: str) -> str:
    """Build a JUnit run from (name, status[, time]) shorthand strings."""
    parts = []
    for case in cases:
        name, status, *rest = case.split(":")
        duration = rest[0] if rest else "0"
        if status == "pass":
            parts.append(f'<testcase classname="S" name="{name}" time="{duration}"/>')
        elif status == "fail":
            parts.append(
                f'<testcase classname="S" name="{name}" time="{duration}">'
                "<failure/></testcase>"
            )
        else:
            parts.append(
                f'<testcase classname="S" name="{name}" time="{duration}">'
                "<skipped/></testcase>"
            )
    return "<testsuites><testsuite>" + "".join(parts) + "</testsuite></testsuites>"


class TestParseRunXml(unittest.TestCase):
    def test_empty_input_has_no_records(self) -> None:
        self.assertEqual(parse_run_xml(""), ())
        self.assertEqual(parse_run_xml("  \n"), ())
        self.assertEqual(parse_run_xml("<testsuites/>"), ())

    def test_status_and_duration(self) -> None:
        xml = (
            '<testsuite><testcase classname="C" name="a" time="0.5"/>'
            '<testcase classname="C" name="b" time="1"><failure/></testcase>'
            '<testcase name="c"><skipped/></testcase></testsuite>'
        )
        records = parse_run_xml(xml)
        self.assertEqual(
            [(r.identifier, r.status, r.duration) for r in records],
            [("C.a", "passed", 0.5), ("C.b", "failed", 1.0), ("c", "skipped", 0.0)],
        )

    def test_doctype_is_rejected(self) -> None:
        xml = '<!DOCTYPE t [<!ENTITY a "x">]><testsuite><testcase name="&a;"/></testsuite>'
        with self.assertRaisesRegex(ValueError, "DOCTYPE"):
            parse_run_xml(xml)

    def test_entity_reference_without_doctype_is_rejected(self) -> None:
        xml = '<testsuite><testcase name="&xxe;"/></testsuite>'
        with self.assertRaises(ValueError):
            parse_run_xml(xml)
        with self.assertRaises(ValueError):
            analyze_runs([run("a:pass"), xml])

    def test_malformed_xml_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_run_xml("<testsuite>")

    def test_invalid_time_is_rejected(self) -> None:
        for bad in ("-1", "nan", "inf", "fast"):
            xml = f'<testsuite><testcase name="a" time="{bad}"/></testsuite>'
            with self.assertRaisesRegex(ValueError, "invalid time"):
                parse_run_xml(xml)

    def test_non_string_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_run_xml(b"<testsuite/>")  # type: ignore[arg-type]


class TestAnalyzeRuns(unittest.TestCase):
    def test_stable_pass_and_stable_fail(self) -> None:
        report = analyze_runs([run("a:pass", "b:fail"), run("a:pass", "b:fail")])
        by_name = {test.identifier: test for test in report.tests}
        self.assertEqual(by_name["S.a"].classification, STABLE_PASS)
        self.assertEqual(by_name["S.b"].classification, STABLE_FAIL)
        self.assertEqual(by_name["S.a"].pass_rate, Fraction(1, 1))
        self.assertEqual(by_name["S.b"].pass_rate, Fraction(0, 1))
        self.assertEqual(report.run_count, 2)

    def test_newly_regressed_after_passing_history(self) -> None:
        report = analyze_runs([run("a:pass"), run("a:pass"), run("a:fail")])
        test = report.tests[0]
        self.assertEqual(test.classification, NEWLY_REGRESSED)
        self.assertEqual(test.flip_count, 1)
        self.assertEqual(test.pass_rate, Fraction(2, 3))

    def test_single_failing_run_is_stable_fail_not_regression(self) -> None:
        report = analyze_runs([run("a:fail")])
        self.assertEqual(report.tests[0].classification, STABLE_FAIL)

    def test_recovery_is_flaky_not_stable(self) -> None:
        report = analyze_runs([run("a:fail"), run("a:pass")])
        test = report.tests[0]
        self.assertEqual(test.classification, FLAKY)
        self.assertEqual(test.pass_rate, Fraction(1, 2))
        self.assertEqual(test.flip_count, 1)

    def test_intermittent_failure_is_flaky(self) -> None:
        report = analyze_runs(
            [run("a:pass"), run("a:fail"), run("a:pass"), run("a:pass")]
        )
        test = report.tests[0]
        self.assertEqual(test.classification, FLAKY)
        self.assertEqual(test.flip_count, 2)
        self.assertEqual(test.pass_rate, Fraction(3, 4))

    def test_regression_then_fix_is_flaky(self) -> None:
        report = analyze_runs([run("a:pass"), run("a:fail"), run("a:pass")])
        self.assertEqual(report.tests[0].classification, FLAKY)

    def test_skipped_runs_are_not_counted(self) -> None:
        report = analyze_runs([run("a:pass"), run("a:skip"), run("a:fail")])
        test = report.tests[0]
        self.assertEqual(test.classification, NEWLY_REGRESSED)
        self.assertEqual(test.runs_executed, 2)
        self.assertEqual(test.skipped, 1)
        self.assertEqual(test.pass_rate, Fraction(1, 2))

    def test_only_skipped_test_is_omitted(self) -> None:
        report = analyze_runs([run("a:skip"), run("a:skip")])
        self.assertEqual(report.tests, ())
        self.assertEqual(report.run_count, 2)

    def test_test_missing_from_some_runs(self) -> None:
        report = analyze_runs([run("a:pass"), run("b:fail"), run("a:pass")])
        by_name = {test.identifier: test for test in report.tests}
        self.assertEqual(by_name["S.a"].runs_executed, 2)
        self.assertEqual(by_name["S.a"].classification, STABLE_PASS)
        self.assertEqual(by_name["S.b"].classification, STABLE_FAIL)

    def test_duration_p95_nearest_rank(self) -> None:
        durations = [f"{value}" for value in range(1, 21)]
        runs = [run(f"a:pass:{d}") for d in durations]
        test = analyze_runs(runs).tests[0]
        # 20 samples: nearest rank ceil(0.95 * 20) = 19th smallest value.
        self.assertEqual(test.duration_p95, 19.0)

    def test_duration_p95_two_samples(self) -> None:
        test = analyze_runs([run("a:pass:0.5"), run("a:fail:1.0")]).tests[0]
        self.assertEqual(test.duration_p95, 1.0)

    def test_empty_runs_sequence(self) -> None:
        report = analyze_runs([])
        self.assertEqual(report.run_count, 0)
        self.assertEqual(report.tests, ())

    def test_empty_suite_run_contributes_nothing(self) -> None:
        report = analyze_runs(["<testsuites/>", run("a:pass")])
        self.assertEqual(report.run_count, 2)
        self.assertEqual(report.tests[0].classification, STABLE_PASS)

    def test_rejects_bad_inputs(self) -> None:
        with self.assertRaises(TypeError):
            analyze_runs("<testsuite/>")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            analyze_runs([b"<testsuite/>"])  # type: ignore[list-item]
        with self.assertRaisesRegex(ValueError, "DOCTYPE"):
            analyze_runs(["<!DOCTYPE t []><testsuite/>"])

    def test_counts(self) -> None:
        report = analyze_runs(
            [run("a:pass", "b:fail", "c:pass", "d:pass"),
             run("a:pass", "b:fail", "c:fail", "d:fail")]
        )
        self.assertEqual(
            report.counts(),
            {STABLE_PASS: 1, STABLE_FAIL: 1, FLAKY: 0, NEWLY_REGRESSED: 2},
        )


class TestRankingAndRendering(unittest.TestCase):
    def setUp(self) -> None:
        self.report = analyze_runs(
            [
                run("a:pass", "b:pass", "c:fail", "d:fail"),
                run("a:fail", "b:pass", "c:fail", "d:fail"),
                run("a:pass", "b:fail", "c:fail", "d:fail"),
            ]
        )

    def test_ranked_by_flips_then_failures_then_name(self) -> None:
        order = [test.identifier for test in ranked(self.report)]
        self.assertEqual(order, ["S.a", "S.b", "S.c", "S.d"])

    def test_ranking_breaks_flip_ties_by_failure_count(self) -> None:
        report = analyze_runs([run("z:fail", "a:fail"), run("z:fail")])
        order = [test.identifier for test in ranked(report)]
        self.assertEqual(order, ["S.z", "S.a"])

    def test_json_is_sorted_and_deterministic(self) -> None:
        text = to_json(self.report)
        self.assertEqual(text, to_json(self.report))
        payload = json.loads(text)
        self.assertEqual(payload["run_count"], 3)
        self.assertEqual(payload["tests"][0]["identifier"], "S.a")
        self.assertEqual(payload["tests"][0]["pass_rate"], "2/3")
        self.assertEqual(payload["tests"][0]["classification"], FLAKY)
        self.assertEqual(list(payload.keys()), sorted(payload.keys()))

    def test_markdown_table_rows_in_rank_order(self) -> None:
        lines = to_markdown(self.report).splitlines()
        self.assertEqual(lines[0], "# Flaky test triage (3 runs)")
        rows = [line for line in lines if line.startswith("| ") and "S." in line]
        self.assertEqual(len(rows), 4)
        self.assertTrue(rows[0].startswith("| 1 | S.a | flaky |"))
        self.assertIn("| 2/3 |", rows[0])
        self.assertTrue(rows[3].startswith("| 4 | S.d | stable_fail |"))


if __name__ == "__main__":
    unittest.main()
