import json
import unittest

from repo_ready.junit_flakiness_d27o9b_007 import (
    FLAKY,
    NEWLY_REGRESSED,
    STABLE_FAIL,
    STABLE_PASS,
    aggregate_runs,
    parse_junit_run,
    to_json,
    to_markdown,
)

DOCTYPE_ENTITY = (
    '<?xml version="1.0"?>\n'
    '<!DOCTYPE r [<!ENTITY boom "bang">]>\n'
    "<testsuites><testsuite><testcase classname=\"a\" name=\"t\">"
    "<failure>&boom;</failure></testcase></testsuite></testsuites>"
)


def run_xml(*cases: tuple) -> str:
    """Build a JUnit report.  Each case is (name, status[, time])."""
    parts = []
    for case in cases:
        name, status = case[0], case[1]
        time_attr = f' time="{case[2]}"' if len(case) > 2 else ""
        if status == "failed":
            body = "<failure>x</failure>"
        elif status == "skipped":
            body = "<skipped/>"
        else:
            body = ""
        if body:
            parts.append(
                f'<testcase classname="suite" name="{name}"{time_attr}>{body}</testcase>'
            )
        else:
            parts.append(f'<testcase classname="suite" name="{name}"{time_attr}/>')
    return "<testsuites><testsuite>" + "".join(parts) + "</testsuite></testsuites>"


def classify(*statuses: str):
    """Classify one test ``t`` whose per-run statuses are given in order."""
    report = aggregate_runs(run_xml(("t", s)) for s in statuses)
    return report.tests[0].classification if report.tests else None


class TestXmlEntityRejection(unittest.TestCase):
    def test_doctype_with_entity_rejected_in_utf8_text(self) -> None:
        with self.assertRaisesRegex(ValueError, "DOCTYPE"):
            parse_junit_run(DOCTYPE_ENTITY)

    def test_doctype_with_entity_rejected_in_utf8_bytes(self) -> None:
        with self.assertRaisesRegex(ValueError, "DOCTYPE"):
            parse_junit_run(DOCTYPE_ENTITY.encode("utf-8"))

    def test_doctype_rejected_in_utf16_with_bom(self) -> None:
        with self.assertRaisesRegex(ValueError, "DOCTYPE"):
            parse_junit_run(DOCTYPE_ENTITY.encode("utf-16"))

    def test_doctype_rejected_in_utf16_without_bom(self) -> None:
        # expat detects BOM-less UTF-16 by itself; a byte scan would miss it.
        data = DOCTYPE_ENTITY.encode("utf-16-le")
        self.assertNotEqual(data[:2], b"\xff\xfe")
        with self.assertRaisesRegex(ValueError, "DOCTYPE"):
            parse_junit_run(data)

    def test_doctype_rejected_in_utf16_big_endian_without_bom(self) -> None:
        with self.assertRaisesRegex(ValueError, "DOCTYPE"):
            parse_junit_run(DOCTYPE_ENTITY.encode("utf-16-be"))

    def test_doctype_without_internal_subset_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "DOCTYPE"):
            parse_junit_run("<!DOCTYPE testsuites><testsuites/>")

    def test_entity_rejection_message_has_no_document_content(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            parse_junit_run(DOCTYPE_ENTITY.replace("bang", "hunter2"))
        self.assertNotIn("hunter2", str(ctx.exception))

    def test_plain_utf16_without_bom_still_parses(self) -> None:
        data = run_xml(("t", "passed")).encode("utf-16-le")
        self.assertEqual(parse_junit_run(data)[0].status, "passed")

    def test_malformed_xml_raises_value_error(self) -> None:
        with self.assertRaisesRegex(ValueError, "malformed"):
            parse_junit_run("<testsuites><testsuite>")

    def test_wrong_input_type_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_junit_run(123)  # type: ignore[arg-type]


class TestMultiRunTransitions(unittest.TestCase):
    def test_stable_pass(self) -> None:
        self.assertEqual(classify("passed", "passed", "passed"), STABLE_PASS)

    def test_stable_fail(self) -> None:
        self.assertEqual(classify("failed", "failed"), STABLE_FAIL)

    def test_pass_then_fail_is_newly_regressed(self) -> None:
        self.assertEqual(classify("passed", "passed", "failed", "failed"), NEWLY_REGRESSED)

    def test_single_regression_at_latest_run_is_newly_regressed(self) -> None:
        self.assertEqual(classify("passed", "failed"), NEWLY_REGRESSED)

    def test_alternating_results_are_flaky(self) -> None:
        self.assertEqual(classify("passed", "failed", "passed", "failed"), FLAKY)

    def test_fail_then_pass_is_flaky_not_regressed(self) -> None:
        self.assertEqual(classify("failed", "passed"), FLAKY)

    def test_pass_fail_pass_is_flaky(self) -> None:
        self.assertEqual(classify("passed", "failed", "passed"), FLAKY)

    def test_skipped_run_does_not_break_regression_transition(self) -> None:
        self.assertEqual(classify("passed", "skipped", "failed"), NEWLY_REGRESSED)

    def test_test_missing_from_some_runs_counts_only_present_runs(self) -> None:
        runs = [
            run_xml(("t", "passed")),
            run_xml(("other", "failed")),
            run_xml(("t", "passed")),
        ]
        report = aggregate_runs(runs)
        by_name = {test.identifier: test for test in report.tests}
        self.assertEqual(by_name["suite.t"].executed_runs, 2)
        self.assertEqual(by_name["suite.t"].classification, STABLE_PASS)
        self.assertEqual(by_name["suite.other"].classification, STABLE_FAIL)

    def test_flip_rate_counts_transitions_over_gaps(self) -> None:
        report = aggregate_runs(
            run_xml(("t", s)) for s in ("passed", "failed", "passed", "passed")
        )
        self.assertEqual(report.tests[0].flip_rate, 2 / 3)

    def test_worst_outcome_within_one_run_wins(self) -> None:
        duplicated = (
            "<testsuites><testsuite>"
            '<testcase classname="suite" name="t"/>'
            '<testcase classname="suite" name="t"><failure/></testcase>'
            "</testsuite></testsuites>"
        )
        report = aggregate_runs([duplicated])
        self.assertEqual(report.tests[0].history, ("failed",))


class TestPassRateAndDuration(unittest.TestCase):
    def test_pass_rate_is_exact_ratio_of_executed_runs(self) -> None:
        report = aggregate_runs(
            run_xml(("t", s)) for s in ("passed", "failed", "skipped")
        )
        test = report.tests[0]
        self.assertEqual(test.executed_runs, 2)
        self.assertEqual(test.pass_rate, 0.5)
        report = aggregate_runs(run_xml(("t", s)) for s in ("passed",) * 2 + ("failed",))
        self.assertEqual(report.tests[0].pass_rate, 2 / 3)

    def test_duration_p95_is_nearest_rank_observed_value(self) -> None:
        runs = [run_xml(("t", "passed", str(i))) for i in range(1, 21)]
        report = aggregate_runs(runs)
        self.assertEqual(report.tests[0].duration_p95, 19.0)

    def test_duration_p95_none_without_time_attributes(self) -> None:
        report = aggregate_runs([run_xml(("t", "passed"))])
        self.assertIsNone(report.tests[0].duration_p95)

    def test_duration_from_skipped_run_is_excluded(self) -> None:
        runs = [run_xml(("t", "passed", "2.5")), run_xml(("t", "skipped", "99"))]
        report = aggregate_runs(runs)
        self.assertEqual(report.tests[0].duration_p95, 2.5)

    def test_invalid_time_attribute_is_ignored(self) -> None:
        report = aggregate_runs([run_xml(("t", "passed", "nan")), run_xml(("t", "passed", "1.5"))])
        self.assertEqual(report.tests[0].duration_p95, 1.5)


class TestSkippedTests(unittest.TestCase):
    def test_always_skipped_test_is_not_classified(self) -> None:
        report = aggregate_runs([run_xml(("t", "skipped")), run_xml(("t", "skipped"))])
        self.assertEqual(report.tests, ())
        self.assertEqual(report.skipped_only, ("suite.t",))

    def test_skipped_runs_are_counted_but_not_in_pass_rate(self) -> None:
        report = aggregate_runs(
            run_xml(("t", s)) for s in ("skipped", "passed", "passed")
        )
        test = report.tests[0]
        self.assertEqual(test.skipped_runs, 1)
        self.assertEqual(test.executed_runs, 2)
        self.assertEqual(test.pass_rate, 1.0)
        self.assertEqual(test.classification, STABLE_PASS)

    def test_skipped_only_listed_in_markdown(self) -> None:
        report = aggregate_runs([run_xml(("t", "skipped"))])
        self.assertIn("- suite.t", to_markdown(report))


class TestEmptySuites(unittest.TestCase):
    def test_empty_bytes_yield_no_cases(self) -> None:
        self.assertEqual(parse_junit_run(b""), ())

    def test_suite_without_testcases_yields_no_cases(self) -> None:
        self.assertEqual(parse_junit_run("<testsuites><testsuite/></testsuites>"), ())

    def test_empty_run_counts_as_run_without_tests(self) -> None:
        report = aggregate_runs(["<testsuites/>", run_xml(("t", "passed"))])
        self.assertEqual(report.runs, 2)
        self.assertEqual(report.tests[0].executed_runs, 1)

    def test_no_runs_gives_empty_report(self) -> None:
        report = aggregate_runs([])
        self.assertEqual(report.runs, 0)
        self.assertEqual(report.tests, ())
        self.assertEqual(report.counts(), {STABLE_PASS: 0, STABLE_FAIL: 0, FLAKY: 0, NEWLY_REGRESSED: 0})


class TestDeterministicOutput(unittest.TestCase):
    def setUp(self) -> None:
        self.runs = [
            run_xml(("steady", "passed"), ("broken", "passed"), ("wobbly", "passed"), ("a|pipe", "passed")),
            run_xml(("steady", "passed"), ("broken", "failed"), ("wobbly", "failed"), ("a|pipe", "failed")),
            run_xml(("steady", "passed"), ("broken", "failed"), ("wobbly", "passed"), ("a|pipe", "passed")),
            run_xml(("steady", "passed"), ("broken", "failed"), ("wobbly", "failed"), ("a|pipe", "failed")),
        ]

    def test_ranking_by_flip_rate_then_failure_count(self) -> None:
        report = aggregate_runs(self.runs)
        self.assertEqual(
            [t.identifier for t in report.tests],
            ["suite.a|pipe", "suite.wobbly", "suite.broken", "suite.steady"],
        )

    def test_json_is_sorted_and_stable(self) -> None:
        first = to_json(aggregate_runs(self.runs))
        second = to_json(aggregate_runs(self.runs))
        self.assertEqual(first, second)
        data = json.loads(first)
        self.assertEqual(data["counts"][FLAKY], 2)
        self.assertEqual(list(data.keys()), sorted(data.keys()))
        self.assertEqual(json.dumps(data, sort_keys=True, indent=2) + "\n", first)

    def test_markdown_table_ranked_and_escaped(self) -> None:
        md = to_markdown(aggregate_runs(self.runs))
        self.assertEqual(md, to_markdown(aggregate_runs(self.runs)))
        rows = [line for line in md.splitlines() if line.startswith("| ") and "suite." in line]
        self.assertEqual(len(rows), 4)
        self.assertIn("suite.a\\|pipe", rows[0])
        self.assertIn("| 1 |", rows[0])
        self.assertIn("suite.steady", rows[3])


if __name__ == "__main__":
    unittest.main()
