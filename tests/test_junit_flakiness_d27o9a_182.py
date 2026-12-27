import dataclasses
import json
import unittest

from repo_ready.junit_flakiness_d27o9a_182 import (
    FLAKY,
    NEWLY_REGRESSED,
    STABLE_FAIL,
    STABLE_PASS,
    aggregate_runs,
    parse_junit_records,
    ranked,
    report_to_dict,
    to_json,
    to_markdown,
)

DOCTYPE_DOC = """\
<?xml version="1.0"?>
<!DOCTYPE testsuites [
  <!ENTITY boom "x">
]>
<testsuites><testsuite name="s">
  <testcase classname="c" name="t">&boom;</testcase>
</testsuite></testsuites>
"""

ENTITY_ONLY_DOC = """\
<?xml version="1.0"?>
<testsuites><testsuite name="s">
  <testcase classname="c" name="t"/>
</testsuite></testsuites>
"""


def run(*cases: tuple[str, str] | tuple[str, str, str]) -> str:
    """Build one JUnit run.  Each case is (name, status[, time])."""
    parts = []
    for case in cases:
        name, status = case[0], case[1]
        time = f' time="{case[2]}"' if len(case) == 3 else ""
        if status == "passed":
            parts.append(f'<testcase classname="pkg" name="{name}"{time}/>')
        elif status == "failed":
            parts.append(
                f'<testcase classname="pkg" name="{name}"{time}>'
                "<failure>token=hunter2</failure></testcase>"
            )
        elif status == "skipped":
            parts.append(
                f'<testcase classname="pkg" name="{name}"{time}><skipped/></testcase>'
            )
    return (
        '<?xml version="1.0"?>\n<testsuites><testsuite name="s">'
        + "".join(parts)
        + "</testsuite></testsuites>\n"
    )


def classify(*statuses: str) -> str:
    report = aggregate_runs([run(("t", s)) for s in statuses])
    (test,) = report.tests
    return test.classification


class TestXmlParsingAndEntityRejection(unittest.TestCase):
    def test_well_formed_report_is_parsed(self) -> None:
        records = parse_junit_records(run(("a", "passed", "0.5"), ("b", "failed")))
        self.assertEqual([r.identifier for r in records], ["pkg.a", "pkg.b"])
        self.assertEqual([r.status for r in records], ["passed", "failed"])
        self.assertEqual(records[0].duration_s, 0.5)
        self.assertIsNone(records[1].duration_s)

    def test_doctype_with_entity_rejected_as_text(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            parse_junit_records(DOCTYPE_DOC)
        self.assertNotIn("boom", str(ctx.exception))

    def test_doctype_rejected_as_utf8_bytes(self) -> None:
        with self.assertRaises(ValueError):
            parse_junit_records(DOCTYPE_DOC.encode("utf-8"))

    def test_doctype_rejected_as_utf16_with_bom(self) -> None:
        with self.assertRaises(ValueError):
            parse_junit_records(DOCTYPE_DOC.encode("utf-16"))

    def test_doctype_rejected_as_utf16_without_bom(self) -> None:
        # Expat detects UTF-16 without a byte order mark by itself.
        data = DOCTYPE_DOC.encode("utf-16-le")
        with self.assertRaises(ValueError):
            parse_junit_records(data)

    def test_doctype_rejected_when_utf16_without_bom_is_decoded_as_text(self) -> None:
        # Bytes that are UTF-16LE without a BOM decode as UTF-8 text with NULs.
        text = DOCTYPE_DOC.encode("utf-16-le").decode("utf-8")
        with self.assertRaises(ValueError):
            parse_junit_records(text)

    def test_doctype_without_entities_is_still_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_junit_records('<!DOCTYPE testsuites><testsuites/>')

    def test_doctype_after_comment_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_junit_records("<!-- c --><!DOCTYPE testsuites><testsuites/>")

    def test_entity_only_document_without_doctype_is_parsed(self) -> None:
        records = parse_junit_records(ENTITY_ONLY_DOC)
        self.assertEqual(len(records), 1)

    def test_malformed_xml_is_rejected_without_echoing_content(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            parse_junit_records("<testsuites><testcase name='hunter2'")
        self.assertIn("malformed", str(ctx.exception))
        self.assertNotIn("hunter2", str(ctx.exception))

    def test_non_string_input_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_junit_records(42)  # type: ignore[arg-type]

    def test_invalid_time_attribute_is_rejected(self) -> None:
        for bad in ("nan", "-1", "inf", "soon"):
            with self.subTest(bad=bad):
                doc = f'<testsuites><testcase name="t" time="{bad}"/></testsuites>'
                with self.assertRaises(ValueError):
                    parse_junit_records(doc)


class TestMultiRunTransitions(unittest.TestCase):
    def test_always_passing_is_stable_pass(self) -> None:
        self.assertEqual(classify("passed", "passed", "passed"), STABLE_PASS)

    def test_always_failing_is_stable_fail(self) -> None:
        self.assertEqual(classify("failed", "failed"), STABLE_FAIL)

    def test_pass_then_sustained_failure_is_newly_regressed(self) -> None:
        self.assertEqual(classify("passed", "passed", "failed", "failed"), NEWLY_REGRESSED)

    def test_single_pass_to_fail_transition_is_newly_regressed(self) -> None:
        self.assertEqual(classify("passed", "failed"), NEWLY_REGRESSED)

    def test_alternating_outcomes_are_flaky(self) -> None:
        self.assertEqual(classify("passed", "failed", "passed", "failed"), FLAKY)

    def test_recovery_after_failure_is_flaky(self) -> None:
        self.assertEqual(classify("failed", "passed"), FLAKY)

    def test_fail_then_pass_then_fail_is_flaky_not_regressed(self) -> None:
        self.assertEqual(classify("failed", "passed", "failed"), FLAKY)

    def test_single_run_is_stable_with_zero_flakiness(self) -> None:
        report = aggregate_runs([run(("t", "passed"))])
        (test,) = report.tests
        self.assertEqual(test.classification, STABLE_PASS)
        self.assertEqual(test.flakiness, 0.0)

    def test_exact_pass_rate_and_flakiness(self) -> None:
        report = aggregate_runs(
            [run(("t", "passed")), run(("t", "failed")), run(("t", "passed"))]
        )
        (test,) = report.tests
        self.assertEqual((test.executed, test.passed, test.failed), (3, 2, 1))
        self.assertEqual(test.pass_rate, 2 / 3)
        self.assertEqual(test.flakiness, 1.0)
        self.assertEqual(test.failure_count, 1)

    def test_run_order_matters(self) -> None:
        forward = aggregate_runs([run(("t", "passed")), run(("t", "failed"))])
        backward = aggregate_runs([run(("t", "failed")), run(("t", "passed"))])
        self.assertEqual(forward.tests[0].classification, NEWLY_REGRESSED)
        self.assertEqual(backward.tests[0].classification, FLAKY)

    def test_p95_is_nearest_rank_over_executed_runs(self) -> None:
        durations = [("0.1",), ("0.2",), ("0.3",), ("0.4",), ("1.0",)]
        runs = [run(("t", "passed", d[0])) for d in durations]
        (test,) = aggregate_runs(runs).tests
        self.assertEqual(test.duration_p95_s, 1.0)

    def test_p95_is_none_without_timings(self) -> None:
        (test,) = aggregate_runs([run(("t", "passed"))]).tests
        self.assertIsNone(test.duration_p95_s)


class TestSkippedTests(unittest.TestCase):
    def test_skipped_runs_do_not_count_as_passes_or_failures(self) -> None:
        report = aggregate_runs(
            [run(("t", "passed")), run(("t", "skipped")), run(("t", "passed"))]
        )
        (test,) = report.tests
        self.assertEqual(test.classification, STABLE_PASS)
        self.assertEqual((test.executed, test.passed, test.skipped), (2, 2, 1))
        self.assertEqual(test.pass_rate, 1.0)

    def test_skip_between_pass_and_fail_does_not_hide_transition(self) -> None:
        report = aggregate_runs(
            [run(("t", "passed")), run(("t", "skipped")), run(("t", "failed"))]
        )
        self.assertEqual(report.tests[0].classification, NEWLY_REGRESSED)

    def test_test_skipped_in_every_run_is_unclassified(self) -> None:
        report = aggregate_runs([run(("t", "skipped")), run(("t", "skipped"))])
        self.assertEqual(report.tests, ())
        self.assertEqual(report.unclassified, ("pkg.t",))

    def test_skipped_run_durations_are_excluded_from_p95(self) -> None:
        report = aggregate_runs(
            [run(("t", "passed", "0.2")), run(("t", "skipped", "99.0"))]
        )
        self.assertEqual(report.tests[0].duration_p95_s, 0.2)


class TestEmptySuitesAndEdges(unittest.TestCase):
    def test_empty_testsuites_document_yields_no_records(self) -> None:
        self.assertEqual(parse_junit_records("<testsuites/>"), ())

    def test_blank_document_yields_no_records(self) -> None:
        self.assertEqual(parse_junit_records("  \n"), ())
        self.assertEqual(parse_junit_records(b""), ())

    def test_empty_suites_only_is_empty_report(self) -> None:
        report = aggregate_runs(["<testsuites/>", "<testsuites><testsuite/></testsuites>"])
        self.assertEqual(report.run_count, 2)
        self.assertEqual(report.tests, ())
        self.assertEqual(report.unclassified, ())

    def test_no_runs_is_empty_report(self) -> None:
        report = aggregate_runs([])
        self.assertEqual((report.run_count, report.tests), (0, ()))

    def test_empty_run_in_sequence_does_not_change_verdict(self) -> None:
        report = aggregate_runs([run(("t", "passed")), "<testsuites/>", run(("t", "failed"))])
        self.assertEqual(report.run_count, 3)
        self.assertEqual(report.tests[0].classification, NEWLY_REGRESSED)

    def test_doctype_in_any_run_fails_the_aggregate(self) -> None:
        with self.assertRaises(ValueError):
            aggregate_runs([run(("t", "passed")), DOCTYPE_DOC])

    def test_report_is_frozen(self) -> None:
        report = aggregate_runs([run(("t", "passed"))])
        with self.assertRaises(dataclasses.FrozenInstanceError):
            report.run_count = 9  # type: ignore[misc]


class TestDeterministicOutput(unittest.TestCase):
    def setUp(self) -> None:
        self.report = aggregate_runs(
            [
                run(("b_flaky", "passed"), ("a_stable", "passed"), ("c_fail", "failed")),
                run(("b_flaky", "failed"), ("a_stable", "passed"), ("c_fail", "failed")),
                run(("b_flaky", "passed"), ("a_stable", "passed"), ("c_fail", "failed")),
            ]
        )

    def test_json_is_sorted_by_identifier_with_sorted_keys(self) -> None:
        text = to_json(self.report)
        data = json.loads(text)
        self.assertEqual(
            [t["identifier"] for t in data["tests"]], ["pkg.a_stable", "pkg.b_flaky", "pkg.c_fail"]
        )
        self.assertEqual(text, json.dumps(report_to_dict(self.report), sort_keys=True, indent=2) + "\n")
        self.assertEqual(data["classification_counts"][FLAKY], 1)

    def test_json_is_identical_across_repeated_aggregation(self) -> None:
        runs = [run(("b", "passed"), ("a", "failed")), run(("b", "failed"), ("a", "failed"))]
        self.assertEqual(to_json(aggregate_runs(runs)), to_json(aggregate_runs(runs)))

    def test_json_test_order_does_not_depend_on_case_order_in_xml(self) -> None:
        forward = aggregate_runs([run(("a", "passed"), ("b", "failed"))])
        reverse = aggregate_runs([run(("b", "failed"), ("a", "passed"))])
        self.assertEqual(to_json(forward), to_json(reverse))

    def test_ranking_orders_by_flakiness_then_failures(self) -> None:
        order = [t.identifier for t in ranked(self.report)]
        self.assertEqual(order, ["pkg.b_flaky", "pkg.c_fail", "pkg.a_stable"])

    def test_markdown_table_is_ranked_and_deterministic(self) -> None:
        text = to_markdown(self.report)
        self.assertEqual(text, to_markdown(self.report))
        rows = [line for line in text.splitlines() if line.startswith("| ") and "pkg." in line]
        self.assertEqual(len(rows), 3)
        self.assertIn("| 1 | pkg.b_flaky | flaky |", rows[0])
        self.assertIn("| 2 | pkg.c_fail | stable_fail |", rows[1])
        self.assertIn("| 3 | pkg.a_stable | stable_pass |", rows[2])

    def test_markdown_escapes_pipes_in_identifiers(self) -> None:
        report = aggregate_runs([run(("a|b", "passed"))])
        self.assertIn("pkg.a\\|b", to_markdown(report))

    def test_markdown_counts_unclassified_tests(self) -> None:
        report = aggregate_runs([run(("t", "skipped"))])
        self.assertIn("Not classified (skipped in every run): 1", to_markdown(report))


if __name__ == "__main__":
    unittest.main()
