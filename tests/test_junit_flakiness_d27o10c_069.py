import json
import unittest

from repo_ready.junit_flakiness_d27o10c_069 import (
    FLAKY,
    NEWLY_REGRESSED,
    STABLE_FAIL,
    STABLE_PASS,
    CaseResult,
    DoctypeRejectedError,
    aggregate_runs,
    parse_junit_xml,
    report_to_json,
    report_to_markdown,
)

ENTITY_DOC = (
    '<?xml version="1.0"?>\n'
    '<!DOCTYPE testsuites [<!ENTITY boom "BOOM">]>\n'
    "<testsuites><testsuite><testcase classname=\"c\" name=\"t\">"
    "<failure>&boom;</failure></testcase></testsuite></testsuites>\n"
)
PLAIN_DOC = (
    '<?xml version="1.0"?>\n'
    '<testsuites><testsuite name="s">'
    '<testcase classname="pkg.a" name="ok" time="0.5"/>'
    '<testcase classname="pkg.a" name="bad" time="1.5"><failure/></testcase>'
    '<testcase classname="pkg.b" name="skip" time="0"><skipped/></testcase>'
    "</testsuite></testsuites>\n"
)


def case(identifier, status, duration=0.0):
    return CaseResult(identifier=identifier, status=status, duration=duration)


def run_of(*pairs):
    """Build one run from (identifier, status) pairs; durations are 1.0."""
    return [case(identifier, status, 1.0) for identifier, status in pairs]


def by_name(report):
    return {test.identifier: test for test in report["tests"]}


class TestParseJunitXml(unittest.TestCase):
    def test_parses_statuses_and_durations_in_document_order(self):
        results = parse_junit_xml(PLAIN_DOC)
        self.assertEqual(
            results,
            (
                CaseResult("pkg.a.ok", "passed", 0.5),
                CaseResult("pkg.a.bad", "failed", 1.5),
                CaseResult("pkg.b.skip", "skipped", 0.0),
            ),
        )

    def test_bytes_and_str_payloads_agree(self):
        self.assertEqual(
            parse_junit_xml(PLAIN_DOC.encode("utf-8")), parse_junit_xml(PLAIN_DOC)
        )

    def test_rejects_doctype_entity_declaration_utf8(self):
        with self.assertRaises(DoctypeRejectedError):
            parse_junit_xml(ENTITY_DOC.encode("utf-8"))

    def test_rejects_doctype_entity_declaration_as_text(self):
        with self.assertRaises(DoctypeRejectedError):
            parse_junit_xml(ENTITY_DOC)

    def test_rejects_doctype_utf16_with_byte_order_mark(self):
        with self.assertRaises(DoctypeRejectedError):
            parse_junit_xml(ENTITY_DOC.encode("utf-16"))

    def test_rejects_doctype_utf16_without_byte_order_mark(self):
        # The BOM-less UTF-16 bytes contain no ASCII "<!DOCTYPE" sequence, so
        # only the parser's own detection of the DOCTYPE event can refuse it.
        payload = ENTITY_DOC.encode("utf-16-le")
        self.assertNotIn(b"<!DOCTYPE", payload)
        with self.assertRaises(DoctypeRejectedError):
            parse_junit_xml(payload)

    def test_rejects_doctype_utf16_big_endian_without_byte_order_mark(self):
        with self.assertRaises(DoctypeRejectedError):
            parse_junit_xml(ENTITY_DOC.encode("utf-16-be"))

    def test_text_declaring_utf16_with_doctype_is_refused_fail_closed(self):
        # Text is encoded as UTF-8, so the UTF-16 declaration makes expat fail
        # before the DOCTYPE; the payload is still refused, never parsed.
        text = ENTITY_DOC.replace('"1.0"?>', '"1.0" encoding="UTF-16"?>', 1)
        with self.assertRaises(ValueError):
            parse_junit_xml(text)

    def test_rejects_doctype_without_entities(self):
        doc = '<!DOCTYPE testsuites><testsuites/>'
        with self.assertRaises(DoctypeRejectedError):
            parse_junit_xml(doc)

    def test_doctype_error_is_a_value_error_and_hides_document_content(self):
        with self.assertRaises(ValueError) as ctx:
            parse_junit_xml(ENTITY_DOC.replace("BOOM", "SECRETTOKEN42"))
        self.assertNotIn("SECRETTOKEN42", str(ctx.exception))

    def test_malformed_xml_is_value_error(self):
        with self.assertRaises(ValueError):
            parse_junit_xml("<testsuites><testsuite>")

    def test_empty_payload_is_value_error(self):
        with self.assertRaises(ValueError):
            parse_junit_xml("  \n")

    def test_non_text_payload_is_type_error(self):
        with self.assertRaises(TypeError):
            parse_junit_xml(None)  # type: ignore[arg-type]


class TestEmptySuites(unittest.TestCase):
    def test_empty_testsuites_element_yields_no_cases(self):
        self.assertEqual(parse_junit_xml("<testsuites/>"), ())

    def test_testsuite_without_testcases_yields_no_cases(self):
        self.assertEqual(
            parse_junit_xml('<testsuites><testsuite name="x" tests="0"/></testsuites>'),
            (),
        )

    def test_run_with_empty_suite_counts_as_run_but_observes_nothing(self):
        report = aggregate_runs([parse_junit_xml("<testsuites/>"), run_of(("a", "passed"))])
        self.assertEqual(report["runs"], 2)
        self.assertEqual(by_name(report)["a"].runs_observed, 1)

    def test_no_runs_produces_empty_report(self):
        report = aggregate_runs([])
        self.assertEqual(report["runs"], 0)
        self.assertEqual(report["tests"], [])
        self.assertEqual(report["skipped_only"], [])
        self.assertEqual(report["counts"], {STABLE_PASS: 0, STABLE_FAIL: 0, FLAKY: 0, NEWLY_REGRESSED: 0})
        self.assertEqual(json.loads(report_to_json(report))["tests"], [])


class TestMultiRunTransitions(unittest.TestCase):
    def classify(self, statuses):
        runs = [run_of(("t", status)) for status in statuses]
        return by_name(aggregate_runs(runs))["t"]

    def test_always_passing_is_stable_pass(self):
        test = self.classify(["passed", "passed", "passed"])
        self.assertEqual(test.classification, STABLE_PASS)
        self.assertEqual(test.pass_rate, 1.0)
        self.assertEqual(test.flakiness, 0.0)

    def test_always_failing_is_stable_fail(self):
        test = self.classify(["failed", "failed"])
        self.assertEqual(test.classification, STABLE_FAIL)
        self.assertEqual(test.pass_rate, 0.0)

    def test_pass_then_fail_to_the_end_is_newly_regressed(self):
        test = self.classify(["passed", "passed", "failed", "failed"])
        self.assertEqual(test.classification, NEWLY_REGRESSED)
        self.assertEqual(test.pass_rate, 0.5)
        self.assertEqual(test.flakiness, 1 / 3)

    def test_single_failure_after_passes_is_newly_regressed(self):
        self.assertEqual(self.classify(["passed", "failed"]).classification, NEWLY_REGRESSED)

    def test_failing_from_the_first_run_is_not_a_regression(self):
        self.assertEqual(self.classify(["failed", "passed"]).classification, FLAKY)

    def test_alternating_is_flaky_with_full_transition_rate(self):
        test = self.classify(["passed", "failed", "passed", "failed"])
        self.assertEqual(test.classification, FLAKY)
        self.assertEqual(test.flakiness, 1.0)
        self.assertEqual(test.passes, 2)
        self.assertEqual(test.failures, 2)

    def test_fail_then_recover_is_flaky(self):
        self.assertEqual(
            self.classify(["passed", "failed", "passed"]).classification, FLAKY
        )

    def test_single_run_has_zero_flakiness(self):
        test = self.classify(["failed"])
        self.assertEqual(test.classification, STABLE_FAIL)
        self.assertEqual(test.flakiness, 0.0)

    def test_run_order_matters_for_regression(self):
        forward = self.classify(["passed", "failed"])
        reverse = self.classify(["failed", "passed"])
        self.assertEqual(forward.classification, NEWLY_REGRESSED)
        self.assertEqual(reverse.classification, FLAKY)

    def test_test_absent_from_some_runs_uses_only_observed_runs(self):
        runs = [run_of(("t", "passed")), run_of(("other", "passed")), run_of(("t", "failed"))]
        test = by_name(aggregate_runs(runs))["t"]
        self.assertEqual(test.runs_observed, 2)
        self.assertEqual(test.classification, NEWLY_REGRESSED)

    def test_duplicate_identifier_in_one_run_fails_if_any_occurrence_fails(self):
        runs = [[case("t", "passed"), case("t", "failed")]]
        test = by_name(aggregate_runs(runs))["t"]
        self.assertEqual(test.runs_observed, 1)
        self.assertEqual(test.failures, 1)
        self.assertEqual(test.passes, 0)

    def test_classification_counts_match_tests(self):
        runs = [
            run_of(("stable", "passed"), ("broken", "failed"), ("flip", "passed")),
            run_of(("stable", "passed"), ("broken", "failed"), ("flip", "failed")),
        ]
        report = aggregate_runs(runs)
        self.assertEqual(report["counts"][STABLE_PASS], 1)
        self.assertEqual(report["counts"][STABLE_FAIL], 1)
        self.assertEqual(report["counts"][NEWLY_REGRESSED], 1)
        self.assertEqual(report["counts"][FLAKY], 0)


class TestSkippedTests(unittest.TestCase):
    def test_skipped_only_test_is_listed_and_not_classified(self):
        runs = [run_of(("always_skip", "skipped"), ("a", "passed")), run_of(("always_skip", "skipped"))]
        report = aggregate_runs(runs)
        self.assertEqual(report["skipped_only"], ["always_skip"])
        self.assertNotIn("always_skip", by_name(report))

    def test_skips_are_counted_but_excluded_from_pass_rate(self):
        runs = [
            run_of(("t", "passed")),
            run_of(("t", "skipped")),
            run_of(("t", "failed")),
        ]
        test = by_name(aggregate_runs(runs))["t"]
        self.assertEqual(test.skips, 1)
        self.assertEqual(test.runs_observed, 2)
        self.assertEqual(test.pass_rate, 0.5)

    def test_skip_between_pass_and_fail_is_not_a_transition(self):
        runs = [run_of(("t", "passed")), run_of(("t", "skipped")), run_of(("t", "failed"))]
        test = by_name(aggregate_runs(runs))["t"]
        self.assertEqual(test.classification, NEWLY_REGRESSED)
        self.assertEqual(test.flakiness, 1.0)

    def test_skipped_durations_do_not_affect_p95(self):
        runs = [[case("t", "passed", 2.0)], [case("t", "skipped", 99.0)]]
        self.assertEqual(by_name(aggregate_runs(runs))["t"].duration_p95, 2.0)

    def test_skip_directly_parsed_from_xml_is_skipped(self):
        results = parse_junit_xml('<testsuites><testsuite><testcase name="s"><skipped/></testcase></testsuite></testsuites>')
        self.assertEqual(results[0].status, "skipped")
        self.assertEqual(aggregate_runs([results])["skipped_only"], ["s"])


class TestPassRateAndP95(unittest.TestCase):
    def test_pass_rate_is_exact_fraction_of_executed_runs(self):
        runs = [run_of(("t", "passed"))] * 2 + [run_of(("t", "failed"))]
        test = by_name(aggregate_runs(runs))["t"]
        self.assertEqual(test.pass_rate, 2 / 3)

    def test_p95_uses_nearest_rank(self):
        runs = [[case("t", "passed", float(value))] for value in range(1, 21)]
        self.assertEqual(by_name(aggregate_runs(runs))["t"].duration_p95, 19.0)

    def test_p95_of_single_observation_is_that_duration(self):
        self.assertEqual(
            by_name(aggregate_runs([[case("t", "failed", 3.25)]]))["t"].duration_p95, 3.25
        )

    def test_missing_or_invalid_time_attribute_counts_as_zero(self):
        results = parse_junit_xml(
            '<testsuites><testsuite>'
            '<testcase name="a"/><testcase name="b" time="nan"/>'
            '<testcase name="c" time="-4"/><testcase name="d" time="oops"/>'
            "</testsuite></testsuites>"
        )
        self.assertEqual([r.duration for r in results], [0.0, 0.0, 0.0, 0.0])


class TestRankingAndRendering(unittest.TestCase):
    def test_ranking_by_flakiness_then_failures_then_identifier(self):
        runs = [
            run_of(("b_flaky", "passed"), ("a_flaky", "passed"), ("c_fail", "failed"), ("z_fail", "failed")),
            run_of(("b_flaky", "failed"), ("a_flaky", "failed"), ("c_fail", "failed"), ("z_fail", "failed")),
            run_of(("b_flaky", "passed"), ("a_flaky", "failed"), ("c_fail", "failed"), ("z_fail", "failed")),
        ]
        order = [test.identifier for test in aggregate_runs(runs)["tests"]]
        # b: p,f,p has flakiness 1.0; a: p,p,f has 0.5; c and z share 0.0 and
        # 3 failures, so identifier breaks the tie.
        self.assertEqual(order, ["b_flaky", "a_flaky", "c_fail", "z_fail"])

    def test_failure_count_breaks_flakiness_ties(self):
        runs = [
            run_of(("few", "passed"), ("many", "passed")),
            run_of(("few", "failed"), ("many", "failed")),
            run_of(("few", "passed"), ("many", "failed")),
            run_of(("few", "passed"), ("many", "failed")),
        ]
        order = [test.identifier for test in aggregate_runs(runs)["tests"]]
        self.assertEqual(order, ["few", "many"])

    def test_json_is_sorted_and_deterministic(self):
        runs = [run_of(("b", "passed"), ("a", "failed")), run_of(("b", "failed"), ("a", "failed"))]
        first = report_to_json(aggregate_runs(runs))
        second = report_to_json(aggregate_runs(runs))
        self.assertEqual(first, second)
        decoded = json.loads(first)
        self.assertEqual(list(decoded), sorted(decoded))
        self.assertEqual(decoded["runs"], 2)
        self.assertEqual(decoded["tests"][0]["identifier"], "b")
        self.assertEqual(decoded["tests"][0]["classification"], NEWLY_REGRESSED)

    def test_markdown_table_has_ranked_rows(self):
        runs = [run_of(("ok", "passed"), ("bad", "failed")), run_of(("ok", "passed"), ("bad", "failed"))]
        markdown = report_to_markdown(aggregate_runs(runs))
        rows = [line for line in markdown.splitlines() if line.startswith("| ") and line[2:3].isdigit()]
        self.assertEqual(len(rows), 2)
        self.assertIn("| 1 | bad | stable_fail |", rows[0])
        self.assertIn("| 2 | ok | stable_pass |", rows[1])

    def test_markdown_escapes_pipes_in_identifiers(self):
        runs = [run_of(("a|b", "passed"))]
        self.assertIn("a\\|b", report_to_markdown(aggregate_runs(runs)))

    def test_markdown_lists_skipped_only_tests(self):
        runs = [run_of(("never", "skipped"))]
        self.assertIn("- never", report_to_markdown(aggregate_runs(runs)))


if __name__ == "__main__":
    unittest.main()
