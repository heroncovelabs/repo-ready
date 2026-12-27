import json
import unittest

from repo_ready.junit_flakiness_d27o9b_107 import (
    FLAKY,
    NEWLY_REGRESSED,
    STABLE_FAIL,
    STABLE_PASS,
    DoctypeRejectedError,
    analyze_junit_runs,
    classify,
    parse_junit_run,
    percentile,
)

TESTSUITES = '<?xml version="1.0" encoding="UTF-8"?>\n<testsuites>\n{body}\n</testsuites>\n'


def run(*cases):
    """Build a JUnit document from (name, status[, time]) tuples."""
    parts = []
    for case in cases:
        name, status = case[0], case[1]
        time = case[2] if len(case) > 2 else "0.5"
        attrs = f'classname="suite" name="{name}" time="{time}"'
        if status == "passed":
            parts.append(f"<testcase {attrs}/>")
        elif status == "failed":
            parts.append(f'<testcase {attrs}><failure message="boom">x</failure></testcase>')
        elif status == "skipped":
            parts.append(f"<testcase {attrs}><skipped/></testcase>")
        else:
            raise AssertionError(status)
    return TESTSUITES.format(body="\n".join(parts))


def history(name, statuses):
    """One document per run for a single test, oldest first."""
    return [run((name, s)) for s in statuses]


def classification_of(name, statuses):
    report = analyze_junit_runs(history(name, statuses))
    (test,) = report.tests
    return test.classification


class ClassificationTransitionTests(unittest.TestCase):
    def test_always_passing_is_stable_pass(self):
        self.assertEqual(classification_of("t", ["passed"] * 4), STABLE_PASS)

    def test_always_failing_is_stable_fail(self):
        self.assertEqual(classification_of("t", ["failed"] * 3), STABLE_FAIL)

    def test_pass_then_sustained_failure_is_newly_regressed(self):
        self.assertEqual(
            classification_of("t", ["passed", "passed", "failed", "failed"]),
            NEWLY_REGRESSED,
        )

    def test_single_pass_to_fail_transition_is_newly_regressed(self):
        self.assertEqual(classification_of("t", ["passed", "failed"]), NEWLY_REGRESSED)

    def test_alternating_results_are_flaky(self):
        self.assertEqual(
            classification_of("t", ["passed", "failed", "passed", "failed"]), FLAKY
        )

    def test_regression_that_recovers_is_flaky(self):
        self.assertEqual(
            classification_of("t", ["passed", "failed", "passed"]), FLAKY
        )

    def test_failure_then_recovery_is_flaky_not_regressed(self):
        self.assertEqual(classification_of("t", ["failed", "passed"]), FLAKY)

    def test_classify_empty_sequence_is_none(self):
        self.assertIsNone(classify([]))

    def test_classification_is_order_sensitive(self):
        self.assertEqual(classification_of("t", ["failed", "passed"]), FLAKY)
        self.assertEqual(classification_of("t", ["passed", "failed"]), NEWLY_REGRESSED)

    def test_each_test_is_classified_independently_across_runs(self):
        docs = [
            run(("a", "passed"), ("b", "failed"), ("c", "passed")),
            run(("a", "passed"), ("b", "passed"), ("c", "failed")),
            run(("a", "passed"), ("b", "failed"), ("c", "failed")),
        ]
        by_name = {t.identifier: t.classification for t in analyze_junit_runs(docs).tests}
        self.assertEqual(
            by_name,
            {"suite.a": STABLE_PASS, "suite.b": FLAKY, "suite.c": NEWLY_REGRESSED},
        )

    def test_test_missing_from_some_runs_uses_only_runs_it_appears_in(self):
        docs = [run(("t", "failed")), run(("other", "passed")), run(("t", "failed"))]
        report = analyze_junit_runs(docs)
        test = {t.identifier: t for t in report.tests}["suite.t"]
        self.assertEqual(test.classification, STABLE_FAIL)
        self.assertEqual(test.runs, 2)
        self.assertEqual(report.run_count, 3)


class RatesAndPercentileTests(unittest.TestCase):
    def test_exact_pass_rate_and_flakiness(self):
        docs = history("t", ["passed", "failed", "passed"])
        test = analyze_junit_runs(docs).tests[0]
        self.assertEqual((test.executed, test.passed, test.failed), (3, 2, 1))
        self.assertEqual(test.pass_rate, 2 / 3)
        self.assertEqual(test.flakiness, 1 / 3)

    def test_duration_p95_uses_linear_interpolation(self):
        docs = [run(("t", "passed", str(v))) for v in (1, 2, 3, 4, 5)]
        test = analyze_junit_runs(docs).tests[0]
        self.assertAlmostEqual(test.duration_p95_s, 4.8)

    def test_percentile_helper_edge_cases(self):
        self.assertIsNone(percentile([], 0.95))
        self.assertEqual(percentile([7.0], 0.95), 7.0)
        self.assertEqual(percentile([0.0, 10.0], 0.5), 5.0)

    def test_invalid_time_is_excluded_from_p95(self):
        docs = [
            run(("t", "passed", "nan")),
            run(("t", "passed", "-1")),
            run(("t", "passed", "oops")),
        ]
        self.assertIsNone(analyze_junit_runs(docs).tests[0].duration_p95_s)

    def test_p95_includes_failed_and_skipped_appearances_with_valid_time(self):
        docs = [run(("t", "failed", "2.0")), run(("t", "skipped", "4.0"))]
        test = analyze_junit_runs(docs).tests[0]
        self.assertEqual(test.duration_p95_s, percentile([2.0, 4.0], 0.95))


class SkippedTests(unittest.TestCase):
    def test_skipped_outcome_is_not_counted_in_pass_rate(self):
        docs = [run(("t", "passed")), run(("t", "skipped")), run(("t", "passed"))]
        test = analyze_junit_runs(docs).tests[0]
        self.assertEqual(test.classification, STABLE_PASS)
        self.assertEqual((test.executed, test.skipped, test.pass_rate), (2, 1, 1.0))

    def test_skip_between_failures_keeps_stable_fail(self):
        docs = [run(("t", "failed")), run(("t", "skipped")), run(("t", "failed"))]
        self.assertEqual(analyze_junit_runs(docs).tests[0].classification, STABLE_FAIL)

    def test_test_skipped_in_every_run_is_not_classified(self):
        docs = [run(("t", "skipped")), run(("t", "skipped"))]
        report = analyze_junit_runs(docs)
        self.assertEqual(report.tests, ())
        self.assertEqual(report.skipped_only, ("suite.t",))

    def test_skipped_only_test_has_no_rate_and_appears_in_markdown(self):
        report = analyze_junit_runs([run(("t", "skipped"))])
        self.assertIn("## Skipped in every run", report.to_markdown())
        self.assertIn("- suite.t", report.to_markdown())
        self.assertEqual(json.loads(report.to_json())["skipped_only"], ["suite.t"])


class EmptySuiteTests(unittest.TestCase):
    def test_empty_testsuite_yields_no_cases(self):
        self.assertEqual(parse_junit_run('<testsuite name="s" tests="0"/>'), ())

    def test_empty_string_and_whitespace_are_empty_runs(self):
        self.assertEqual(parse_junit_run(""), ())
        self.assertEqual(parse_junit_run(b"  \n\t "), ())

    def test_all_empty_runs_give_empty_report(self):
        report = analyze_junit_runs(["", run(), '<testsuites/>'])
        self.assertEqual(report.run_count, 3)
        self.assertEqual(report.tests, ())
        self.assertEqual(report.skipped_only, ())
        self.assertEqual(json.loads(report.to_json())["tests"], [])
        self.assertIn("| Rank |", report.to_markdown())

    def test_no_runs_gives_empty_report(self):
        report = analyze_junit_runs([])
        self.assertEqual((report.run_count, report.tests), (0, ()))

    def test_empty_run_in_history_does_not_change_transitions(self):
        docs = [run(("t", "passed")), run(), run(("t", "failed"))]
        self.assertEqual(analyze_junit_runs(docs).tests[0].classification, NEWLY_REGRESSED)


class EntityRejectionTests(unittest.TestCase):
    BILLION_LAUGHS = (
        '<?xml version="1.0"?>\n'
        "<!DOCTYPE lolz [\n"
        '<!ENTITY lol "lol">\n'
        '<!ENTITY lol2 "&lol;&lol;&lol;&lol;&lol;&lol;&lol;&lol;&lol;&lol;">\n'
        "]>\n<testsuites><testsuite><testcase name=\"&lol2;\"/></testsuite></testsuites>"
    )
    ENTITY_BODY = (
        '<?xml version="1.0"?>\n<!DOCTYPE t [<!ENTITY secret "s3cr3t">]>\n'
        '<testsuites><testcase name="&secret;"/></testsuites>'
    )

    def assertRejected(self, document):
        with self.assertRaises(DoctypeRejectedError) as ctx:
            parse_junit_run(document)
        self.assertIsInstance(ctx.exception, ValueError)
        self.assertNotIn("s3cr3t", str(ctx.exception))

    def test_internal_entity_declaration_is_rejected(self):
        self.assertRejected(self.ENTITY_BODY)

    def test_billion_laughs_is_rejected_before_expansion(self):
        self.assertRejected(self.BILLION_LAUGHS)

    def test_doctype_without_entities_is_rejected(self):
        self.assertRejected('<!DOCTYPE testsuites><testsuites/>')

    def test_external_doctype_is_rejected(self):
        self.assertRejected(
            '<!DOCTYPE t SYSTEM "http://example.invalid/x.dtd"><testsuites/>'
        )

    def test_doctype_after_comment_is_rejected(self):
        self.assertRejected('<?xml version="1.0"?><!-- c --><!DOCTYPE t [<!ENTITY e "x">]><t/>')

    def test_doctype_rejected_for_bytes_and_text(self):
        self.assertRejected(self.ENTITY_BODY.encode("utf-8"))
        self.assertRejected(self.ENTITY_BODY)

    def test_utf16_with_bom_doctype_is_rejected(self):
        self.assertRejected(self.ENTITY_BODY.encode("utf-16"))

    def test_utf16_without_bom_doctype_is_rejected(self):
        self.assertRejected(self.ENTITY_BODY.encode("utf-16-le"))
        self.assertRejected(self.ENTITY_BODY.encode("utf-16-be"))

    def test_utf16_doctype_text_decoded_from_bytes_is_rejected(self):
        text = self.ENTITY_BODY.encode("utf-16-le").decode("utf-16-le")
        self.assertRejected(text)

    def test_utf16_bytes_without_declaration_doctype_is_rejected(self):
        body = '<!DOCTYPE t [<!ENTITY e "x">]><testsuites/>'
        self.assertRejected(body.encode("utf-16"))
        self.assertRejected(body.encode("utf-16-le"))

    def test_doctype_rejected_in_analysis(self):
        with self.assertRaises(DoctypeRejectedError):
            analyze_junit_runs([run(("t", "passed")), self.ENTITY_BODY])

    def test_entity_reference_without_declaration_is_malformed(self):
        with self.assertRaises(ValueError) as ctx:
            parse_junit_run('<testsuites><testcase name="&nope;"/></testsuites>')
        self.assertNotIsInstance(ctx.exception, DoctypeRejectedError)
        self.assertNotIn("nope", str(ctx.exception))

    def test_predefined_entities_in_body_are_plain_text_not_declarations(self):
        cases = parse_junit_run('<testsuites><testcase name="a &amp; b"/></testsuites>')
        self.assertEqual(cases[0].identifier, "a & b")

    def test_malformed_xml_raises_without_content(self):
        with self.assertRaises(ValueError) as ctx:
            parse_junit_run("<testsuites><testcase name='leak-me'>")
        self.assertIn("malformed JUnit XML", str(ctx.exception))
        self.assertNotIn("leak-me", str(ctx.exception))

    def test_non_text_input_is_type_error(self):
        with self.assertRaises(TypeError):
            parse_junit_run(None)
        with self.assertRaises(TypeError):
            analyze_junit_runs("<testsuites/>")


class ParsingTests(unittest.TestCase):
    def test_namespaced_nested_cases_are_found(self):
        doc = (
            '<ns:testsuites xmlns:ns="urn:x"><ns:testsuite>'
            '<ns:testcase classname="c" name="n"><ns:error/></ns:testcase>'
            "</ns:testsuite></ns:testsuites>"
        )
        (case,) = parse_junit_run(doc)
        self.assertEqual((case.identifier, case.status), ("c.n", "failed"))

    def test_unnamed_case_identifier(self):
        (case,) = parse_junit_run("<testsuite><testcase/></testsuite>")
        self.assertEqual(case.identifier, "<unnamed>")

    def test_case_without_time_has_no_duration(self):
        (case,) = parse_junit_run('<testsuite><testcase name="x"/></testsuite>')
        self.assertIsNone(case.duration_s)


class DeterministicOutputTests(unittest.TestCase):
    def docs(self):
        return [
            run(("zeta", "passed"), ("alpha", "failed"), ("mid", "passed")),
            run(("zeta", "failed"), ("alpha", "failed"), ("mid", "passed")),
            run(("zeta", "passed"), ("alpha", "failed"), ("mid", "failed")),
        ]

    def test_json_is_sorted_and_stable_across_calls(self):
        first = analyze_junit_runs(self.docs()).to_json()
        second = analyze_junit_runs(list(self.docs())).to_json()
        self.assertEqual(first, second)
        data = json.loads(first)
        self.assertEqual([t["identifier"] for t in data["tests"]],
                         ["suite.alpha", "suite.mid", "suite.zeta"])
        self.assertEqual(list(data["tests"][0]), sorted(data["tests"][0]))

    def test_ranking_orders_by_flakiness_then_failures(self):
        report = analyze_junit_runs(self.docs())
        order = [t.identifier for t in report.ranked()]
        # zeta: flakiness 1/3, mid: 1/3 with 1 failure, alpha: 0 flakiness, 3 failures
        self.assertEqual(order, ["suite.mid", "suite.zeta", "suite.alpha"])

    def test_ties_break_on_identifier(self):
        report = analyze_junit_runs([run(("b", "passed")), run(("a", "passed"))])
        self.assertEqual([t.identifier for t in report.ranked()], ["suite.a", "suite.b"])

    def test_markdown_rows_follow_ranking_and_escape_pipes(self):
        docs = [run(("a|b", "passed")), run(("a|b", "failed")), run(("c", "failed"))]
        md = analyze_junit_runs(docs).to_markdown()
        rows = [line for line in md.splitlines() if line.startswith("| ") and line[2:3].isdigit()]
        self.assertTrue(rows[0].startswith("| 1 | suite.a\\|b | newly_regressed"))
        self.assertTrue(rows[1].startswith("| 2 | suite.c | stable_fail"))

    def test_markdown_is_deterministic(self):
        self.assertEqual(
            analyze_junit_runs(self.docs()).to_markdown(),
            analyze_junit_runs(self.docs()).to_markdown(),
        )


if __name__ == "__main__":
    unittest.main()
