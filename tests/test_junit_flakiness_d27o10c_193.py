import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d27o10c_193 import (
    FLAKY,
    NEWLY_REGRESSED,
    STABLE_FAIL,
    STABLE_PASS,
    JUnitReportError,
    analyze_junit_runs,
    parse_junit_report,
    render_json,
    render_markdown,
    report_to_dict,
)

ENTITY_DOC = """\
<?xml version="1.0"?>
<!DOCTYPE testsuites [<!ENTITY boom "BOOM">]>
<testsuites><testsuite name="s"><testcase classname="c" name="t">&boom;</testcase></testsuite></testsuites>
"""

DOCTYPE_ONLY_DOC = """\
<!DOCTYPE testsuites>
<testsuites><testsuite name="s"><testcase classname="c" name="t"/></testsuite></testsuites>
"""


def suite(*cases: str) -> str:
    """Build a JUnit document from compact ``name:status[:time]`` case specs."""
    parts = []
    for spec in cases:
        bits = spec.split(":")
        name, status = bits[0], bits[1]
        time = bits[2] if len(bits) > 2 else "0.5"
        attrs = f'classname="pkg" name="{name}" time="{time}"'
        if status == "pass":
            parts.append(f"<testcase {attrs}/>")
        elif status == "fail":
            parts.append(f"<testcase {attrs}><failure message=\"x\"/></testcase>")
        elif status == "skip":
            parts.append(f"<testcase {attrs}><skipped/></testcase>")
        else:
            raise AssertionError(status)
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        f'<testsuites><testsuite name="unit">{"".join(parts)}</testsuite></testsuites>'
    )


def classify_sequence(*statuses: str) -> str:
    """Classify test ``t`` given one status per run."""
    docs = [suite(f"t:{status}") for status in statuses]
    report = analyze_junit_runs(docs)
    assert len(report.tests) == 1, report
    return report.tests[0].classification


class TestEntityRejection(unittest.TestCase):
    def test_doctype_with_entity_declaration_is_rejected(self):
        with self.assertRaises(JUnitReportError):
            parse_junit_report(ENTITY_DOC)

    def test_doctype_without_entities_is_rejected(self):
        with self.assertRaises(JUnitReportError):
            parse_junit_report(DOCTYPE_ONLY_DOC)

    def test_doctype_after_comment_prolog_is_rejected(self):
        doc = "<!-- lead -->\n" + DOCTYPE_ONLY_DOC
        with self.assertRaises(JUnitReportError):
            parse_junit_report(doc)

    def test_utf8_bytes_doctype_is_rejected(self):
        doc = DOCTYPE_ONLY_DOC.encode("utf-8")
        with self.assertRaises(JUnitReportError):
            parse_junit_report(doc)

    def test_utf16_with_bom_doctype_is_rejected(self):
        doc = ENTITY_DOC.encode("utf-16")
        self.assertTrue(doc.startswith(b"\xff\xfe"))
        with self.assertRaises(JUnitReportError):
            parse_junit_report(doc)

    def test_utf16_without_bom_doctype_is_rejected(self):
        # No byte order mark: the parser must detect UTF-16 itself, so a
        # byte-level or text-level search for "<!DOCTYPE" would miss this.
        doc = ENTITY_DOC.encode("utf-16-le")
        self.assertFalse(doc.startswith((b"\xff\xfe", b"\xfe\xff")))
        with self.assertRaises(JUnitReportError):
            parse_junit_report(doc)

    def test_utf16_big_endian_without_bom_doctype_is_rejected(self):
        doc = DOCTYPE_ONLY_DOC.encode("utf-16-be")
        with self.assertRaises(JUnitReportError):
            parse_junit_report(doc)

    def test_utf16_text_with_doctype_is_rejected(self):
        # The same UTF-16 payload decoded to text is refused as well.
        text = ENTITY_DOC.encode("utf-16").decode("utf-16")
        with self.assertRaises(JUnitReportError):
            parse_junit_report(text)

    def test_entity_reference_without_declaration_is_rejected(self):
        doc = "<testsuites><testsuite><testcase name='t'>&nope;</testcase></testsuite></testsuites>"
        with self.assertRaises(JUnitReportError):
            parse_junit_report(doc)

    def test_rejection_message_does_not_echo_document(self):
        doc = ENTITY_DOC.replace("BOOM", "SECRET_TOKEN_123")
        with self.assertRaises(JUnitReportError) as ctx:
            parse_junit_report(doc)
        self.assertNotIn("SECRET_TOKEN_123", str(ctx.exception))

    def test_plain_document_is_still_accepted(self):
        cases = parse_junit_report(suite("a:pass", "b:fail"))
        self.assertEqual([c.identifier for c in cases], ["pkg.a", "pkg.b"])

    def test_utf16_document_without_doctype_is_accepted(self):
        doc = suite("a:pass").replace('encoding="UTF-8"', 'encoding="UTF-16"')
        cases = parse_junit_report(doc.encode("utf-16"))
        self.assertEqual(len(cases), 1)

    def test_non_text_input_is_type_error(self):
        with self.assertRaises(TypeError):
            parse_junit_report(None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            analyze_junit_runs("<testsuites/>")


class TestMultiRunClassification(unittest.TestCase):
    def test_always_passing_is_stable_pass(self):
        self.assertEqual(classify_sequence("pass", "pass", "pass"), STABLE_PASS)

    def test_always_failing_is_stable_fail(self):
        self.assertEqual(classify_sequence("fail", "fail"), STABLE_FAIL)

    def test_single_run_pass_is_stable_pass(self):
        self.assertEqual(classify_sequence("pass"), STABLE_PASS)

    def test_pass_then_persistent_failure_is_newly_regressed(self):
        self.assertEqual(classify_sequence("pass", "pass", "fail", "fail"), NEWLY_REGRESSED)

    def test_pass_then_single_failure_is_newly_regressed(self):
        self.assertEqual(classify_sequence("pass", "fail"), NEWLY_REGRESSED)

    def test_failure_then_recovery_is_flaky(self):
        self.assertEqual(classify_sequence("fail", "fail", "pass"), FLAKY)

    def test_alternating_is_flaky(self):
        self.assertEqual(classify_sequence("pass", "fail", "pass", "fail"), FLAKY)

    def test_regression_then_recovery_is_flaky(self):
        self.assertEqual(classify_sequence("pass", "fail", "pass"), FLAKY)

    def test_flake_then_regression_is_flaky(self):
        # Two transitions: the test is not a clean pass-to-fail regression.
        self.assertEqual(classify_sequence("pass", "fail", "pass", "fail", "fail"), FLAKY)

    def test_newly_regressed_requires_pass_before_failure(self):
        self.assertNotEqual(classify_sequence("fail", "pass", "fail"), NEWLY_REGRESSED)

    def test_pass_rate_is_exact_over_executed_runs(self):
        report = analyze_junit_runs(
            [suite("t:pass"), suite("t:fail"), suite("t:pass"), suite("t:pass"), suite("t:pass")]
        )
        test = report.tests[0]
        self.assertEqual((test.executed, test.passed, test.failed), (5, 4, 1))
        self.assertEqual(test.pass_rate, 0.8)
        self.assertEqual(test.transitions, 2)
        self.assertEqual(test.flakiness, Fraction(2, 4))

    def test_flakiness_is_zero_for_single_executed_run(self):
        report = analyze_junit_runs([suite("t:fail")])
        self.assertEqual(report.tests[0].flakiness, Fraction(0))

    def test_duplicate_case_in_one_run_fails_if_any_copy_fails(self):
        doc = (
            '<testsuites><testsuite>'
            '<testcase classname="pkg" name="t"/>'
            '<testcase classname="pkg" name="t"><error/></testcase>'
            '</testsuite></testsuites>'
        )
        report = analyze_junit_runs([doc])
        self.assertEqual(report.tests[0].classification, STABLE_FAIL)
        self.assertEqual(report.tests[0].runs, 1)

    def test_test_missing_from_some_runs_uses_observed_runs_only(self):
        report = analyze_junit_runs([suite("a:pass"), suite("b:pass"), suite("a:pass")])
        by_name = {t.identifier: t for t in report.tests}
        self.assertEqual(by_name["pkg.a"].runs, 2)
        self.assertEqual(by_name["pkg.b"].runs, 1)
        self.assertEqual(report.run_count, 3)


class TestSkippedTests(unittest.TestCase):
    def test_skipped_run_does_not_count_towards_pass_rate(self):
        report = analyze_junit_runs([suite("t:pass"), suite("t:skip"), suite("t:pass")])
        test = report.tests[0]
        self.assertEqual((test.runs, test.executed, test.skipped), (3, 2, 1))
        self.assertEqual(test.pass_rate, 1.0)
        self.assertEqual(test.classification, STABLE_PASS)

    def test_skipped_run_between_pass_and_fail_is_not_a_transition(self):
        report = analyze_junit_runs([suite("t:pass"), suite("t:skip"), suite("t:fail")])
        test = report.tests[0]
        self.assertEqual(test.transitions, 1)
        self.assertEqual(test.classification, NEWLY_REGRESSED)

    def test_test_skipped_in_every_run_is_listed_separately(self):
        report = analyze_junit_runs([suite("t:skip", "u:pass"), suite("t:skip")])
        self.assertEqual(report.skipped_only, ("pkg.t",))
        self.assertEqual([t.identifier for t in report.tests], ["pkg.u"])

    def test_skipped_tests_are_absent_from_classification_counts(self):
        report = analyze_junit_runs([suite("t:skip")])
        self.assertEqual(report.tests, ())
        self.assertEqual(sum(report.class_counts().values()), 0)

    def test_skipped_run_durations_are_excluded_from_p95(self):
        report = analyze_junit_runs(
            [suite("t:pass:1.0"), suite("t:skip:900.0"), suite("t:pass:3.0")]
        )
        self.assertEqual(report.tests[0].duration_p95_s, 3.0)


class TestEmptySuites(unittest.TestCase):
    def test_empty_testsuite_yields_no_cases(self):
        self.assertEqual(parse_junit_report("<testsuites><testsuite name='x'/></testsuites>"), ())

    def test_blank_document_yields_no_cases(self):
        self.assertEqual(parse_junit_report("   \n"), ())
        self.assertEqual(parse_junit_report(b""), ())

    def test_no_runs_gives_empty_report(self):
        report = analyze_junit_runs([])
        self.assertEqual(report.run_count, 0)
        self.assertEqual(report.tests, ())
        self.assertEqual(report.skipped_only, ())

    def test_empty_runs_count_towards_run_count_only(self):
        empty = "<testsuites><testsuite/></testsuites>"
        report = analyze_junit_runs([empty, suite("t:pass"), empty])
        self.assertEqual(report.run_count, 3)
        self.assertEqual(report.tests[0].runs, 1)

    def test_empty_report_markdown_has_no_table(self):
        text = render_markdown(analyze_junit_runs([]))
        self.assertIn("No tests with an executed outcome.", text)
        self.assertNotIn("| Rank |", text)


class TestPercentileAndValidation(unittest.TestCase):
    def test_p95_is_nearest_rank(self):
        # 20 executed durations 1..20: nearest rank ceil(0.95*20)=19 -> 19.0
        docs = [suite(f"t:pass:{d}") for d in range(1, 21)]
        report = analyze_junit_runs(docs)
        self.assertEqual(report.tests[0].duration_p95_s, 19.0)

    def test_p95_of_single_run_is_that_run(self):
        self.assertEqual(analyze_junit_runs([suite("t:pass:2.5")]).tests[0].duration_p95_s, 2.5)

    def test_missing_time_counts_as_zero(self):
        doc = "<testsuites><testsuite><testcase classname='c' name='t'/></testsuite></testsuites>"
        self.assertEqual(analyze_junit_runs([doc]).tests[0].duration_p95_s, 0.0)

    def test_negative_or_non_finite_time_is_rejected(self):
        for bad in ("-1", "nan", "inf", "abc"):
            doc = f"<testsuites><testsuite><testcase name='t' time='{bad}'/></testsuite></testsuites>"
            with self.subTest(bad=bad), self.assertRaises(JUnitReportError):
                parse_junit_report(doc)

    def test_malformed_xml_is_rejected(self):
        with self.assertRaises(JUnitReportError):
            parse_junit_report("<testsuites><testsuite>")

    def test_one_rejected_run_fails_whole_analysis(self):
        with self.assertRaises(JUnitReportError):
            analyze_junit_runs([suite("t:pass"), ENTITY_DOC])


class TestDeterministicOutput(unittest.TestCase):
    SPECS = (
        ("steady:pass", "broken:fail", "flip:pass", "reg:pass", "gone:skip"),
        ("steady:pass", "broken:fail", "flip:fail", "reg:pass"),
        ("steady:pass", "broken:fail", "flip:pass", "reg:fail"),
        ("steady:pass", "broken:fail", "flip:fail", "reg:fail"),
    )

    def setUp(self):
        self.runs = [suite(*specs) for specs in self.SPECS]

    def test_ranking_is_flakiness_then_failures_then_identifier(self):
        report = analyze_junit_runs(self.runs)
        names = [t.identifier for t in report.tests]
        self.assertEqual(names, ["pkg.flip", "pkg.reg", "pkg.broken", "pkg.steady"])
        self.assertEqual(report.tests[1].classification, NEWLY_REGRESSED)
        self.assertEqual(report.tests[2].classification, STABLE_FAIL)
        self.assertEqual(report.skipped_only, ("pkg.gone",))

    def test_json_is_sorted_and_stable(self):
        first = render_json(analyze_junit_runs(self.runs))
        second = render_json(analyze_junit_runs(list(self.runs)))
        self.assertEqual(first, second)
        data = json.loads(first)
        self.assertEqual(list(data), sorted(data))
        self.assertEqual(data["class_counts"][FLAKY], 1)
        self.assertEqual(data["class_counts"][STABLE_PASS], 1)

    def test_json_is_independent_of_case_order_within_documents(self):
        reversed_runs = [suite(*reversed(specs)) for specs in self.SPECS]
        self.assertEqual(
            render_json(analyze_junit_runs(self.runs)),
            render_json(analyze_junit_runs(reversed_runs)),
        )

    def test_json_contains_exact_pass_rate_and_p95(self):
        data = report_to_dict(analyze_junit_runs(self.runs))
        by_name = {t["identifier"]: t for t in data["tests"]}
        self.assertEqual(by_name["pkg.flip"]["pass_rate"], 0.5)
        self.assertEqual(by_name["pkg.flip"]["duration_p95_s"], 0.5)
        self.assertEqual(by_name["pkg.steady"]["pass_rate"], 1.0)

    def test_markdown_table_is_ranked_and_deterministic(self):
        text = render_markdown(analyze_junit_runs(self.runs))
        self.assertEqual(text, render_markdown(analyze_junit_runs(self.runs)))
        rows = [line for line in text.splitlines() if line.startswith("| ") and "Rank" not in line and "---" not in line]
        self.assertEqual(len(rows), 4)
        self.assertIn("| 1 | pkg.flip | flaky |", rows[0])
        self.assertIn("| 2 | pkg.reg | newly_regressed |", rows[1])
        self.assertIn("## Skipped in every run", text)
        self.assertIn("- pkg.gone", text)

    def test_markdown_escapes_pipes_in_identifiers(self):
        doc = suite("a|b:fail")
        text = render_markdown(analyze_junit_runs([doc]))
        self.assertIn("pkg.a\\|b", text)


if __name__ == "__main__":
    unittest.main()
