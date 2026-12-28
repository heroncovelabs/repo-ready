import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d27n2_120 import (
    FLAKY,
    NEWLY_REGRESSED,
    STABLE_FAIL,
    STABLE_PASS,
    TestResult,
    analyze_junit_documents,
    analyze_runs,
    parse_junit_results,
    render_json,
    render_markdown,
)

BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"

DOCTYPE_DOC = (
    '<?xml version="1.0" encoding="UTF-8"?>\n'
    '<!DOCTYPE r [<!ENTITY e "boom">]>\n'
    "<testsuites><testsuite><testcase name=\"t\">&e;</testcase>"
    "</testsuite></testsuites>\n"
)
PLAIN_DOC = (
    '<?xml version="1.0" encoding="UTF-8"?>\n'
    '<testsuites><testsuite name="s" tests="3">'
    '<testcase classname="pkg.a" name="ok" time="0.5"/>'
    '<testcase classname="pkg.a" name="bad" time="1.25">'
    '<failure message="m">trace token=hunter2</failure></testcase>'
    '<testcase classname="pkg.b" name="skip" time="0">'
    '<skipped message="s"/></testcase>'
    "</testsuite></testsuites>\n"
)


def as_utf16(text: str, byte_order: str) -> bytes:
    """Encode ``text`` as UTF-16 ("", "le" or "be" byte order), declaring UTF-16.

    Without a byte order mark the XML declaration still says ``UTF-16``, which
    is how such files are written; expat then detects the byte order itself.
    """
    declared = text.replace('encoding="UTF-8"', 'encoding="UTF-16"')
    codec = "utf-16" if byte_order == "" else f"utf-16-{byte_order}"
    return declared.encode(codec)


def r(identifier: str, status: str, duration: float = 1.0) -> TestResult:
    return TestResult(identifier, status, duration)


def run_of(status: str, duration: float = 1.0) -> list[TestResult]:
    return [r("t", status, duration)]


def classify(statuses: list[str]) -> str:
    report = analyze_runs([run_of(s) for s in statuses])
    return report.tests[0].classification


class TestParseJunitResults(unittest.TestCase):
    def test_statuses_durations_and_identifiers(self) -> None:
        results = parse_junit_results(PLAIN_DOC)
        self.assertEqual(
            results,
            (
                TestResult("pkg.a.ok", "passed", 0.5),
                TestResult("pkg.a.bad", "failed", 1.25),
                TestResult("pkg.b.skip", "skipped", 0.0),
            ),
        )

    def test_failure_text_is_not_retained(self) -> None:
        self.assertNotIn("hunter2", repr(parse_junit_results(PLAIN_DOC)))

    def test_namespaced_and_nested_suites(self) -> None:
        xml = (
            '<ns:testsuites xmlns:ns="urn:x"><ns:testsuite>'
            '<ns:testsuite><ns:testcase name="deep" time="2"/></ns:testsuite>'
            "</ns:testsuite></ns:testsuites>"
        )
        self.assertEqual(parse_junit_results(xml), (TestResult("deep", "passed", 2.0),))

    def test_empty_inputs_and_empty_suites(self) -> None:
        self.assertEqual(parse_junit_results(""), ())
        self.assertEqual(parse_junit_results(" \n\t"), ())
        self.assertEqual(parse_junit_results(b"  \n"), ())
        self.assertEqual(parse_junit_results("<testsuites/>"), ())
        self.assertEqual(
            parse_junit_results('<testsuites><testsuite name="empty"/></testsuites>'),
            (),
        )

    def test_missing_time_is_zero_and_invalid_time_is_rejected(self) -> None:
        self.assertEqual(
            parse_junit_results('<testsuite><testcase name="a"/></testsuite>'),
            (TestResult("a", "passed", 0.0),),
        )
        for bad in ("-1", "nan", "inf", "soon"):
            with self.subTest(time=bad):
                xml = f'<testsuite><testcase name="a" time="{bad}"/></testsuite>'
                with self.assertRaises(ValueError) as ctx:
                    parse_junit_results(xml)
                self.assertNotIn(bad, str(ctx.exception))

    def test_malformed_xml_is_rejected_without_echo(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            parse_junit_results("<testsuite><testcase name='hunter2'></testsuite")
        self.assertIn("malformed", str(ctx.exception))
        self.assertNotIn("hunter2", str(ctx.exception))

    def test_non_text_input_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_junit_results(None)  # type: ignore[arg-type]


class TestXmlEntityRejection(unittest.TestCase):
    """The parser's DOCTYPE callback must refuse entity-declaring payloads."""

    def assertRefused(self, document: str | bytes) -> None:
        with self.assertRaises(ValueError) as ctx:
            parse_junit_results(document)
        self.assertIn("DOCTYPE", str(ctx.exception))
        self.assertNotIn("boom", str(ctx.exception))

    def test_utf8_bytes_doctype_refused(self) -> None:
        self.assertRefused(DOCTYPE_DOC.encode("utf-8"))

    def test_text_doctype_refused(self) -> None:
        self.assertRefused(DOCTYPE_DOC)

    def test_utf16_with_bom_doctype_refused(self) -> None:
        self.assertRefused(as_utf16(DOCTYPE_DOC, ""))

    def test_utf16_le_without_bom_doctype_refused(self) -> None:
        self.assertRefused(as_utf16(DOCTYPE_DOC, "le"))

    def test_utf16_be_without_bom_doctype_refused(self) -> None:
        self.assertRefused(as_utf16(DOCTYPE_DOC, "be"))

    def test_utf16_declared_text_with_doctype_refused(self) -> None:
        self.assertRefused(
            DOCTYPE_DOC.replace('encoding="UTF-8"', 'encoding="UTF-16"')
        )

    def test_text_with_leading_bom_and_doctype_refused(self) -> None:
        self.assertRefused(BOM + DOCTYPE_DOC)

    def test_doctype_after_comment_and_pi_refused(self) -> None:
        self.assertRefused(
            "<!-- c --><?pi x?><!DOCTYPE r [<!ENTITY e 'x'>]><r/>"
        )

    def test_doctype_without_internal_subset_refused(self) -> None:
        self.assertRefused("<!DOCTYPE testsuites><testsuites/>")

    def test_undefined_entity_reference_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_junit_results("<testsuite><testcase name='a'>&e;</testcase></testsuite>")

    def test_plain_document_still_accepted_in_utf16(self) -> None:
        for encoded in (as_utf16(PLAIN_DOC, ""), as_utf16(PLAIN_DOC, "le")):
            with self.subTest(encoded=encoded[:4]):
                self.assertEqual(len(parse_junit_results(encoded)), 3)


class TestAggregationTransitions(unittest.TestCase):
    def test_stable_pass(self) -> None:
        self.assertEqual(classify(["passed", "passed", "passed"]), STABLE_PASS)

    def test_stable_fail(self) -> None:
        self.assertEqual(classify(["failed", "failed"]), STABLE_FAIL)

    def test_newly_regressed_after_pass_prefix(self) -> None:
        self.assertEqual(classify(["passed", "passed", "failed", "failed"]), NEWLY_REGRESSED)

    def test_single_pass_then_fail_is_newly_regressed(self) -> None:
        self.assertEqual(classify(["passed", "failed"]), NEWLY_REGRESSED)

    def test_fail_then_recovery_is_flaky(self) -> None:
        self.assertEqual(classify(["failed", "passed"]), FLAKY)

    def test_alternating_is_flaky(self) -> None:
        self.assertEqual(classify(["passed", "failed", "passed", "failed"]), FLAKY)

    def test_regression_then_recovery_is_flaky(self) -> None:
        self.assertEqual(classify(["passed", "failed", "failed", "passed"]), FLAKY)

    def test_run_order_matters(self) -> None:
        self.assertEqual(classify(["passed", "failed"]), NEWLY_REGRESSED)
        self.assertEqual(classify(["failed", "passed"]), FLAKY)

    def test_exact_pass_rate_and_flip_rate(self) -> None:
        triage = analyze_runs([run_of("passed"), run_of("passed"), run_of("failed")]).tests[0]
        self.assertEqual(triage.pass_rate, Fraction(2, 3))
        self.assertEqual(triage.flip_rate, Fraction(1, 2))
        self.assertEqual(
            (triage.executed_runs, triage.passed_runs, triage.failed_runs),
            (3, 2, 1),
        )

    def test_p95_nearest_rank(self) -> None:
        durations = [float(d) for d in range(1, 21)]  # 1..20
        runs = [run_of("passed", d) for d in durations]
        self.assertEqual(analyze_runs(runs).tests[0].p95_s, 19.0)

    def test_p95_single_run(self) -> None:
        self.assertEqual(analyze_runs([run_of("failed", 3.5)]).tests[0].p95_s, 3.5)

    def test_multiple_tests_are_tracked_independently(self) -> None:
        runs = [
            [r("a", "passed"), r("b", "failed")],
            [r("a", "failed"), r("b", "failed")],
        ]
        report = analyze_runs(runs)
        by_id = {t.identifier: t.classification for t in report.tests}
        self.assertEqual(by_id, {"a": NEWLY_REGRESSED, "b": STABLE_FAIL})
        self.assertEqual(report.run_count, 2)


class TestSkippedAndEmpty(unittest.TestCase):
    def test_skipped_runs_are_excluded_from_classification(self) -> None:
        runs = [run_of("passed"), run_of("skipped"), run_of("failed")]
        triage = analyze_runs(runs).tests[0]
        self.assertEqual(triage.classification, NEWLY_REGRESSED)
        self.assertEqual(triage.skipped_runs, 1)
        self.assertEqual(triage.executed_runs, 2)
        self.assertEqual(triage.pass_rate, Fraction(1, 2))

    def test_skipped_between_pass_and_fail_does_not_make_flaky(self) -> None:
        triage = analyze_runs([run_of("passed"), run_of("skipped"), run_of("passed")]).tests[0]
        self.assertEqual(triage.classification, STABLE_PASS)
        self.assertEqual(triage.flip_rate, Fraction(0))

    def test_always_skipped_is_not_classified(self) -> None:
        report = analyze_runs([run_of("skipped"), run_of("skipped")])
        self.assertEqual(report.tests, ())
        self.assertEqual(report.skipped_only, ("t",))

    def test_empty_runs_list(self) -> None:
        report = analyze_runs([])
        self.assertEqual((report.run_count, report.tests, report.skipped_only), (0, (), ()))

    def test_run_without_testcases_counts_as_run(self) -> None:
        report = analyze_runs([[], run_of("passed"), []])
        self.assertEqual(report.run_count, 3)
        self.assertEqual(report.tests[0].executed_runs, 1)

    def test_duplicate_identifier_in_one_run_failed_wins(self) -> None:
        report = analyze_runs([[r("t", "passed", 1.0), r("t", "failed", 2.0)]])
        triage = report.tests[0]
        self.assertEqual(triage.classification, STABLE_FAIL)
        self.assertEqual(triage.p95_s, 3.0)

    def test_invalid_result_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            analyze_runs([[TestResult("t", "weird")]])
        with self.assertRaises(ValueError):
            analyze_runs([[TestResult("t", "passed", -1.0)]])


class TestDocumentsAndRendering(unittest.TestCase):
    def setUp(self) -> None:
        self.report = analyze_runs(
            [
                [r("zeta.flaky", "passed"), r("alpha.bad", "failed"), r("beta.new", "passed")],
                [r("zeta.flaky", "failed"), r("alpha.bad", "failed"), r("beta.new", "failed")],
                [r("zeta.flaky", "passed"), r("alpha.bad", "failed"), r("beta.new", "failed")],
                [r("zeta.flaky", "failed"), r("alpha.bad", "failed"), r("beta.new", "failed")],
            ]
        )

    def test_analyze_junit_documents_end_to_end(self) -> None:
        report = analyze_junit_documents([PLAIN_DOC, as_utf16(PLAIN_DOC, "")])
        self.assertEqual(report.run_count, 2)
        ids = {t.identifier: t.classification for t in report.tests}
        self.assertEqual(ids, {"pkg.a.ok": STABLE_PASS, "pkg.a.bad": STABLE_FAIL})
        self.assertEqual(report.skipped_only, ("pkg.b.skip",))

    def test_analyze_junit_documents_refuses_doctype(self) -> None:
        with self.assertRaises(ValueError):
            analyze_junit_documents([PLAIN_DOC, DOCTYPE_DOC])

    def test_ranking_by_flip_then_failures_then_identifier(self) -> None:
        self.assertEqual(
            [t.identifier for t in self.report.ranked()],
            ["zeta.flaky", "beta.new", "alpha.bad"],
        )

    def test_ranking_ties_break_on_failed_count_then_identifier(self) -> None:
        report = analyze_runs([
            [r("b", "passed"), r("a", "passed"), r("c", "passed")],
            [r("b", "failed"), r("a", "failed"), r("c", "failed")],
        ])
        # all flip rate 1, failed runs 1 each -> identifier order
        self.assertEqual([t.identifier for t in report.ranked()], ["a", "b", "c"])

    def test_json_is_sorted_and_deterministic(self) -> None:
        text = render_json(self.report)
        self.assertEqual(text, render_json(self.report))
        data = json.loads(text)
        self.assertEqual(
            [t["identifier"] for t in data["tests"]],
            ["alpha.bad", "beta.new", "zeta.flaky"],
        )
        self.assertEqual(data["ranking"], ["zeta.flaky", "beta.new", "alpha.bad"])
        self.assertEqual(data["tests"][2]["pass_rate"], "1/2")
        self.assertEqual(text, json.dumps(data, sort_keys=True, indent=2) + "\n")

    def test_json_independent_of_testcase_order_within_run(self) -> None:
        shuffled = analyze_runs([
            [r("beta.new", "passed"), r("alpha.bad", "failed"), r("zeta.flaky", "passed")],
            [r("alpha.bad", "failed"), r("zeta.flaky", "failed"), r("beta.new", "failed")],
            [r("zeta.flaky", "passed"), r("beta.new", "failed"), r("alpha.bad", "failed")],
            [r("beta.new", "failed"), r("zeta.flaky", "failed"), r("alpha.bad", "failed")],
        ])
        self.assertEqual(render_json(self.report), render_json(shuffled))

    def test_markdown_table_in_rank_order(self) -> None:
        lines = render_markdown(self.report).splitlines()
        table = [line for line in lines if line.startswith("| ") and line[2].isdigit()]
        self.assertEqual(len(table), 3)
        self.assertIn("| 1 | zeta.flaky | flaky |", table[0])
        self.assertIn("| 2 | beta.new | newly_regressed |", table[1])
        self.assertIn("| 3 | alpha.bad | stable_fail |", table[2])

    def test_markdown_escapes_pipes_in_identifiers(self) -> None:
        report = analyze_runs([[r("a|b", "passed")]])
        self.assertIn("a\\|b", render_markdown(report))

    def test_markdown_lists_skipped_only(self) -> None:
        report = analyze_runs([[r("gone", "skipped")]])
        text = render_markdown(report)
        self.assertIn("- gone", text)
        self.assertNotIn("| gone |", text)


if __name__ == "__main__":
    unittest.main()
