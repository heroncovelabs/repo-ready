import json
import unittest

from repo_ready.junit_flakiness_d27n2_144 import (
    FLAKY,
    NEWLY_REGRESSED,
    STABLE_FAIL,
    STABLE_PASS,
    JUnitParseError,
    TestCaseResult,
    UnsafeJUnitXMLError,
    analyze_runs,
    parse_junit_xml,
    to_json,
    to_markdown,
)

ENTITY_DOC = (
    '<?xml version="1.0"?>\n'
    '<!DOCTYPE testsuites [<!ENTITY x "boom">]>\n'
    "<testsuites><testsuite name=\"s\">"
    '<testcase classname="c" name="t" time="1">&x;</testcase>'
    "</testsuite></testsuites>"
)


def _case(name: str, status: str, duration: float = 1.0) -> TestCaseResult:
    return TestCaseResult(identifier=name, status=status, duration_s=duration)


def _run(*pairs):
    """Build one run from (name, status) or (name, status, duration) tuples."""
    return [_case(*pair) for pair in pairs]


def _by_id(report):
    return {test.identifier: test for test in report.tests}


class TestXmlParsing(unittest.TestCase):
    def test_parses_outcomes_in_document_order(self):
        xml = (
            "<testsuites><testsuite>"
            '<testcase classname="pkg.A" name="ok" time="0.5"/>'
            '<testcase classname="pkg.A" name="bad" time="2"><failure>x</failure></testcase>'
            '<testcase name="err" time="3"><error/></testcase>'
            '<testcase classname="pkg.B" name="skip"><skipped/></testcase>'
            "</testsuite></testsuites>"
        )
        cases = parse_junit_xml(xml)
        self.assertEqual(
            [(c.identifier, c.status, c.duration_s) for c in cases],
            [
                ("pkg.A.ok", "passed", 0.5),
                ("pkg.A.bad", "failed", 2.0),
                ("err", "failed", 3.0),
                ("pkg.B.skip", "skipped", 0.0),
            ],
        )

    def test_bare_testsuite_root_is_accepted(self):
        cases = parse_junit_xml('<testsuite><testcase name="t"/></testsuite>')
        self.assertEqual(cases, (TestCaseResult("t", "passed", 0.0),))

    def test_empty_suite_yields_no_cases(self):
        self.assertEqual(parse_junit_xml("<testsuites/>"), ())
        self.assertEqual(parse_junit_xml("<testsuites><testsuite/></testsuites>"), ())

    def test_wrong_root_is_rejected(self):
        with self.assertRaises(JUnitParseError):
            parse_junit_xml("<other/>")

    def test_malformed_xml_is_rejected(self):
        with self.assertRaises(JUnitParseError):
            parse_junit_xml("<testsuites><testsuite>")

    def test_negative_time_is_rejected(self):
        with self.assertRaises(JUnitParseError):
            parse_junit_xml('<testsuite><testcase name="t" time="-1"/></testsuite>')

    def test_non_numeric_time_is_rejected(self):
        with self.assertRaises(JUnitParseError):
            parse_junit_xml('<testsuite><testcase name="t" time="soon"/></testsuite>')

    def test_nameless_testcase_is_rejected(self):
        with self.assertRaises(JUnitParseError):
            parse_junit_xml('<testsuite><testcase classname="c"/></testsuite>')

    def test_rejects_doctype_with_entity_declaration_in_utf8(self):
        with self.assertRaises(UnsafeJUnitXMLError):
            parse_junit_xml(ENTITY_DOC.encode("utf-8"))

    def test_rejects_doctype_in_utf16_with_bom(self):
        with self.assertRaises(UnsafeJUnitXMLError):
            parse_junit_xml(ENTITY_DOC.encode("utf-16"))

    def test_rejects_doctype_in_utf16_without_bom(self):
        # The parser detects UTF-16 by itself from the byte pattern, so a
        # byte-level or UTF-8 text check would miss this encoding.
        with self.assertRaises(UnsafeJUnitXMLError):
            parse_junit_xml(ENTITY_DOC.encode("utf-16-le"))
        with self.assertRaises(UnsafeJUnitXMLError):
            parse_junit_xml(ENTITY_DOC.encode("utf-16-be"))

    def test_rejects_doctype_given_as_text(self):
        with self.assertRaises(UnsafeJUnitXMLError):
            parse_junit_xml(ENTITY_DOC)

    def test_rejects_doctype_without_entities(self):
        with self.assertRaises(UnsafeJUnitXMLError):
            parse_junit_xml("<!DOCTYPE testsuites><testsuites/>")

    def test_non_string_source_is_rejected(self):
        with self.assertRaises(TypeError):
            parse_junit_xml(None)

    def test_parse_error_does_not_echo_input(self):
        secret = "hunter2-secret"
        with self.assertRaises(JUnitParseError) as ctx:
            parse_junit_xml(f"<testsuite>{secret}")
        self.assertNotIn(secret, str(ctx.exception))


class TestMultiRunClassification(unittest.TestCase):
    def test_stable_pass_and_stable_fail(self):
        report = analyze_runs(
            [
                _run(("a", "passed"), ("b", "failed")),
                _run(("a", "passed"), ("b", "failed")),
            ]
        )
        tests = _by_id(report)
        self.assertEqual(tests["a"].classification, STABLE_PASS)
        self.assertEqual(tests["b"].classification, STABLE_FAIL)

    def test_pass_then_fail_is_newly_regressed(self):
        report = analyze_runs(
            [_run(("t", "passed")), _run(("t", "passed")), _run(("t", "failed"))]
        )
        self.assertEqual(_by_id(report)["t"].classification, NEWLY_REGRESSED)

    def test_sustained_failure_after_pass_stays_newly_regressed(self):
        report = analyze_runs(
            [_run(("t", "passed")), _run(("t", "failed")), _run(("t", "failed"))]
        )
        self.assertEqual(_by_id(report)["t"].classification, NEWLY_REGRESSED)

    def test_fail_then_pass_is_flaky(self):
        report = analyze_runs([_run(("t", "failed")), _run(("t", "passed"))])
        self.assertEqual(_by_id(report)["t"].classification, FLAKY)

    def test_pass_fail_pass_is_flaky_not_regressed(self):
        report = analyze_runs(
            [_run(("t", "passed")), _run(("t", "failed")), _run(("t", "passed"))]
        )
        self.assertEqual(_by_id(report)["t"].classification, FLAKY)

    def test_regression_that_recovers_then_fails_again_is_flaky(self):
        report = analyze_runs(
            [
                _run(("t", "passed")),
                _run(("t", "failed")),
                _run(("t", "passed")),
                _run(("t", "failed")),
            ]
        )
        self.assertEqual(_by_id(report)["t"].classification, FLAKY)

    def test_single_run_is_stable(self):
        report = analyze_runs([_run(("p", "passed"), ("f", "failed"))])
        tests = _by_id(report)
        self.assertEqual(tests["p"].classification, STABLE_PASS)
        self.assertEqual(tests["f"].classification, STABLE_FAIL)
        self.assertEqual(tests["p"].flip_rate, 0.0)

    def test_exact_pass_rate_and_flip_rate(self):
        report = analyze_runs(
            [
                _run(("t", "passed")),
                _run(("t", "failed")),
                _run(("t", "passed")),
            ]
        )
        test = _by_id(report)["t"]
        self.assertEqual((test.passed, test.failed, test.executed), (2, 1, 3))
        self.assertEqual(test.pass_rate, 2 / 3)
        self.assertEqual(test.flip_rate, 1.0)

    def test_p95_duration_is_nearest_rank(self):
        durations = [float(value) for value in range(1, 21)]  # 1..20
        runs = [_run(("t", "passed", value)) for value in durations]
        report = analyze_runs(runs)
        # ceil(0.95 * 20) = 19th smallest value.
        self.assertEqual(_by_id(report)["t"].p95_duration_s, 19.0)

    def test_run_count_includes_empty_runs(self):
        report = analyze_runs([[], _run(("t", "passed")), []])
        self.assertEqual(report.run_count, 3)
        self.assertEqual(len(report.tests), 1)

    def test_non_result_entries_are_rejected(self):
        with self.assertRaises(TypeError):
            analyze_runs([["not a result"]])


class TestSkippedAndEmpty(unittest.TestCase):
    def test_skipped_outcomes_do_not_count_as_passes_or_failures(self):
        report = analyze_runs(
            [
                _run(("t", "passed")),
                _run(("t", "skipped")),
                _run(("t", "passed")),
            ]
        )
        test = _by_id(report)["t"]
        self.assertEqual(test.classification, STABLE_PASS)
        self.assertEqual(test.executed, 2)
        self.assertEqual(test.skipped, 1)
        self.assertEqual(test.observations, 3)
        self.assertEqual(test.pass_rate, 1.0)

    def test_skip_between_pass_and_fail_still_newly_regressed(self):
        report = analyze_runs(
            [_run(("t", "passed")), _run(("t", "skipped")), _run(("t", "failed"))]
        )
        self.assertEqual(_by_id(report)["t"].classification, NEWLY_REGRESSED)

    def test_skipped_only_test_is_listed_not_classified(self):
        report = analyze_runs(
            [_run(("s", "skipped"), ("p", "passed")), _run(("s", "skipped"))]
        )
        self.assertEqual(report.skipped_only, ("s",))
        self.assertNotIn("s", _by_id(report))

    def test_skipped_run_does_not_change_flip_rate(self):
        report = analyze_runs(
            [_run(("t", "passed")), _run(("t", "skipped")), _run(("t", "passed"))]
        )
        self.assertEqual(_by_id(report)["t"].flip_rate, 0.0)

    def test_empty_runs_produce_empty_report(self):
        report = analyze_runs([])
        self.assertEqual(report.run_count, 0)
        self.assertEqual(report.tests, ())
        self.assertEqual(report.skipped_only, ())

    def test_empty_suite_contributes_no_tests(self):
        report = analyze_runs([parse_junit_xml("<testsuites/>")])
        self.assertEqual(report.run_count, 1)
        self.assertEqual(report.tests, ())
        self.assertEqual(report.skipped_only, ())


class TestRankingAndRendering(unittest.TestCase):
    def setUp(self):
        self.report = analyze_runs(
            [
                _run(("flaky_b", "passed"), ("flaky_a", "passed"), ("bad", "failed"),
                     ("good", "passed"), ("skip", "skipped")),
                _run(("flaky_b", "failed"), ("flaky_a", "failed"), ("bad", "failed"),
                     ("good", "passed"), ("skip", "skipped")),
                _run(("flaky_b", "passed"), ("flaky_a", "failed"), ("bad", "failed"),
                     ("good", "passed"), ("skip", "skipped")),
            ]
        )

    def test_ranked_by_flip_rate_then_failures_then_name(self):
        self.assertEqual(
            [test.identifier for test in self.report.tests],
            ["flaky_b", "flaky_a", "bad", "good"],
        )

    def test_json_is_deterministic_and_sorted(self):
        first = to_json(self.report)
        self.assertEqual(first, to_json(self.report))
        document = json.loads(first)
        self.assertEqual(list(document), sorted(document))
        self.assertEqual(document["run_count"], 3)
        self.assertEqual(document["skipped_only"], ["skip"])
        self.assertEqual(document["tests"][0]["identifier"], "flaky_b")
        self.assertEqual(document["tests"][0]["pass_rate"], 2 / 3)

    def test_markdown_table_is_ranked(self):
        text = to_markdown(self.report)
        rows = [line for line in text.splitlines() if line.startswith("| ")]
        # header, separator, then four tests
        self.assertEqual(len(rows), 2 + 4)
        self.assertIn("| 1 | flaky_b | flaky |", rows[2])
        self.assertIn("| 4 | good | stable_pass |", rows[5])
        self.assertIn("Skipped in every run: skip", text)

    def test_markdown_escapes_pipes_in_names(self):
        report = analyze_runs([_run(("a|b", "passed"))])
        self.assertIn("a\\|b", to_markdown(report))

    def test_empty_report_renders(self):
        report = analyze_runs([])
        self.assertIn("Runs analysed: 0", to_markdown(report))
        self.assertEqual(json.loads(to_json(report))["tests"], [])


if __name__ == "__main__":
    unittest.main()
