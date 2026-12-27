import json
import unittest

from repo_ready.junit_flakiness_d27o9b_194 import (
    FLAKY,
    NEWLY_REGRESSED,
    STABLE_FAIL,
    STABLE_PASS,
    JUnitXMLError,
    analyze_runs,
    parse_junit_xml,
    to_json,
    to_markdown,
)

PASS = ""
FAIL = "<failure message='boom'/>"
SKIP = "<skipped/>"


def case(name, outcome="", time="1.0", classname="pkg.Mod"):
    return f'<testcase classname="{classname}" name="{name}" time="{time}">{outcome}</testcase>'


def suite(*cases):
    return f"<testsuites><testsuite name='s'>{''.join(cases)}</testsuite></testsuites>"


DOCTYPE_DOC = '<?xml version="1.0"?><!DOCTYPE t [<!ENTITY a "x">]><testsuite/>'


class TestEntityRejection(unittest.TestCase):
    def test_doctype_utf8_bytes_rejected(self):
        with self.assertRaises(JUnitXMLError):
            parse_junit_xml(DOCTYPE_DOC.encode("utf-8"))

    def test_doctype_utf16_with_bom_rejected(self):
        with self.assertRaises(JUnitXMLError):
            parse_junit_xml(DOCTYPE_DOC.encode("utf-16"))

    def test_doctype_utf16_without_bom_rejected(self):
        # Expat detects UTF-16 from the byte pattern alone; no BOM is present.
        payload = DOCTYPE_DOC.encode("utf-16-le")
        self.assertFalse(payload.startswith(b"\xff\xfe"))
        with self.assertRaises(JUnitXMLError):
            parse_junit_xml(payload)

    def test_doctype_utf16_big_endian_without_bom_rejected(self):
        with self.assertRaises(JUnitXMLError):
            parse_junit_xml(DOCTYPE_DOC.encode("utf-16-be"))

    def test_doctype_as_text_rejected(self):
        with self.assertRaises(JUnitXMLError):
            parse_junit_xml(DOCTYPE_DOC)

    def test_doctype_as_text_with_utf16_declaration_rejected(self):
        text = '<?xml version="1.0" encoding="UTF-16"?><!DOCTYPE t [<!ENTITY a "x">]><testsuite/>'
        with self.assertRaises(JUnitXMLError):
            parse_junit_xml(text)

    def test_doctype_without_entities_rejected(self):
        with self.assertRaises(JUnitXMLError):
            parse_junit_xml("<!DOCTYPE testsuite><testsuite/>")

    def test_entity_expansion_bomb_rejected(self):
        text = (
            '<!DOCTYPE t [<!ENTITY a "aaaa"><!ENTITY b "&a;&a;&a;&a;">]>'
            "<testsuite><testcase name='&b;'/></testsuite>"
        )
        with self.assertRaises(JUnitXMLError):
            parse_junit_xml(text.encode("utf-8"))

    def test_undefined_entity_reference_rejected(self):
        with self.assertRaises(JUnitXMLError):
            parse_junit_xml("<testsuite><testcase name='&xxe;'/></testsuite>")

    def test_analyze_runs_rejects_doctype_in_any_run(self):
        with self.assertRaises(JUnitXMLError):
            analyze_runs([suite(case("a", PASS)), DOCTYPE_DOC.encode("utf-16")])

    def test_malformed_xml_rejected(self):
        with self.assertRaises(JUnitXMLError):
            parse_junit_xml("<testsuite><testcase></testsuite>")

    def test_unexpected_root_rejected(self):
        with self.assertRaises(JUnitXMLError):
            parse_junit_xml("<root/>")

    def test_invalid_time_rejected(self):
        for bad in ("-1", "nan", "inf", "soon"):
            with self.subTest(time=bad):
                with self.assertRaises(JUnitXMLError):
                    parse_junit_xml(suite(case("a", PASS, time=bad)))


class TestParsing(unittest.TestCase):
    def test_outcome_mapping(self):
        outcomes = parse_junit_xml(suite(case("p"), case("f", FAIL), case("e", "<error/>"), case("s", SKIP)))
        self.assertEqual([o.status for o in outcomes], ["passed", "failed", "failed", "skipped"])

    def test_missing_time_counts_as_zero(self):
        xml = "<testsuite><testcase classname='c' name='n'/></testsuite>"
        self.assertEqual(parse_junit_xml(xml)[0].duration_s, 0.0)

    def test_empty_suite_yields_no_outcomes(self):
        self.assertEqual(parse_junit_xml("<testsuites><testsuite name='e'/></testsuites>"), [])
        self.assertEqual(parse_junit_xml("<testsuite/>"), [])


class TestMultiRunTransitions(unittest.TestCase):
    def test_stable_pass(self):
        report = analyze_runs([suite(case("t", PASS)), suite(case("t", PASS)), suite(case("t", PASS))])
        test = report.tests[0]
        self.assertEqual(test.classification, STABLE_PASS)
        self.assertEqual((test.passed, test.failed, test.pass_rate, test.flip_count), (3, 0, 1.0, 0))

    def test_stable_fail(self):
        report = analyze_runs([suite(case("t", FAIL)), suite(case("t", FAIL))])
        self.assertEqual(report.tests[0].classification, STABLE_FAIL)
        self.assertEqual(report.tests[0].pass_rate, 0.0)

    def test_flaky_alternating(self):
        report = analyze_runs([suite(case("t", PASS)), suite(case("t", FAIL)), suite(case("t", PASS))])
        test = report.tests[0]
        self.assertEqual(test.classification, FLAKY)
        self.assertEqual(test.flip_count, 2)
        self.assertEqual(test.flakiness, 1.0)

    def test_newly_regressed_pass_then_persistent_fail(self):
        report = analyze_runs([suite(case("t", PASS)), suite(case("t", PASS)), suite(case("t", FAIL)), suite(case("t", FAIL))])
        self.assertEqual(report.tests[0].classification, NEWLY_REGRESSED)

    def test_regression_followed_by_recovery_is_flaky_not_newly_regressed(self):
        report = analyze_runs([suite(case("t", PASS)), suite(case("t", FAIL)), suite(case("t", PASS))])
        self.assertEqual(report.tests[0].classification, FLAKY)

    def test_fail_then_pass_is_flaky_not_stable(self):
        report = analyze_runs([suite(case("t", FAIL)), suite(case("t", PASS))])
        self.assertEqual(report.tests[0].classification, FLAKY)

    def test_newly_regressed_requires_a_prior_pass(self):
        report = analyze_runs([suite(case("t", FAIL)), suite(case("t", FAIL))])
        self.assertNotEqual(report.tests[0].classification, NEWLY_REGRESSED)

    def test_single_run_is_stable_not_flaky(self):
        report = analyze_runs([suite(case("t", FAIL))])
        self.assertEqual(report.tests[0].classification, STABLE_FAIL)
        self.assertEqual(report.tests[0].flakiness, 0.0)

    def test_test_absent_from_some_runs_uses_only_its_runs(self):
        report = analyze_runs([suite(case("t", PASS)), suite(case("other")), suite(case("t", PASS))])
        test = next(t for t in report.tests if t.identifier == "pkg.Mod::t")
        self.assertEqual(test.runs, 2)
        self.assertEqual(test.classification, STABLE_PASS)

    def test_run_order_matters(self):
        forward = analyze_runs([suite(case("t", PASS)), suite(case("t", PASS)), suite(case("t", FAIL))])
        self.assertEqual(forward.tests[0].classification, NEWLY_REGRESSED)
        backward = analyze_runs([suite(case("t", FAIL)), suite(case("t", PASS)), suite(case("t", PASS))])
        self.assertEqual(backward.tests[0].classification, FLAKY)


class TestSkipped(unittest.TestCase):
    def test_skipped_excluded_from_pass_rate(self):
        report = analyze_runs([suite(case("t", PASS)), suite(case("t", SKIP)), suite(case("t", PASS)), suite(case("t", FAIL))])
        test = report.tests[0]
        self.assertEqual((test.executed, test.skipped), (3, 1))
        self.assertAlmostEqual(test.pass_rate, round(2 / 3, 6))

    def test_skipped_does_not_break_transition_sequence(self):
        report = analyze_runs([suite(case("t", PASS)), suite(case("t", SKIP)), suite(case("t", FAIL))])
        self.assertEqual(report.tests[0].classification, NEWLY_REGRESSED)

    def test_skipped_only_test_is_not_classified(self):
        report = analyze_runs([suite(case("t", SKIP)), suite(case("t", SKIP))])
        self.assertEqual(report.tests, ())
        self.assertEqual(report.skipped_only_tests, 1)

    def test_skipped_duration_ignored(self):
        report = analyze_runs([suite(case("t", PASS, time="2.0")), suite(case("t", SKIP, time="50.0"))])
        self.assertEqual(report.tests[0].duration_p95_s, 2.0)

    def test_duplicate_testcase_in_one_run_fails_if_any_failed(self):
        report = analyze_runs([suite(case("t", PASS), case("t", FAIL))])
        self.assertEqual(report.tests[0].classification, STABLE_FAIL)


class TestEmptyInputs(unittest.TestCase):
    def test_empty_suite_produces_no_tests(self):
        report = analyze_runs([suite(), "<testsuites/>"])
        self.assertEqual(report.tests, ())
        self.assertEqual(report.runs, 2)

    def test_no_runs(self):
        report = analyze_runs([])
        self.assertEqual((report.runs, report.tests, report.skipped_only_tests), (0, (), 0))


class TestStatisticsAndOutput(unittest.TestCase):
    def test_p95_nearest_rank(self):
        runs = [suite(case("t", PASS, time=str(i))) for i in range(1, 21)]
        self.assertEqual(analyze_runs(runs).tests[0].duration_p95_s, 19.0)

    def test_p95_single_sample(self):
        self.assertEqual(analyze_runs([suite(case("t", PASS, time="3.5"))]).tests[0].duration_p95_s, 3.5)

    def test_ranking_by_flakiness_then_failures_then_identifier(self):
        runs = [
            suite(case("zeta", PASS), case("alpha", PASS), case("beta", FAIL)),
            suite(case("zeta", FAIL), case("alpha", PASS), case("beta", FAIL)),
        ]
        ids = [t.identifier for t in analyze_runs(runs).tests]
        # zeta is flakiest; beta (2 failures) outranks alpha (0 failures) at equal flakiness.
        self.assertEqual(ids, ["pkg.Mod::zeta", "pkg.Mod::beta", "pkg.Mod::alpha"])

    def test_json_is_deterministic_and_sorted(self):
        runs = [suite(case("b", PASS), case("a", FAIL)), suite(case("b", FAIL), case("a", FAIL))]
        first = to_json(analyze_runs(runs))
        second = to_json(analyze_runs(list(runs)))
        self.assertEqual(first, second)
        data = json.loads(first)
        self.assertEqual(data["counts"]["stable_fail"], 1)
        self.assertEqual(list(data), sorted(data))

    def test_markdown_table_ranked_and_escaped(self):
        runs = [suite(case("a|b", PASS)), suite(case("a|b", FAIL))]
        md = to_markdown(analyze_runs(runs))
        self.assertIn("| 1 | pkg.Mod::a\\|b | newly_regressed | 0.500000 | 1.000000 | 1 | 2 | 1.000000 |", md)
        self.assertIn("Runs analyzed: 2", md)

    def test_markdown_deterministic(self):
        runs = [suite(case("t", PASS)), suite(case("t", FAIL))]
        self.assertEqual(to_markdown(analyze_runs(runs)), to_markdown(analyze_runs(runs)))


if __name__ == "__main__":
    unittest.main()
