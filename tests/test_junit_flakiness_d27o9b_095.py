import json
import unittest

from repo_ready.junit_flakiness_d27o9b_095 import (
    FLAKY,
    NEWLY_REGRESSED,
    STABLE_FAIL,
    STABLE_PASS,
    analyze_runs,
    parse_junit_outcomes,
    to_json,
    to_markdown,
)

_XML_HEAD = '<?xml version="1.0" encoding="UTF-8"?>'


def case(name, status="pass", time=0.5, classname="mod"):
    body = {
        "pass": "",
        "fail": '<failure message="boom">trace</failure>',
        "error": '<error message="oops">trace</error>',
        "skip": "<skipped/>",
    }[status]
    return (
        f'<testcase classname="{classname}" name="{name}" time="{time}">'
        f"{body}</testcase>"
    )


def suite(*cases):
    return f'{_XML_HEAD}<testsuites><testsuite name="s">{"".join(cases)}</testsuite></testsuites>'


def run_with(**statuses):
    """One run: keyword name -> status string (or (status, time) tuple)."""
    cases = []
    for name, value in statuses.items():
        if isinstance(value, tuple):
            cases.append(case(name, value[0], value[1]))
        else:
            cases.append(case(name, value))
    return suite(*cases)


def by_id(report):
    return {t.identifier: t for t in report.tests}


_XML_HEAD_UTF16 = '<?xml version="1.0" encoding="UTF-16"?>'

ENTITY_DOC = (
    '<!DOCTYPE r [<!ENTITY e "boom">]>'
    '<testsuites><testsuite name="s">'
    '<testcase classname="m" name="t" time="1">&e;</testcase>'
    "</testsuite></testsuites>"
)


class TestEntityRejection(unittest.TestCase):
    def test_doctype_with_entity_rejected_as_text(self):
        with self.assertRaises(ValueError):
            parse_junit_outcomes(_XML_HEAD + ENTITY_DOC)

    def test_doctype_with_entity_rejected_as_utf8_bytes(self):
        with self.assertRaises(ValueError):
            parse_junit_outcomes((_XML_HEAD + ENTITY_DOC).encode("utf-8"))

    def test_doctype_utf16_with_bom_rejected(self):
        data = (_XML_HEAD_UTF16 + ENTITY_DOC).encode("utf-16")
        with self.assertRaises(ValueError):
            parse_junit_outcomes(data)

    def test_doctype_utf16_le_without_bom_rejected(self):
        data = (_XML_HEAD_UTF16 + ENTITY_DOC).encode("utf-16-le")
        with self.assertRaises(ValueError):
            parse_junit_outcomes(data)

    def test_doctype_utf16_be_without_bom_rejected(self):
        data = (_XML_HEAD_UTF16 + ENTITY_DOC).encode("utf-16-be")
        with self.assertRaises(ValueError):
            parse_junit_outcomes(data)

    def test_doctype_utf16_declared_text_rejected(self):
        text = '<?xml version="1.0" encoding="UTF-16"?>' + ENTITY_DOC
        with self.assertRaises(ValueError):
            parse_junit_outcomes(text)

    def test_doctype_after_comment_rejected(self):
        with self.assertRaises(ValueError):
            parse_junit_outcomes(f"<!-- c -->{ENTITY_DOC}")

    def test_doctype_without_entities_still_refused(self):
        doc = '<!DOCTYPE testsuites><testsuites><testsuite name="s"/></testsuites>'
        with self.assertRaises(ValueError):
            parse_junit_outcomes(doc)

    def test_entity_refusal_reaches_analyze_runs(self):
        with self.assertRaises(ValueError):
            analyze_runs([run_with(a="pass"), ENTITY_DOC])

    def test_undefined_entity_reference_fails_closed(self):
        with self.assertRaises(ValueError):
            parse_junit_outcomes(suite(case("a", "fail")).replace("trace", "&nope;"))

    def test_plain_report_still_accepted(self):
        outcomes = parse_junit_outcomes(suite(case("a"), case("b", "fail")))
        self.assertEqual([o.status for o in outcomes], ["passed", "failed"])

    def test_non_string_input_raises_type_error(self):
        with self.assertRaises(TypeError):
            parse_junit_outcomes(None)
        with self.assertRaises(TypeError):
            analyze_runs("not-a-sequence-of-runs")


class TestMultiRunClassification(unittest.TestCase):
    def test_stable_pass(self):
        report = analyze_runs([run_with(a="pass"), run_with(a="pass")])
        self.assertEqual(by_id(report)["mod.a"].classification, STABLE_PASS)

    def test_stable_fail(self):
        report = analyze_runs([run_with(a="fail"), run_with(a="fail")])
        self.assertEqual(by_id(report)["mod.a"].classification, STABLE_FAIL)

    def test_alternating_outcomes_are_flaky(self):
        runs = [run_with(a="pass"), run_with(a="fail"), run_with(a="pass"), run_with(a="fail")]
        test = by_id(analyze_runs(runs))["mod.a"]
        self.assertEqual(test.classification, FLAKY)
        self.assertEqual(test.flip_rate, 1.0)

    def test_single_pass_to_fail_transition_is_newly_regressed(self):
        runs = [run_with(a="pass"), run_with(a="pass"), run_with(a="fail")]
        self.assertEqual(by_id(analyze_runs(runs))["mod.a"].classification, NEWLY_REGRESSED)

    def test_persistent_regression_after_transition_stays_newly_regressed(self):
        runs = [run_with(a="pass"), run_with(a="fail"), run_with(a="fail")]
        self.assertEqual(by_id(analyze_runs(runs))["mod.a"].classification, NEWLY_REGRESSED)

    def test_regression_after_earlier_flip_is_flaky_not_newly_regressed(self):
        runs = [run_with(a="pass"), run_with(a="fail"), run_with(a="pass"), run_with(a="fail")]
        self.assertNotEqual(by_id(analyze_runs(runs))["mod.a"].classification, NEWLY_REGRESSED)

    def test_recovery_after_failure_is_flaky(self):
        runs = [run_with(a="fail"), run_with(a="pass")]
        self.assertEqual(by_id(analyze_runs(runs))["mod.a"].classification, FLAKY)

    def test_ordering_of_runs_matters(self):
        forward = analyze_runs([run_with(a="pass"), run_with(a="pass"), run_with(a="fail")])
        reverse = analyze_runs([run_with(a="fail"), run_with(a="pass"), run_with(a="pass")])
        self.assertEqual(by_id(forward)["mod.a"].classification, NEWLY_REGRESSED)
        self.assertEqual(by_id(reverse)["mod.a"].classification, FLAKY)

    def test_exact_pass_rate_is_computed_from_counts(self):
        runs = [run_with(a="pass"), run_with(a="fail"), run_with(a="pass")]
        test = by_id(analyze_runs(runs))["mod.a"]
        self.assertEqual((test.passed, test.failed, test.executed), (2, 1, 3))
        self.assertEqual(test.pass_rate, 2 / 3)

    def test_pass_rate_one_quarter(self):
        runs = [run_with(a="pass"), run_with(a="fail"), run_with(a="fail"), run_with(a="fail")]
        self.assertEqual(by_id(analyze_runs(runs))["mod.a"].pass_rate, 0.25)

    def test_p95_duration_interpolates(self):
        runs = [run_with(a=("pass", 1)), run_with(a=("pass", 2)),
                run_with(a=("pass", 3)), run_with(a=("pass", 10))]
        test = by_id(analyze_runs(runs))["mod.a"]
        self.assertAlmostEqual(test.p95_duration_s, 8.95)

    def test_p95_is_none_without_valid_durations(self):
        xml = suite('<testcase classname="mod" name="a" time="nan"/>')
        self.assertIsNone(by_id(analyze_runs([xml]))["mod.a"].p95_duration_s)

    def test_duplicate_case_in_one_run_fails_if_any_instance_fails(self):
        xml = suite(case("a", "pass"), case("a", "fail"))
        self.assertEqual(by_id(analyze_runs([xml]))["mod.a"].classification, STABLE_FAIL)

    def test_classification_is_independent_of_test_order_in_run(self):
        one = analyze_runs([run_with(a="pass", b="fail"), run_with(a="pass", b="pass")])
        two = analyze_runs([run_with(b="fail", a="pass"), run_with(b="pass", a="pass")])
        self.assertEqual(to_json(one), to_json(two))


class TestSkippedTests(unittest.TestCase):
    def test_skipped_runs_do_not_count_toward_pass_rate(self):
        runs = [run_with(a="pass"), run_with(a="skip"), run_with(a="pass")]
        test = by_id(analyze_runs(runs))["mod.a"]
        self.assertEqual((test.executed, test.skipped), (2, 1))
        self.assertEqual(test.pass_rate, 1.0)
        self.assertEqual(test.classification, STABLE_PASS)

    def test_only_skipped_test_is_unclassified(self):
        report = analyze_runs([run_with(a="skip"), run_with(a="skip")])
        self.assertEqual(report.tests, ())
        self.assertEqual(report.unclassified, ("mod.a",))

    def test_absent_test_is_not_classified(self):
        report = analyze_runs([run_with(a="pass"), run_with(b="fail")])
        self.assertEqual(by_id(report)["mod.a"].executed, 1)
        self.assertEqual(by_id(report)["mod.b"].executed, 1)
        self.assertEqual(report.unclassified, ())

    def test_skipped_in_one_run_and_failed_in_other_counts_as_failed(self):
        xml = suite(case("a", "skip"), case("a", "fail"))
        test = by_id(analyze_runs([xml]))["mod.a"]
        self.assertEqual(test.classification, STABLE_FAIL)
        self.assertEqual(test.skipped, 0)

    def test_skip_then_pass_then_fail_is_newly_regressed(self):
        runs = [run_with(a="skip"), run_with(a="pass"), run_with(a="fail")]
        self.assertEqual(by_id(analyze_runs(runs))["mod.a"].classification, NEWLY_REGRESSED)


class TestEmptySuites(unittest.TestCase):
    def test_empty_string_is_empty_suite(self):
        self.assertEqual(parse_junit_outcomes(""), ())
        self.assertEqual(parse_junit_outcomes("  \n "), ())

    def test_suite_without_testcases(self):
        self.assertEqual(parse_junit_outcomes('<testsuites><testsuite name="s"/></testsuites>'), ())

    def test_all_empty_runs_produce_empty_report(self):
        report = analyze_runs(["", '<testsuites/>'])
        self.assertEqual(report.run_count, 2)
        self.assertEqual(report.tests, ())
        self.assertEqual(report.unclassified, ())
        self.assertEqual(report.counts(), {STABLE_PASS: 0, STABLE_FAIL: 0, FLAKY: 0, NEWLY_REGRESSED: 0})

    def test_no_runs_at_all(self):
        report = analyze_runs([])
        self.assertEqual((report.run_count, report.tests), (0, ()))

    def test_empty_run_does_not_reset_history(self):
        report = analyze_runs([run_with(a="pass"), "", run_with(a="fail")])
        self.assertEqual(by_id(report)["mod.a"].classification, NEWLY_REGRESSED)
        self.assertEqual(report.run_count, 3)


class TestOutputs(unittest.TestCase):
    def setUp(self):
        self.runs = [
            run_with(stable="pass", broken="fail", flip=("pass", 2), reg="pass"),
            run_with(stable="pass", broken="fail", flip=("fail", 4), reg="pass"),
            run_with(stable="pass", broken="fail", flip=("pass", 6), reg="fail"),
            run_with(stable="pass", broken="fail", flip=("fail", 8), reg="fail"),
        ]
        self.report = analyze_runs(self.runs)

    def test_ranking_by_flip_rate_then_failures(self):
        order = [t.identifier for t in self.report.tests]
        self.assertEqual(order, ["mod.flip", "mod.reg", "mod.broken", "mod.stable"])
        self.assertEqual([t.rank for t in self.report.tests], [1, 2, 3, 4])

    def test_json_is_sorted_and_deterministic(self):
        text = to_json(self.report)
        self.assertEqual(text, to_json(analyze_runs(self.runs)))
        payload = json.loads(text)
        self.assertEqual(list(payload), sorted(payload))
        self.assertEqual(payload["counts"][FLAKY], 1)
        self.assertEqual(payload["counts"][NEWLY_REGRESSED], 1)
        self.assertEqual(payload["tests"][0]["identifier"], "mod.flip")
        self.assertEqual(payload["tests"][0]["classification"], FLAKY)

    def test_json_contains_exact_pass_rate_and_p95(self):
        payload = json.loads(to_json(self.report))
        flip = payload["tests"][0]
        self.assertEqual(flip["pass_rate"], 0.5)
        self.assertAlmostEqual(flip["p95_duration_s"], 7.7)

    def test_markdown_table_rows_follow_ranking(self):
        text = to_markdown(self.report)
        self.assertEqual(text, to_markdown(analyze_runs(self.runs)))
        rows = [line for line in text.splitlines() if line.startswith("| ") and "mod." in line]
        self.assertEqual(len(rows), 4)
        self.assertIn("mod.flip", rows[0])
        self.assertIn("mod.stable", rows[-1])
        self.assertIn("50.00%", rows[0])

    def test_markdown_lists_unclassified_tests(self):
        report = analyze_runs([run_with(a="pass", ghost="skip")])
        self.assertIn("ghost", to_markdown(report))

    def test_markdown_escapes_pipes_in_names(self):
        xml = suite('<testcase classname="x" name="a|b" time="1"/>')
        self.assertIn("x.a\\|b", to_markdown(analyze_runs([xml])))


if __name__ == "__main__":
    unittest.main()
