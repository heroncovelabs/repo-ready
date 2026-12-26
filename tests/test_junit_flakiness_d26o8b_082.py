import json
import textwrap
import unittest

from repo_ready.junit_flakiness_d26o8b_082 import (
    FLAKY,
    NEWLY_REGRESSED,
    STABLE_FAIL,
    STABLE_PASS,
    analyze_runs,
    parse_junit_cases,
    report_to_json,
    report_to_markdown,
)


def suite(*cases: str) -> str:
    body = "".join(cases)
    return f'<?xml version="1.0"?>\n<testsuites><testsuite name="s">{body}</testsuite></testsuites>'


def case(name: str, status: str = "pass", time: str = "1.0", classname: str = "m") -> str:
    inner = {
        "pass": "",
        "fail": '<failure message="boom">trace</failure>',
        "error": '<error message="x"/>',
        "skip": "<skipped/>",
    }[status]
    return f'<testcase classname="{classname}" name="{name}" time="{time}">{inner}</testcase>'


def classes(report):
    return {test.identifier: test.classification for test in report.tests}


class ParseJunitCasesTests(unittest.TestCase):
    def test_parses_statuses_and_durations_in_order(self):
        cases = parse_junit_cases(suite(case("a"), case("b", "fail", "2.5"), case("c", "skip")))
        self.assertEqual([c.identifier for c in cases], ["m.a", "m.b", "m.c"])
        self.assertEqual([c.status for c in cases], ["passed", "failed", "skipped"])
        self.assertEqual(cases[1].duration, 2.5)

    def test_error_element_counts_as_failure(self):
        cases = parse_junit_cases(suite(case("e", "error")))
        self.assertEqual(cases[0].status, "failed")

    def test_missing_or_blank_time_is_zero(self):
        xml = suite('<testcase name="t"/>', '<testcase name="u" time="  "/>')
        self.assertEqual([c.duration for c in parse_junit_cases(xml)], [0.0, 0.0])

    def test_namespaced_elements_are_recognised(self):
        xml = '<x:testsuites xmlns:x="urn:j"><x:testcase name="n" time="1"/></x:testsuites>'
        cases = parse_junit_cases(xml)
        self.assertEqual([c.identifier for c in cases], ["n"])

    def test_unnamed_case_uses_placeholder(self):
        cases = parse_junit_cases("<testsuites><testcase/></testsuites>")
        self.assertEqual(cases[0].identifier, "<unnamed>")

    def test_empty_and_blank_input_yield_no_cases(self):
        self.assertEqual(parse_junit_cases(""), ())
        self.assertEqual(parse_junit_cases("  \n"), ())
        self.assertEqual(parse_junit_cases("\ufeff<testsuites/>"), ())

    def test_empty_suite_has_no_cases(self):
        self.assertEqual(parse_junit_cases('<testsuites><testsuite name="x"/></testsuites>'), ())

    def test_rejects_non_string(self):
        with self.assertRaises(TypeError):
            parse_junit_cases(b"<testsuites/>")
        with self.assertRaises(TypeError):
            parse_junit_cases(None)

    def test_rejects_doctype_fail_closed(self):
        xml = '<?xml version="1.0"?><!DOCTYPE testsuites [<!ENTITY e "x">]><testsuites/>'
        with self.assertRaisesRegex(ValueError, "DOCTYPE or ENTITY"):
            parse_junit_cases(xml)

    def test_rejects_entity_declaration_and_lowercase_doctype(self):
        bomb = (
            '<!doctype testsuites [<!ENTITY a "aaaa"><!ENTITY b "&a;&a;">]>'
            "<testsuites><testcase name=\"&b;\"/></testsuites>"
        )
        with self.assertRaises(ValueError):
            parse_junit_cases(bomb)
        with self.assertRaises(ValueError):
            parse_junit_cases("<testsuites><!ENTITY x 'y'></testsuites>")

    def test_rejects_external_entity_reference(self):
        xml = (
            '<!DOCTYPE t [<!ENTITY xxe SYSTEM "file:///etc/passwd">]>'
            "<testsuites><testcase name=\"&xxe;\"/></testsuites>"
        )
        with self.assertRaisesRegex(ValueError, "not supported"):
            parse_junit_cases(xml)

    def test_rejects_malformed_xml_without_echoing_content(self):
        with self.assertRaisesRegex(ValueError, "malformed JUnit XML at line 1"):
            parse_junit_cases("<testsuites><testcase name='SECRET'></testsuites>")

    def test_rejects_invalid_time_attribute(self):
        for bad in ("abc", "-1", "nan", "inf"):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(ValueError, "invalid testcase time"):
                    parse_junit_cases(suite(case("t", time=bad)))


class AnalyzeRunsTests(unittest.TestCase):
    def test_classifies_stable_and_transitions(self):
        runs = [
            suite(case("always_pass"), case("always_fail", "fail"), case("flip"), case("reg"), case("fixed", "fail")),
            suite(case("always_pass"), case("always_fail", "fail"), case("flip", "fail"), case("reg"), case("fixed")),
            suite(case("always_pass"), case("always_fail", "fail"), case("flip"), case("reg", "fail"), case("fixed")),
            suite(case("always_pass"), case("always_fail", "fail"), case("flip", "fail"), case("reg", "fail"), case("fixed")),
        ]
        report = analyze_runs(runs)
        self.assertEqual(report.runs, 4)
        self.assertEqual(
            classes(report),
            {
                "m.always_pass": STABLE_PASS,
                "m.always_fail": STABLE_FAIL,
                "m.flip": FLAKY,
                "m.reg": NEWLY_REGRESSED,
                "m.fixed": FLAKY,
            },
        )

    def test_pass_then_persistent_failure_is_newly_regressed(self):
        runs = [suite(case("t")), suite(case("t")), suite(case("t", "fail")), suite(case("t", "fail"))]
        (test,) = analyze_runs(runs).tests
        self.assertEqual(test.classification, NEWLY_REGRESSED)
        self.assertEqual((test.executed, test.passed, test.failed), (4, 2, 2))
        self.assertEqual(test.pass_rate, 0.5)
        self.assertEqual(test.flakiness, 0.3333)

    def test_recovery_after_failure_is_flaky_not_regression(self):
        runs = [suite(case("t", "fail")), suite(case("t"))]
        (test,) = analyze_runs(runs).tests
        self.assertEqual(test.classification, FLAKY)

    def test_fail_pass_fail_pass_is_flaky_with_full_flip_rate(self):
        runs = [suite(case("t", s)) for s in ("pass", "fail", "pass", "fail")]
        (test,) = analyze_runs(runs).tests
        self.assertEqual(test.classification, FLAKY)
        self.assertEqual(test.flakiness, 1.0)
        self.assertEqual(test.pass_rate, 0.5)

    def test_single_run_is_stable_and_has_zero_flakiness(self):
        (test,) = analyze_runs([suite(case("t", "fail"))]).tests
        self.assertEqual(test.classification, STABLE_FAIL)
        self.assertEqual(test.flakiness, 0.0)
        self.assertEqual(test.pass_rate, 0.0)

    def test_skipped_runs_are_excluded_from_rate_and_classification(self):
        runs = [suite(case("t")), suite(case("t", "skip")), suite(case("t"))]
        (test,) = analyze_runs(runs).tests
        self.assertEqual(test.classification, STABLE_PASS)
        self.assertEqual((test.executed, test.passed, test.skipped), (2, 2, 1))
        self.assertEqual(test.pass_rate, 1.0)

    def test_skipped_only_tests_are_listed_separately(self):
        runs = [suite(case("b", "skip"), case("a", "skip")), suite(case("b", "skip"), case("a", "skip"))]
        report = analyze_runs(runs)
        self.assertEqual(report.tests, ())
        self.assertEqual(report.skipped_only, ("m.a", "m.b"))

    def test_duration_p95_uses_nearest_rank(self):
        durations = [str(i) for i in range(1, 21)]
        runs = [suite(case("t", time=d)) for d in durations]
        (test,) = analyze_runs(runs).tests
        self.assertEqual(test.duration_p95, 19.0)

    def test_duration_p95_small_and_unsorted(self):
        runs = [suite(case("t", time="0.5")), suite(case("t", time="0.1")), suite(case("t", time="0.3"))]
        (test,) = analyze_runs(runs).tests
        self.assertEqual(test.duration_p95, 0.5)

    def test_duration_p95_ignores_skipped_runs(self):
        runs = [suite(case("t", time="9", classname="m")), suite(case("t", "skip", time="100"))]
        (test,) = analyze_runs(runs).tests
        self.assertEqual(test.duration_p95, 9.0)

    def test_empty_suites_and_no_runs(self):
        report = analyze_runs([suite(), "<testsuites/>", ""])
        self.assertEqual((report.runs, report.tests, report.skipped_only), (3, (), ()))
        empty = analyze_runs([])
        self.assertEqual((empty.runs, empty.tests), (0, ()))

    def test_ranking_by_flakiness_then_failures_then_name(self):
        runs = [
            suite(case("z_flip"), case("a_fail", "fail"), case("b_fail", "fail"), case("c_ok")),
            suite(case("z_flip", "fail"), case("a_fail", "fail"), case("b_fail", "fail"), case("c_ok")),
        ]
        report = analyze_runs(runs)
        self.assertEqual(
            [t.identifier for t in report.tests],
            ["m.z_flip", "m.a_fail", "m.b_fail", "m.c_ok"],
        )

    def test_failed_run_is_error_for_whole_analysis(self):
        with self.assertRaises(ValueError):
            analyze_runs([suite(case("t")), "<!DOCTYPE x>"])


class RenderTests(unittest.TestCase):
    def setUp(self):
        self.report = analyze_runs(
            [
                suite(case("ok"), case("flip"), case("skip_me", "skip"), case("bad", "fail")),
                suite(case("ok"), case("flip", "fail"), case("skip_me", "skip"), case("bad", "fail")),
            ]
        )

    def test_json_is_deterministic_and_sorted(self):
        text = report_to_json(self.report)
        self.assertEqual(text, report_to_json(self.report))
        self.assertEqual(text, report_to_json(analyze_runs(
            [suite(case("ok"), case("flip"), case("skip_me", "skip"), case("bad", "fail")),
             suite(case("ok"), case("flip", "fail"), case("skip_me", "skip"), case("bad", "fail"))]
        )))
        payload = json.loads(text)
        self.assertEqual(list(payload), ["runs", "skipped_only", "tests"])
        self.assertEqual(payload["skipped_only"], ["m.skip_me"])
        self.assertEqual(payload["tests"][0]["identifier"], "m.flip")
        self.assertEqual(list(payload["tests"][0]), sorted(payload["tests"][0]))

    def test_markdown_table_is_ranked(self):
        text = report_to_markdown(self.report)
        rows = [line for line in text.splitlines() if line.startswith("| ") and line[2:3].isdigit()]
        self.assertEqual(len(rows), 3)
        self.assertIn("| 1 | m.flip | newly_regressed | 2 | 1 | 0.5000 | 1.0000 | 1.000 |", rows[0])
        self.assertIn("m.bad", rows[1] + rows[2])
        self.assertIn("Skipped in every run:", text)
        self.assertIn("- m.skip_me", text)

    def test_markdown_escapes_pipes_and_newlines(self):
        report = analyze_runs([suite(case("a|b", "fail"))])
        text = report_to_markdown(report)
        self.assertIn("m.a\\|b", text)

    def test_empty_report_renders(self):
        text = report_to_markdown(analyze_runs([]))
        self.assertIn("Runs analysed: 0", text)
        self.assertNotIn("Skipped in every run", text)
        self.assertEqual(json.loads(report_to_json(analyze_runs([])))["tests"], [])


if __name__ == "__main__":
    unittest.main()
