import json
import unittest

from repo_ready.junit_flakiness_m23_a01 import (
    FLAKY,
    NEWLY_REGRESSED,
    STABLE_FAIL,
    STABLE_PASS,
    analyze_runs,
    parse_junit_cases,
    to_json,
    to_markdown,
)


def _suite(*cases: str) -> str:
    return "<testsuites><testsuite name='s'>" + "".join(cases) + "</testsuite></testsuites>"


def _ok(name: str, time: str = "1.0") -> str:
    return f"<testcase classname='m' name='{name}' time='{time}'/>"


def _fail(name: str, time: str = "1.0") -> str:
    return f"<testcase classname='m' name='{name}' time='{time}'><failure message='x'>boom</failure></testcase>"


def _skip(name: str) -> str:
    return f"<testcase classname='m' name='{name}'><skipped/></testcase>"


def _by_id(report):
    return {test.identifier: test for test in report.tests}


class ParseJUnitCasesTests(unittest.TestCase):
    def test_parses_statuses_and_durations(self):
        cases = parse_junit_cases(_suite(_ok("a", "0.5"), _fail("b", "2"), _skip("c")))
        self.assertEqual(
            [(c.identifier, c.status, c.duration) for c in cases],
            [("m.a", "passed", 0.5), ("m.b", "failed", 2.0), ("m.c", "skipped", 0.0)],
        )

    def test_error_child_counts_as_failed_and_namespaces_ignored(self):
        xml = (
            "<ns:testsuites xmlns:ns='urn:x'><ns:testcase name='e'>"
            "<ns:error type='E'/></ns:testcase></ns:testsuites>"
        )
        cases = parse_junit_cases(xml)
        self.assertEqual([(c.identifier, c.status) for c in cases], [("e", "failed")])

    def test_unnamed_testcase(self):
        cases = parse_junit_cases("<testsuite><testcase/></testsuite>")
        self.assertEqual(cases[0].identifier, "<unnamed>")

    def test_empty_and_whitespace_input(self):
        self.assertEqual(parse_junit_cases(""), ())
        self.assertEqual(parse_junit_cases(" \n\t"), ())
        self.assertEqual(parse_junit_cases("\ufeff   "), ())

    def test_empty_suite_has_no_cases(self):
        self.assertEqual(parse_junit_cases("<testsuites><testsuite name='e'/></testsuites>"), ())

    def test_missing_time_defaults_to_zero(self):
        cases = parse_junit_cases("<testsuite><testcase name='a'/></testsuite>")
        self.assertEqual(cases[0].duration, 0.0)

    def test_rejects_doctype(self):
        xml = "<!DOCTYPE testsuites><testsuites/>"
        with self.assertRaisesRegex(ValueError, "DOCTYPE or ENTITY"):
            parse_junit_cases(xml)

    def test_rejects_entity_declaration_fail_closed(self):
        xml = (
            "<?xml version='1.0'?><!DOCTYPE t [<!ENTITY x 'boom'>]>"
            "<testsuite><testcase name='&x;'/></testsuite>"
        )
        with self.assertRaises(ValueError) as ctx:
            parse_junit_cases(xml)
        self.assertNotIn("boom", str(ctx.exception))

    def test_rejects_doctype_after_comment_and_lowercase(self):
        with self.assertRaises(ValueError):
            parse_junit_cases("<!-- c --><!doctype testsuites><testsuites/>")

    def test_rejects_entity_reference_without_declaration(self):
        with self.assertRaises(ValueError):
            parse_junit_cases("<testsuite><testcase name='&undefined;'/></testsuite>")

    def test_rejects_malformed_xml_without_leaking_content(self):
        with self.assertRaisesRegex(ValueError, "malformed JUnit XML at line"):
            parse_junit_cases("<testsuite><testcase name='secret-token'></testsuite>")

    def test_rejects_invalid_time(self):
        for bad in ("abc", "-1", "nan", "inf"):
            with self.subTest(time=bad), self.assertRaises(ValueError):
                parse_junit_cases(f"<testsuite><testcase name='a' time='{bad}'/></testsuite>")

    def test_rejects_non_string(self):
        with self.assertRaises(TypeError):
            parse_junit_cases(None)  # type: ignore[arg-type]


class AnalyzeRunsTests(unittest.TestCase):
    def test_classifies_stable_pass_and_stable_fail(self):
        report = analyze_runs([_suite(_ok("p"), _fail("f")), _suite(_ok("p"), _fail("f"))])
        tests = _by_id(report)
        self.assertEqual(tests["m.p"].classification, STABLE_PASS)
        self.assertEqual(tests["m.p"].pass_rate, 1.0)
        self.assertEqual(tests["m.f"].classification, STABLE_FAIL)
        self.assertEqual(tests["m.f"].pass_rate, 0.0)
        self.assertEqual(report.run_count, 2)

    def test_newly_regressed_single_transition(self):
        runs = [_suite(_ok("t")), _suite(_ok("t")), _suite(_fail("t")), _suite(_fail("t"))]
        test = _by_id(analyze_runs(runs))["m.t"]
        self.assertEqual(test.classification, NEWLY_REGRESSED)
        self.assertEqual(test.flips, 1)
        self.assertEqual((test.passed, test.failed, test.runs), (2, 2, 4))
        self.assertEqual(test.pass_rate, 0.5)

    def test_recovery_is_flaky_not_regressed(self):
        runs = [_suite(_fail("t")), _suite(_ok("t"))]
        test = _by_id(analyze_runs(runs))["m.t"]
        self.assertEqual(test.classification, FLAKY)
        self.assertEqual(test.flips, 1)

    def test_alternating_is_flaky_with_flip_count(self):
        runs = [_suite(_ok("t")), _suite(_fail("t")), _suite(_ok("t")), _suite(_fail("t"))]
        test = _by_id(analyze_runs(runs))["m.t"]
        self.assertEqual(test.classification, FLAKY)
        self.assertEqual(test.flips, 3)
        self.assertEqual(test.pass_rate, 0.5)

    def test_pass_then_fail_then_pass_is_flaky(self):
        runs = [_suite(_ok("t")), _suite(_fail("t")), _suite(_ok("t"))]
        self.assertEqual(_by_id(analyze_runs(runs))["m.t"].classification, FLAKY)

    def test_pass_rate_is_rounded_to_four_decimals(self):
        runs = [_suite(_ok("t")), _suite(_fail("t")), _suite(_fail("t"))]
        test = _by_id(analyze_runs(runs))["m.t"]
        self.assertEqual(test.pass_rate, 0.3333)

    def test_skipped_runs_are_excluded_from_classification(self):
        runs = [_suite(_skip("t")), _suite(_ok("t")), _suite(_skip("t")), _suite(_ok("t"))]
        test = _by_id(analyze_runs(runs))["m.t"]
        self.assertEqual(test.classification, STABLE_PASS)
        self.assertEqual(test.runs, 2)
        self.assertEqual(test.skipped, 2)
        self.assertEqual(test.pass_rate, 1.0)

    def test_all_skipped_test_is_omitted(self):
        report = analyze_runs([_suite(_skip("t")), _suite(_skip("t"))])
        self.assertEqual(report.tests, ())
        self.assertEqual(report.run_count, 2)

    def test_skipped_between_failure_and_pass_does_not_flip(self):
        runs = [_suite(_ok("t")), _suite(_skip("t")), _suite(_fail("t"))]
        test = _by_id(analyze_runs(runs))["m.t"]
        self.assertEqual(test.classification, NEWLY_REGRESSED)
        self.assertEqual(test.flips, 1)

    def test_test_missing_from_some_runs_uses_only_present_runs(self):
        runs = [_suite(_ok("a")), _suite(_ok("b")), _suite(_fail("a"))]
        test = _by_id(analyze_runs(runs))["m.a"]
        self.assertEqual(test.runs, 2)
        self.assertEqual(test.classification, NEWLY_REGRESSED)

    def test_duplicate_identifier_in_one_run_fails_if_any_fails(self):
        runs = [_suite(_ok("t"), _fail("t"))]
        test = _by_id(analyze_runs(runs))["m.t"]
        self.assertEqual(test.classification, STABLE_FAIL)
        self.assertEqual(test.runs, 1)

    def test_duration_p95_nearest_rank(self):
        durations = [str(i) for i in range(1, 21)]  # 1..20 seconds
        runs = [_suite(_ok("t", d)) for d in durations]
        test = _by_id(analyze_runs(runs))["m.t"]
        self.assertEqual(test.duration_p95, 19.0)

    def test_duration_p95_single_run(self):
        test = _by_id(analyze_runs([_suite(_ok("t", "0.25"))]))["m.t"]
        self.assertEqual(test.duration_p95, 0.25)

    def test_duration_p95_ignores_skipped_runs(self):
        runs = [_suite(_skip("t")), _suite(_ok("t", "3"))]
        self.assertEqual(_by_id(analyze_runs(runs))["m.t"].duration_p95, 3.0)

    def test_empty_inputs(self):
        report = analyze_runs([])
        self.assertEqual((report.run_count, report.tests), (0, ()))
        report = analyze_runs([_suite(), ""])
        self.assertEqual((report.run_count, report.tests), (2, ()))

    def test_invalid_report_propagates(self):
        with self.assertRaises(ValueError):
            analyze_runs([_suite(_ok("a")), "<!DOCTYPE x><x/>"])
        with self.assertRaises(TypeError):
            analyze_runs([None])  # type: ignore[list-item]

    def test_ranking_by_flips_then_failures_then_identifier(self):
        runs = [
            _suite(_ok("b"), _fail("a"), _ok("c"), _ok("d")),
            _suite(_fail("b"), _fail("a"), _ok("c"), _fail("d")),
            _suite(_ok("b"), _fail("a"), _ok("c"), _ok("d")),
        ]
        order = [test.identifier for test in analyze_runs(runs).tests]
        # b and d: ok/fail/ok, flips 2, failed 1 -> ordered by identifier
        # a: stable_fail, flips 0, failed 3; c: stable_pass, flips 0, failed 0
        self.assertEqual(order, ["m.b", "m.d", "m.a", "m.c"])


class RenderTests(unittest.TestCase):
    def _report(self):
        runs = [
            _suite(_ok("t", "1"), _fail("z|pipe", "2")),
            _suite(_fail("t", "1"), _fail("z|pipe", "2")),
            _suite(_ok("t", "1"), _fail("z|pipe", "2")),
        ]
        return analyze_runs(runs)

    def test_json_is_sorted_and_deterministic(self):
        report = self._report()
        text = to_json(report)
        self.assertEqual(text, to_json(report))
        data = json.loads(text)
        self.assertEqual(data["run_count"], 3)
        self.assertEqual([t["identifier"] for t in data["tests"]], ["m.t", "m.z|pipe"])
        self.assertEqual(list(data["tests"][0]), sorted(data["tests"][0]))
        self.assertTrue(text.endswith("\n"))

    def test_json_empty_report(self):
        data = json.loads(to_json(analyze_runs([])))
        self.assertEqual(data, {"run_count": 0, "tests": []})

    def test_markdown_table_ranked_and_escaped(self):
        text = to_markdown(self._report())
        lines = text.splitlines()
        self.assertIn("Runs analysed: 3", lines)
        self.assertIn("| 1 | m.t | flaky | 0.6667 | 1 | 2 | 1.000 |", lines)
        self.assertIn("| 2 | m.z\\|pipe | stable_fail | 0.0000 | 3 | 0 | 2.000 |", lines)

    def test_markdown_empty_report_has_header_only(self):
        text = to_markdown(analyze_runs([]))
        self.assertTrue(text.startswith("# Flaky-test triage"))
        self.assertEqual(text.count("\n|"), 2)


if __name__ == "__main__":
    unittest.main()
