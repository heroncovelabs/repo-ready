import json
import unittest

from repo_ready.junit_flakiness_d24e1_300 import (
    FLAKY,
    NEWLY_REGRESSED,
    STABLE_FAIL,
    STABLE_PASS,
    TestCaseResult,
    analyze_runs,
    parse_junit_run,
    to_json,
    to_markdown,
)

BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"


def _run(*cases):
    """Build a JUnit document from (name, status, time) tuples.

    status is "pass", "fail", "skip" or "error".
    """
    body = []
    for name, status, time in cases:
        attrs = f'classname="pkg" name="{name}" time="{time}"'
        if status == "pass":
            body.append(f"<testcase {attrs}/>")
        elif status == "fail":
            body.append(f"<testcase {attrs}><failure message=\"x\"/></testcase>")
        elif status == "error":
            body.append(f"<testcase {attrs}><error message=\"x\"/></testcase>")
        elif status == "skip":
            body.append(f"<testcase {attrs}><skipped/></testcase>")
    return (
        '<?xml version="1.0"?>\n<testsuites><testsuite name="s">'
        + "".join(body)
        + "</testsuite></testsuites>"
    )


def _classification(report, identifier):
    matches = [t for t in report.tests if t.identifier == identifier]
    assert len(matches) == 1, identifier
    return matches[0].classification


class ParseJUnitRunTests(unittest.TestCase):
    def test_parses_outcomes_and_durations_in_order(self):
        xml = _run(("a", "pass", "0.5"), ("b", "fail", "1.25"), ("c", "skip", "0"))
        cases = parse_junit_run(xml)
        self.assertEqual(
            cases,
            (
                TestCaseResult("pkg.a", "passed", 0.5),
                TestCaseResult("pkg.b", "failed", 1.25),
                TestCaseResult("pkg.c", "skipped", 0.0),
            ),
        )

    def test_error_element_counts_as_failure(self):
        cases = parse_junit_run(_run(("e", "error", "2")))
        self.assertEqual(cases[0].status, "failed")

    def test_missing_time_defaults_to_zero(self):
        xml = '<testsuites><testsuite><testcase name="t"/></testsuite></testsuites>'
        self.assertEqual(parse_junit_run(xml)[0].duration, 0.0)

    def test_blank_time_defaults_to_zero(self):
        xml = '<testsuites><testcase name="t" time="  "/></testsuites>'
        self.assertEqual(parse_junit_run(xml)[0].duration, 0.0)

    def test_namespaced_document_is_read(self):
        xml = (
            '<ns:testsuites xmlns:ns="urn:x"><ns:testcase name="t" time="1"/>'
            "</ns:testsuites>"
        )
        self.assertEqual(parse_junit_run(xml)[0].identifier, "t")

    def test_empty_and_whitespace_input_yield_no_cases(self):
        self.assertEqual(parse_junit_run(""), ())
        self.assertEqual(parse_junit_run("  \n\t "), ())
        self.assertEqual(parse_junit_run(BOM + "  "), ())

    def test_bom_is_stripped(self):
        xml = BOM + _run(("a", "pass", "1"))
        self.assertEqual(len(parse_junit_run(xml)), 1)

    def test_empty_suite_has_no_cases(self):
        self.assertEqual(parse_junit_run("<testsuites><testsuite/></testsuites>"), ())

    def test_non_string_is_type_error(self):
        for bad in (None, b"<testsuites/>", 3):
            with self.assertRaises(TypeError):
                parse_junit_run(bad)

    def test_malformed_xml_is_value_error_without_content(self):
        with self.assertRaises(ValueError) as ctx:
            parse_junit_run("<testsuites><testcase name='secret-token'>")
        self.assertNotIn("secret-token", str(ctx.exception))

    def test_invalid_time_is_value_error(self):
        for raw in ("abc", "-1", "nan", "inf"):
            xml = f'<testsuites><testcase name="t" time="{raw}"/></testsuites>'
            with self.subTest(raw=raw):
                with self.assertRaises(ValueError):
                    parse_junit_run(xml)


class EntityRejectionTests(unittest.TestCase):
    BILLION_LAUGHS = (
        '<?xml version="1.0"?>\n'
        "<!DOCTYPE lolz [\n"
        '<!ENTITY lol "lol">\n'
        '<!ENTITY lol2 "&lol;&lol;&lol;">\n'
        "]>\n"
        "<testsuites><testcase name=\"&lol2;\"/></testsuites>"
    )

    def test_doctype_is_rejected(self):
        with self.assertRaises(ValueError):
            parse_junit_run(self.BILLION_LAUGHS)

    def test_doctype_after_comment_is_rejected(self):
        xml = '<?xml version="1.0"?><!-- c --><!DOCTYPE testsuites><testsuites/>'
        with self.assertRaises(ValueError):
            parse_junit_run(xml)

    def test_entity_declaration_without_doctype_is_rejected(self):
        xml = '<testsuites><!ENTITY x "y"><testcase name="&x;"/></testsuites>'
        with self.assertRaises(ValueError):
            parse_junit_run(xml)

    def test_lowercase_doctype_is_rejected(self):
        with self.assertRaises(ValueError):
            parse_junit_run("<!doctype testsuites><testsuites/>")

    def test_external_entity_is_rejected(self):
        xml = (
            '<!DOCTYPE t [<!ENTITY e SYSTEM "file:///etc/passwd">]>'
            "<testsuites><testcase name=\"&e;\"/></testsuites>"
        )
        with self.assertRaises(ValueError):
            parse_junit_run(xml)

    def test_rejection_propagates_from_analyze(self):
        with self.assertRaises(ValueError):
            analyze_runs([_run(("a", "pass", "1")), self.BILLION_LAUGHS])


class AnalyzeRunsTests(unittest.TestCase):
    def test_stable_pass_and_stable_fail(self):
        runs = [
            _run(("ok", "pass", "1"), ("bad", "fail", "1")),
            _run(("ok", "pass", "1"), ("bad", "fail", "1")),
        ]
        report = analyze_runs(runs)
        self.assertEqual(report.run_count, 2)
        self.assertEqual(_classification(report, "pkg.ok"), STABLE_PASS)
        self.assertEqual(_classification(report, "pkg.bad"), STABLE_FAIL)

    def test_pass_then_fail_streak_is_newly_regressed(self):
        runs = [
            _run(("t", "pass", "1")),
            _run(("t", "pass", "1")),
            _run(("t", "fail", "1")),
            _run(("t", "fail", "1")),
        ]
        self.assertEqual(_classification(analyze_runs(runs), "pkg.t"), NEWLY_REGRESSED)

    def test_single_pass_then_fail_is_newly_regressed(self):
        runs = [_run(("t", "pass", "1")), _run(("t", "fail", "1"))]
        self.assertEqual(_classification(analyze_runs(runs), "pkg.t"), NEWLY_REGRESSED)

    def test_fail_then_pass_is_flaky_not_regressed(self):
        runs = [_run(("t", "fail", "1")), _run(("t", "pass", "1"))]
        self.assertEqual(_classification(analyze_runs(runs), "pkg.t"), FLAKY)

    def test_fail_pass_fail_is_flaky(self):
        runs = [_run(("t", "fail", "1")), _run(("t", "pass", "1")), _run(("t", "fail", "1"))]
        self.assertEqual(_classification(analyze_runs(runs), "pkg.t"), FLAKY)

    def test_pass_fail_pass_fail_is_flaky(self):
        runs = [
            _run(("t", "pass", "1")),
            _run(("t", "fail", "1")),
            _run(("t", "pass", "1")),
            _run(("t", "fail", "1")),
        ]
        self.assertEqual(_classification(analyze_runs(runs), "pkg.t"), FLAKY)

    def test_single_failing_run_is_stable_fail(self):
        self.assertEqual(
            _classification(analyze_runs([_run(("t", "fail", "1"))]), "pkg.t"),
            STABLE_FAIL,
        )

    def test_pass_rate_and_transitions(self):
        runs = [
            _run(("t", "pass", "1")),
            _run(("t", "fail", "1")),
            _run(("t", "pass", "1")),
            _run(("t", "pass", "1")),
        ]
        test = analyze_runs(runs).tests[0]
        self.assertEqual(test.executed_runs, 4)
        self.assertEqual(test.passed_runs, 3)
        self.assertEqual(test.failed_runs, 1)
        self.assertEqual(test.pass_rate, 0.75)
        self.assertEqual(test.flakiness, round(2 / 3, 4))

    def test_single_run_has_zero_flakiness(self):
        test = analyze_runs([_run(("t", "pass", "1"))]).tests[0]
        self.assertEqual(test.flakiness, 0.0)
        self.assertEqual(test.pass_rate, 1.0)

    def test_skipped_runs_do_not_count_as_executions(self):
        runs = [
            _run(("t", "pass", "1")),
            _run(("t", "skip", "0")),
            _run(("t", "fail", "1")),
        ]
        test = analyze_runs(runs).tests[0]
        self.assertEqual(test.skipped_runs, 1)
        self.assertEqual(test.executed_runs, 2)
        self.assertEqual(test.pass_rate, 0.5)
        self.assertEqual(test.classification, NEWLY_REGRESSED)

    def test_skip_between_passes_keeps_stable_pass(self):
        runs = [_run(("t", "pass", "1")), _run(("t", "skip", "0")), _run(("t", "pass", "1"))]
        test = analyze_runs(runs).tests[0]
        self.assertEqual(test.classification, STABLE_PASS)
        self.assertEqual(test.flakiness, 0.0)

    def test_test_only_ever_skipped_is_omitted(self):
        runs = [_run(("t", "skip", "0")), _run(("t", "skip", "0"))]
        report = analyze_runs(runs)
        self.assertEqual(report.tests, ())
        self.assertEqual(report.run_count, 2)

    def test_absent_test_is_not_counted_as_skip(self):
        runs = [_run(("a", "pass", "1")), _run(("b", "pass", "1"))]
        report = analyze_runs(runs)
        for test in report.tests:
            self.assertEqual(test.skipped_runs, 0)
            self.assertEqual(test.executed_runs, 1)

    def test_empty_run_list(self):
        report = analyze_runs([])
        self.assertEqual(report.run_count, 0)
        self.assertEqual(report.tests, ())
        self.assertIn("No executed tests found.", to_markdown(report))

    def test_empty_suites_count_as_runs_without_tests(self):
        report = analyze_runs(["", "<testsuites/>", _run(("t", "pass", "1"))])
        self.assertEqual(report.run_count, 3)
        self.assertEqual(len(report.tests), 1)
        self.assertEqual(report.tests[0].executed_runs, 1)

    def test_duration_p95_nearest_rank(self):
        runs = [_run(("t", "pass", str(i))) for i in range(1, 21)]
        self.assertEqual(analyze_runs(runs).tests[0].duration_p95, 19.0)

    def test_duration_p95_uses_only_executed_runs(self):
        runs = [_run(("t", "pass", "2")), _run(("t", "skip", "99"))]
        self.assertEqual(analyze_runs(runs).tests[0].duration_p95, 2.0)

    def test_duplicate_identifier_in_one_run_prefers_failure(self):
        xml = _run(("t", "pass", "1"), ("t", "fail", "1"))
        test = analyze_runs([xml]).tests[0]
        self.assertEqual(test.executed_runs, 1)
        self.assertEqual(test.failed_runs, 1)

    def test_ranking_by_flakiness_then_failures_then_identifier(self):
        runs = [
            _run(("steady_bad", "fail", "1"), ("flip", "pass", "1"), ("calm", "pass", "1")),
            _run(("steady_bad", "fail", "1"), ("flip", "fail", "1"), ("calm", "pass", "1")),
            _run(("steady_bad", "fail", "1"), ("flip", "pass", "1"), ("calm", "pass", "1")),
        ]
        names = [t.identifier for t in analyze_runs(runs).tests]
        self.assertEqual(names, ["pkg.flip", "pkg.steady_bad", "pkg.calm"])

    def test_non_string_run_is_type_error_and_str_runs_rejected(self):
        with self.assertRaises(TypeError):
            analyze_runs("<testsuites/>")
        with self.assertRaises(TypeError):
            analyze_runs([None])


class RenderingTests(unittest.TestCase):
    def setUp(self):
        self.runs = [
            _run(("a", "pass", "1.5"), ("b", "fail", "2")),
            _run(("a", "fail", "1.5"), ("b", "fail", "2")),
            _run(("a", "pass", "1.5"), ("b", "fail", "2")),
        ]

    def test_json_is_deterministic_and_sorted(self):
        first = to_json(analyze_runs(self.runs))
        second = to_json(analyze_runs(list(self.runs)))
        self.assertEqual(first, second)
        payload = json.loads(first)
        self.assertEqual(payload["run_count"], 3)
        self.assertEqual(
            list(payload["tests"][0]),
            sorted(payload["tests"][0]),
        )
        self.assertEqual(payload["tests"][0]["identifier"], "pkg.a")
        self.assertEqual(payload["tests"][0]["classification"], FLAKY)
        self.assertEqual(payload["tests"][1]["classification"], STABLE_FAIL)

    def test_markdown_table_is_ranked(self):
        md = to_markdown(analyze_runs(self.runs))
        lines = [line for line in md.splitlines() if line.startswith("| ")]
        self.assertTrue(lines[0].startswith("| Rank |"))
        self.assertTrue(lines[1].startswith("| 1 | pkg.a | flaky |"))
        self.assertTrue(lines[2].startswith("| 2 | pkg.b | stable_fail |"))
        self.assertIn("| 0.6667 | 1.0000 | 1.5 |", lines[1])

    def test_markdown_escapes_pipes(self):
        md = to_markdown(analyze_runs([_run(("x|y", "pass", "1"))]))
        self.assertIn("pkg.x\\|y", md)

    def test_empty_report_renders(self):
        report = analyze_runs([])
        self.assertEqual(json.loads(to_json(report)), {"run_count": 0, "tests": []})
        self.assertTrue(to_markdown(report).startswith("# Flaky test triage"))


if __name__ == "__main__":
    unittest.main()
