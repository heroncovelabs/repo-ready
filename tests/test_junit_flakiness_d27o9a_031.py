import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d27o9a_031 import (
    FLAKY,
    NEWLY_REGRESSED,
    STABLE_FAIL,
    STABLE_PASS,
    CaseResult,
    analyze_runs,
    parse_junit_xml,
    to_json,
    to_markdown,
)


def case(identifier, status="passed", duration=0.0):
    return CaseResult(identifier=identifier, status=status, duration=duration)


def classify(*statuses):
    """Classify one test whose per-run statuses are given in order."""
    runs = [[case("t", s)] for s in statuses]
    return analyze_runs(runs).tests[0].classification


def xml_suite(*cases):
    body = "".join(cases)
    return f'<?xml version="1.0"?><testsuites><testsuite name="s">{body}</testsuite></testsuites>'


class TestJUnitParsing(unittest.TestCase):
    def test_parses_passed_failed_error_and_skipped_outcomes(self):
        xml = xml_suite(
            '<testcase classname="a" name="ok" time="0.5"/>',
            '<testcase classname="a" name="bad"><failure message="x"/></testcase>',
            '<testcase classname="a" name="err"><error type="E"/></testcase>',
            '<testcase classname="a" name="skip"><skipped/></testcase>',
        )
        results = parse_junit_xml(xml)
        self.assertEqual(
            [(r.identifier, r.status) for r in results],
            [
                ("a.ok", "passed"),
                ("a.bad", "failed"),
                ("a.err", "failed"),
                ("a.skip", "skipped"),
            ],
        )
        self.assertEqual(results[0].duration, 0.5)

    def test_namespaced_testcases_are_found(self):
        xml = (
            '<testsuites xmlns="urn:junit"><testsuite>'
            '<testcase classname="c" name="n"/></testsuite></testsuites>'
        )
        self.assertEqual(parse_junit_xml(xml), (case("c.n"),))

    def test_rejects_doctype_declaration(self):
        xml = '<?xml version="1.0"?><!DOCTYPE testsuites><testsuites/>'
        with self.assertRaisesRegex(ValueError, "DOCTYPE or ENTITY"):
            parse_junit_xml(xml)

    def test_rejects_doctype_after_comment(self):
        xml = '<!-- hi --><!DOCTYPE testsuites [ ]><testsuites/>'
        with self.assertRaises(ValueError):
            parse_junit_xml(xml)

    def test_rejects_entity_declaration_billion_laughs_style(self):
        xml = (
            '<?xml version="1.0"?>'
            '<!DOCTYPE lolz [<!ENTITY lol "lol"><!ENTITY lol2 "&lol;&lol;">]>'
            "<testsuites>&lol2;</testsuites>"
        )
        with self.assertRaises(ValueError):
            parse_junit_xml(xml)

    def test_rejects_external_entity_reference(self):
        xml = (
            '<!DOCTYPE r [<!ENTITY x SYSTEM "file:///etc/passwd">]>'
            "<testsuites>&x;</testsuites>"
        )
        with self.assertRaises(ValueError) as ctx:
            parse_junit_xml(xml)
        self.assertNotIn("/etc/passwd", str(ctx.exception))

    def test_rejects_lowercase_doctype_fail_closed(self):
        with self.assertRaises(ValueError):
            parse_junit_xml("<!doctype testsuites><testsuites/>")

    def test_malformed_xml_raises_without_echoing_content(self):
        with self.assertRaises(ValueError) as ctx:
            parse_junit_xml("<testsuites><testcase name='secret-token'")
        self.assertNotIn("secret-token", str(ctx.exception))

    def test_rejects_non_string_input(self):
        with self.assertRaises(TypeError):
            parse_junit_xml(b"<testsuites/>")

    def test_invalid_time_attribute_is_rejected(self):
        for bad in ("nan", "inf", "-1", "soon"):
            with self.subTest(time=bad):
                xml = xml_suite(f'<testcase name="t" time="{bad}"/>')
                with self.assertRaises(ValueError):
                    parse_junit_xml(xml)


class TestEmptySuites(unittest.TestCase):
    def test_empty_text_yields_no_cases(self):
        self.assertEqual(parse_junit_xml("   \n"), ())

    def test_suite_without_testcases_yields_no_cases(self):
        self.assertEqual(parse_junit_xml(xml_suite()), ())

    def test_no_runs_yields_empty_report(self):
        report = analyze_runs([])
        self.assertEqual(report.run_count, 0)
        self.assertEqual(report.tests, ())
        self.assertEqual(report.unexecuted_tests, ())

    def test_runs_without_cases_yield_empty_report(self):
        report = analyze_runs([[], []])
        self.assertEqual(report.run_count, 2)
        self.assertEqual(report.tests, ())


class TestMultiRunClassification(unittest.TestCase):
    def test_always_passing_is_stable_pass(self):
        self.assertEqual(classify("passed", "passed", "passed"), STABLE_PASS)

    def test_always_failing_is_stable_fail(self):
        self.assertEqual(classify("failed", "failed"), STABLE_FAIL)

    def test_pass_then_fail_is_newly_regressed(self):
        self.assertEqual(classify("passed", "passed", "failed"), NEWLY_REGRESSED)
        self.assertEqual(classify("passed", "failed", "failed"), NEWLY_REGRESSED)

    def test_fail_then_pass_is_flaky_not_regressed(self):
        self.assertEqual(classify("failed", "passed"), FLAKY)

    def test_alternating_is_flaky(self):
        self.assertEqual(classify("passed", "failed", "passed", "failed"), FLAKY)

    def test_pass_fail_pass_is_flaky(self):
        self.assertEqual(classify("passed", "failed", "passed"), FLAKY)

    def test_pass_fail_then_pass_again_is_flaky(self):
        self.assertEqual(classify("passed", "failed", "passed", "passed"), FLAKY)

    def test_single_run_passing_and_failing(self):
        self.assertEqual(classify("passed"), STABLE_PASS)
        self.assertEqual(classify("failed"), STABLE_FAIL)

    def test_exact_pass_rate_and_flakiness_score(self):
        runs = [[case("t", s)] for s in ("passed", "failed", "passed")]
        stats = analyze_runs(runs).tests[0]
        self.assertEqual(stats.pass_rate, Fraction(2, 3))
        self.assertEqual(stats.failed_runs, 1)
        # two status transitions over two adjacent pairs
        self.assertEqual(stats.flakiness, 1.0)

    def test_stable_test_has_zero_flakiness(self):
        stats = analyze_runs([[case("t")], [case("t")]]).tests[0]
        self.assertEqual(stats.flakiness, 0.0)
        self.assertEqual(stats.pass_rate, Fraction(1, 1))

    def test_duration_p95_uses_nearest_rank(self):
        durations = [float(i) for i in range(1, 21)]  # 1..20
        runs = [[case("t", duration=d)] for d in durations]
        stats = analyze_runs(runs).tests[0]
        self.assertEqual(stats.duration_p95, 19.0)

    def test_duration_p95_ignores_skipped_runs(self):
        runs = [[case("t", duration=1.0)], [case("t", "skipped", duration=99.0)]]
        self.assertEqual(analyze_runs(runs).tests[0].duration_p95, 1.0)

    def test_tests_are_tracked_independently(self):
        runs = [
            [case("a", "passed"), case("b", "failed")],
            [case("a", "failed"), case("b", "failed")],
        ]
        by_name = {t.identifier: t.classification for t in analyze_runs(runs).tests}
        self.assertEqual(by_name, {"a": NEWLY_REGRESSED, "b": STABLE_FAIL})

    def test_test_missing_from_some_runs_uses_only_executed_runs(self):
        runs = [[case("a")], [], [case("a", "failed")]]
        stats = analyze_runs(runs).tests[0]
        self.assertEqual(stats.executed_runs, 2)
        self.assertEqual(analyze_runs(runs).tests[0].classification, NEWLY_REGRESSED)

    def test_duplicate_case_in_one_run_fails_if_any_occurrence_fails(self):
        runs = [[case("t", "passed"), case("t", "failed")]]
        self.assertEqual(analyze_runs(runs).tests[0].classification, STABLE_FAIL)


class TestSkippedTests(unittest.TestCase):
    def test_skipped_runs_are_excluded_from_pass_rate_and_classification(self):
        runs = [
            [case("t", "passed")],
            [case("t", "skipped")],
            [case("t", "passed")],
        ]
        stats = analyze_runs(runs).tests[0]
        self.assertEqual(stats.classification, STABLE_PASS)
        self.assertEqual(stats.executed_runs, 2)
        self.assertEqual(stats.skipped_runs, 1)
        self.assertEqual(stats.pass_rate, Fraction(1, 1))

    def test_skip_between_pass_and_fail_is_still_a_regression(self):
        runs = [[case("t", "passed")], [case("t", "skipped")], [case("t", "failed")]]
        self.assertEqual(analyze_runs(runs).tests[0].classification, NEWLY_REGRESSED)

    def test_test_only_ever_skipped_is_unexecuted_not_classified(self):
        runs = [[case("never", "skipped")], [case("never", "skipped")]]
        report = analyze_runs(runs)
        self.assertEqual(report.tests, ())
        self.assertEqual(report.unexecuted_tests, ("never",))

    def test_skipped_only_run_does_not_count_as_failure(self):
        runs = [[case("t", "skipped")], [case("t", "passed")]]
        stats = analyze_runs(runs).tests[0]
        self.assertEqual(stats.failed_runs, 0)
        self.assertEqual(stats.classification, STABLE_PASS)


class TestDeterministicOutput(unittest.TestCase):
    def setUp(self):
        self.runs = [
            [case("z.stable", "passed"), case("a.flaky", "passed"), case("m.bad", "failed")],
            [case("z.stable", "passed"), case("a.flaky", "failed"), case("m.bad", "failed")],
            [case("z.stable", "passed"), case("a.flaky", "passed"), case("m.bad", "failed")],
        ]

    def test_json_is_sorted_and_ranked_and_stable(self):
        report = analyze_runs(self.runs)
        first = to_json(report)
        self.assertEqual(first, to_json(analyze_runs(self.runs)))
        data = json.loads(first)
        self.assertEqual(
            [t["identifier"] for t in data["tests"]], ["a.flaky", "m.bad", "z.stable"]
        )
        self.assertEqual(data["tests"][0]["pass_rate"], "2/3")
        self.assertEqual(list(data["tests"][0]), sorted(data["tests"][0]))
        self.assertTrue(first.endswith("\n"))

    def test_markdown_table_ranks_by_flakiness_then_failures(self):
        md = to_markdown(analyze_runs(self.runs))
        rows = [line for line in md.splitlines() if line.startswith("| ") and "---" not in line]
        self.assertIn("| Rank |", rows[0])
        self.assertIn("a.flaky", rows[1])
        self.assertIn("m.bad", rows[2])
        self.assertIn("z.stable", rows[3])
        self.assertIn("| 2/3 |", rows[1])

    def test_markdown_escapes_pipes_in_identifiers(self):
        md = to_markdown(analyze_runs([[case("a|b", "passed")]]))
        self.assertIn("a\\|b", md)

    def test_failure_count_breaks_flakiness_ties(self):
        # Both tests alternate on every executed run, so both have flakiness
        # 1.0; "few" fails once and "many" fails twice.
        runs = [
            [case("few", "passed"), case("many", "failed")],
            [case("few", "failed"), case("many", "passed")],
            [case("few", "passed"), case("many", "failed")],
            [case("few", "skipped"), case("many", "passed")],
        ]
        stats = {t.identifier: t for t in analyze_runs(runs).tests}
        self.assertEqual(stats["few"].flakiness, stats["many"].flakiness)
        self.assertEqual(stats["few"].failure_count, 1)
        self.assertEqual(stats["many"].failure_count, 2)
        ranked = [t.identifier for t in analyze_runs(runs).ranked()]
        self.assertEqual(ranked, ["many", "few"])

    def test_flakiness_ranks_above_failure_count(self):
        runs = [
            [case("steady", "failed"), case("wobbly", "passed")],
            [case("steady", "failed"), case("wobbly", "failed")],
            [case("steady", "failed"), case("wobbly", "passed")],
        ]
        ranked = [t.identifier for t in analyze_runs(runs).ranked()]
        self.assertEqual(ranked, ["wobbly", "steady"])


if __name__ == "__main__":
    unittest.main()
