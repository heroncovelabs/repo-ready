import json
import unittest

from repo_ready.junit_flakiness_d27o9a_007 import (
    FLAKY,
    NEWLY_REGRESSED,
    STABLE_FAIL,
    STABLE_PASS,
    JUnitRejectedError,
    TestCase,
    analyze_runs,
    parse_junit_testsuites,
    to_json,
    to_markdown,
)

P, F, S = "passed", "failed", "skipped"


def run(**statuses):
    """Build one run: keyword name -> status (or (status, duration))."""
    cases = []
    for name, value in statuses.items():
        status, duration = value if isinstance(value, tuple) else (value, 1.0)
        cases.append(TestCase(identifier=name, status=status, duration=duration))
    return cases


def only(report, identifier):
    matches = [t for t in report.tests if t.identifier == identifier]
    if len(matches) != 1:
        raise AssertionError(f"expected one result for {identifier}")
    return matches[0]


def history(*statuses):
    """One test 't' executed with the given statuses, one per run."""
    return analyze_runs([run(t=s) for s in statuses])


class TestXmlParsing(unittest.TestCase):
    def test_parses_testsuites_with_outcomes_and_durations(self):
        xml = """<?xml version="1.0"?>
        <testsuites>
          <testsuite name="unit">
            <testcase classname="pkg.a" name="ok" time="0.5"/>
            <testcase classname="pkg.a" name="bad" time="1.25"><failure>x</failure></testcase>
            <testcase classname="pkg.b" name="err"><error>y</error></testcase>
            <testcase name="skip" time="oops"><skipped/></testcase>
          </testsuite>
        </testsuites>"""
        cases = parse_junit_testsuites(xml)
        self.assertEqual(
            cases,
            (
                TestCase("pkg.a.ok", P, 0.5),
                TestCase("pkg.a.bad", F, 1.25),
                TestCase("pkg.b.err", F, None),
                TestCase("skip", S, None),
            ),
        )

    def test_bare_testsuite_root_is_accepted(self):
        xml = '<testsuite><testcase classname="c" name="n"/></testsuite>'
        self.assertEqual(parse_junit_testsuites(xml), (TestCase("c.n", P, None),))

    def test_rejects_doctype_with_internal_entity(self):
        xml = (
            '<?xml version="1.0"?>\n'
            '<!DOCTYPE lolz [<!ENTITY lol "lol">]>\n'
            "<testsuites><testcase name=\"&lol;\"/></testsuites>"
        )
        with self.assertRaises(JUnitRejectedError):
            parse_junit_testsuites(xml)

    def test_rejects_entity_declaration_only_payload(self):
        xml = '<!ENTITY xxe SYSTEM "file:///etc/passwd"><testsuite/>'
        with self.assertRaises(JUnitRejectedError):
            parse_junit_testsuites(xml)

    def test_rejects_doctype_after_comment_and_lowercase_marker(self):
        xml = "<!-- hi --><!doctype testsuites><testsuites/>"
        with self.assertRaises(JUnitRejectedError):
            parse_junit_testsuites(xml)

    def test_rejects_malformed_xml_without_echoing_content(self):
        with self.assertRaises(JUnitRejectedError) as ctx:
            parse_junit_testsuites("<testsuites><testcase name='secret-token'")
        self.assertNotIn("secret-token", str(ctx.exception))

    def test_rejects_non_string_input(self):
        with self.assertRaises(TypeError):
            parse_junit_testsuites(b"<testsuites/>")


class TestMultiRunTransitions(unittest.TestCase):
    def test_always_passing_is_stable_pass(self):
        report = history(P, P, P)
        test = only(report, "t")
        self.assertEqual(test.classification, STABLE_PASS)
        self.assertEqual(test.pass_rate, 1.0)
        self.assertEqual(test.transitions, 0)
        self.assertEqual(test.flakiness_score, 0.0)

    def test_always_failing_is_stable_fail(self):
        test = only(history(F, F), "t")
        self.assertEqual(test.classification, STABLE_FAIL)
        self.assertEqual(test.pass_rate, 0.0)
        self.assertEqual(test.failed_runs, 2)

    def test_pass_then_persistent_failure_is_newly_regressed(self):
        test = only(history(P, P, F, F), "t")
        self.assertEqual(test.classification, NEWLY_REGRESSED)
        self.assertEqual(test.transitions, 1)
        self.assertEqual(test.pass_rate, 0.5)

    def test_alternating_history_is_flaky(self):
        test = only(history(P, F, P, F), "t")
        self.assertEqual(test.classification, FLAKY)
        self.assertEqual(test.transitions, 3)
        self.assertEqual(test.flakiness_score, 1.0)

    def test_recovery_from_failure_is_flaky_not_regression(self):
        test = only(history(F, F, P), "t")
        self.assertEqual(test.classification, FLAKY)
        self.assertEqual(test.transitions, 1)

    def test_regression_followed_by_recovery_is_flaky(self):
        test = only(history(P, F, P), "t")
        self.assertEqual(test.classification, FLAKY)

    def test_exact_pass_rate_is_rounded_fraction(self):
        test = only(history(P, P, F), "t")
        self.assertEqual(test.pass_rate, 0.6667)
        self.assertEqual(test.flakiness_score, 0.5)

    def test_single_execution_has_zero_flakiness(self):
        test = only(history(F), "t")
        self.assertEqual(test.classification, STABLE_FAIL)
        self.assertEqual(test.flakiness_score, 0.0)

    def test_absent_from_a_run_is_not_counted_as_executed(self):
        report = analyze_runs([run(t=P), run(other=P), run(t=F)])
        test = only(report, "t")
        self.assertEqual(test.executed_runs, 2)
        self.assertEqual(test.classification, NEWLY_REGRESSED)
        self.assertEqual(report.total_runs, 3)

    def test_duration_p95_is_nearest_rank(self):
        durations = [float(i) for i in range(1, 21)]  # 1..20
        report = analyze_runs([run(t=(P, d)) for d in durations])
        self.assertEqual(only(report, "t").duration_p95, 19.0)
        self.assertIsNone(
            only(analyze_runs([[TestCase("t", P, None)]]), "t").duration_p95
        )


class TestSkippedTests(unittest.TestCase):
    def test_skipped_runs_do_not_affect_pass_rate(self):
        test = only(history(P, S, S, P), "t")
        self.assertEqual(test.executed_runs, 2)
        self.assertEqual(test.skipped_runs, 2)
        self.assertEqual(test.pass_rate, 1.0)
        self.assertEqual(test.classification, STABLE_PASS)

    def test_skip_between_pass_and_fail_is_not_a_transition_gap(self):
        test = only(history(P, S, F), "t")
        self.assertEqual(test.classification, NEWLY_REGRESSED)
        self.assertEqual(test.transitions, 1)

    def test_only_skipped_test_is_listed_not_classified(self):
        report = analyze_runs([run(t=S, u=P), run(t=S, u=P)])
        self.assertEqual(report.skipped_only, ("t",))
        self.assertEqual([t.identifier for t in report.tests], ["u"])

    def test_skipped_attempt_excluded_from_p95(self):
        report = analyze_runs([run(t=(S, 99.0)), run(t=(P, 2.0))])
        self.assertEqual(only(report, "t").duration_p95, 2.0)


class TestEmptySuites(unittest.TestCase):
    def test_empty_text_yields_no_cases(self):
        self.assertEqual(parse_junit_testsuites(""), ())
        self.assertEqual(parse_junit_testsuites("  \n"), ())

    def test_testsuites_without_cases_yields_no_cases(self):
        self.assertEqual(
            parse_junit_testsuites('<testsuites><testsuite name="x"/></testsuites>'),
            (),
        )

    def test_empty_runs_count_but_contribute_no_tests(self):
        report = analyze_runs([[], run(t=P), []])
        self.assertEqual(report.total_runs, 3)
        self.assertEqual(len(report.tests), 1)
        self.assertEqual(only(report, "t").executed_runs, 1)

    def test_no_runs_produces_empty_report(self):
        report = analyze_runs([])
        self.assertEqual(report.total_runs, 0)
        self.assertEqual(report.tests, ())
        self.assertIn("(no executed tests)", to_markdown(report))


class TestRankingAndRendering(unittest.TestCase):
    def setUp(self):
        self.report = analyze_runs(
            [
                run(a=P, b=F, c=P, d=P, e=S),
                run(a=F, b=F, c=P, d=P),
                run(a=P, b=F, c=F, d=P),
                run(a=F, b=F, c=F, d=P),
            ]
        )

    def test_ranked_by_flakiness_then_failures_then_name(self):
        order = [t.identifier for t in self.report.tests]
        self.assertEqual(order, ["a", "c", "b", "d"])

    def test_counts_include_zero_classes(self):
        self.assertEqual(
            self.report.counts(),
            {STABLE_PASS: 1, STABLE_FAIL: 1, FLAKY: 1, NEWLY_REGRESSED: 1},
        )

    def test_json_is_sorted_and_deterministic(self):
        first = to_json(self.report)
        self.assertEqual(first, to_json(self.report))
        data = json.loads(first)
        self.assertEqual(data["total_runs"], 4)
        self.assertEqual(data["tests"][0]["rank"], 1)
        self.assertEqual(data["tests"][0]["identifier"], "a")
        self.assertEqual(data["tests"][0]["pass_rate"], 0.5)
        self.assertEqual(list(data), sorted(data))

    def test_markdown_table_rows_follow_ranking(self):
        md = to_markdown(self.report)
        rows = [line for line in md.splitlines() if line.startswith("| ") and "|" in line]
        ranked = [r for r in rows if r.split("|")[1].strip().isdigit()]
        self.assertEqual(
            [r.split("|")[2].strip() for r in ranked], ["a", "c", "b", "d"]
        )
        self.assertIn("## Skipped only (not classified)", md)
        self.assertIn("- e", md)

    def test_markdown_escapes_pipes_in_identifiers(self):
        report = analyze_runs([[TestCase("a|b", P, None)]])
        self.assertIn("a\\|b", to_markdown(report))


if __name__ == "__main__":
    unittest.main()
