import json
import unittest

from repo_ready.junit_flakiness_d25o6b_107 import (
    FLAKY,
    NEWLY_REGRESSED,
    STABLE_FAIL,
    STABLE_PASS,
    JUnitCase,
    analyze_runs,
    classify_runs,
    parse_junit_xml,
    to_json,
    to_markdown,
)


def run(*cases: str) -> str:
    """Build a JUnit run; each case is 'name:status[:time]' with status p/f/s."""
    body = []
    for spec in cases:
        parts = spec.split(":")
        name, status = parts[0], parts[1]
        time = parts[2] if len(parts) > 2 else "0.1"
        open_tag = f'<testcase classname="suite" name="{name}" time="{time}"'
        if status == "p":
            body.append(open_tag + "/>")
        elif status == "f":
            body.append(open_tag + '><failure message="x"/></testcase>')
        elif status == "s":
            body.append(open_tag + '><skipped message="x"/></testcase>')
        else:
            raise AssertionError(status)
    return (
        '<?xml version="1.0"?><testsuites><testsuite name="u">'
        + "".join(body)
        + "</testsuite></testsuites>"
    )


def classes(report):
    return {t.identifier: t.classification for t in report.tests}


class TestParseJUnit(unittest.TestCase):
    def test_outcomes_and_durations(self):
        cases = parse_junit_xml(run("a:p:0.5", "b:f:1.5", "c:s"))
        self.assertEqual(
            cases,
            (
                JUnitCase("suite.a", "passed", 0.5),
                JUnitCase("suite.b", "failed", 1.5),
                JUnitCase("suite.c", "skipped", 0.1),
            ),
        )

    def test_error_child_counts_as_failed(self):
        xml = '<testsuite><testcase name="e"><error type="E"/></testcase></testsuite>'
        self.assertEqual(parse_junit_xml(xml)[0].status, "failed")

    def test_empty_suite_yields_no_cases(self):
        self.assertEqual(parse_junit_xml('<testsuites><testsuite name="x"/></testsuites>'), ())

    def test_empty_and_whitespace_input_yield_no_cases(self):
        self.assertEqual(parse_junit_xml(""), ())
        self.assertEqual(parse_junit_xml("  \n"), ())

    def test_empty_suite_in_analysis_has_no_tests(self):
        report = analyze_runs(['<testsuites/>', '<testsuites><testsuite/></testsuites>'])
        self.assertEqual(report.runs_analyzed, 2)
        self.assertEqual(report.tests, ())
        self.assertEqual(report.never_executed, ())

    def test_duplicate_identifier_in_one_run_is_merged_worst_wins(self):
        xml = (
            '<testsuite><testcase classname="c" name="t" time="1"/>'
            '<testcase classname="c" name="t" time="2"><failure/></testcase></testsuite>'
        )
        self.assertEqual(parse_junit_xml(xml), (JUnitCase("c.t", "failed", 3.0),))

    def test_doctype_is_rejected(self):
        xml = '<?xml version="1.0"?><!DOCTYPE testsuites [<!ENTITY x "y">]><testsuites/>'
        with self.assertRaisesRegex(ValueError, "DOCTYPE or ENTITY"):
            parse_junit_xml(xml)

    def test_entity_declaration_without_doctype_is_rejected(self):
        xml = '<testsuites><!ENTITY x "boom"><testsuite/></testsuites>'
        with self.assertRaisesRegex(ValueError, "DOCTYPE or ENTITY"):
            parse_junit_xml(xml)

    def test_billion_laughs_payload_is_rejected_before_parsing(self):
        xml = (
            '<!DOCTYPE lolz [<!ENTITY lol "lol"><!ENTITY lol2 "&lol;&lol;">]>'
            "<testsuites>&lol2;</testsuites>"
        )
        with self.assertRaises(ValueError):
            parse_junit_xml(xml)

    def test_lowercase_doctype_is_rejected(self):
        with self.assertRaises(ValueError):
            parse_junit_xml("<!doctype testsuites><testsuites/>")

    def test_malformed_xml_is_rejected_without_content(self):
        with self.assertRaises(ValueError) as ctx:
            parse_junit_xml("<testsuites><testcase name='secret-token'")
        self.assertNotIn("secret-token", str(ctx.exception))

    def test_non_string_is_rejected(self):
        with self.assertRaises(TypeError):
            parse_junit_xml(b"<testsuites/>")  # type: ignore[arg-type]


class TestTransitions(unittest.TestCase):
    def test_stable_pass(self):
        report = analyze_runs([run("a:p"), run("a:p"), run("a:p")])
        self.assertEqual(classes(report), {"suite.a": STABLE_PASS})
        t = report.tests[0]
        self.assertEqual((t.passed_runs, t.failed_runs, t.executed_runs), (3, 0, 3))
        self.assertEqual(t.pass_rate, 1.0)
        self.assertEqual(t.flip_count, 0)

    def test_stable_fail(self):
        report = analyze_runs([run("a:f"), run("a:f")])
        self.assertEqual(classes(report), {"suite.a": STABLE_FAIL})
        self.assertEqual(report.tests[0].pass_rate, 0.0)

    def test_pass_then_fail_is_newly_regressed(self):
        report = analyze_runs([run("a:p"), run("a:p"), run("a:f")])
        self.assertEqual(classes(report), {"suite.a": NEWLY_REGRESSED})

    def test_multi_failure_suffix_after_pass_is_newly_regressed(self):
        report = analyze_runs([run("a:p"), run("a:f"), run("a:f")])
        self.assertEqual(classes(report), {"suite.a": NEWLY_REGRESSED})

    def test_fail_then_pass_is_flaky(self):
        report = analyze_runs([run("a:f"), run("a:p")])
        self.assertEqual(classes(report), {"suite.a": FLAKY})

    def test_regression_then_recovery_is_flaky(self):
        report = analyze_runs([run("a:p"), run("a:f"), run("a:f"), run("a:p")])
        self.assertEqual(classes(report), {"suite.a": FLAKY})

    def test_alternating_is_flaky_with_exact_rate(self):
        report = analyze_runs([run("a:p"), run("a:f"), run("a:p"), run("a:f")])
        t = report.tests[0]
        self.assertEqual(t.classification, FLAKY)
        self.assertEqual(t.pass_rate, 0.5)
        self.assertEqual(t.flip_count, 3)
        self.assertEqual(t.flakiness, 1.0)

    def test_fail_pass_fail_is_flaky(self):
        report = analyze_runs([run("a:f"), run("a:p"), run("a:f")])
        self.assertEqual(classes(report), {"suite.a": FLAKY})

    def test_pass_fail_pass_is_flaky_not_regressed(self):
        report = analyze_runs([run("a:p"), run("a:f"), run("a:p")])
        self.assertEqual(classes(report), {"suite.a": FLAKY})

    def test_pass_rate_is_exact_fraction(self):
        report = analyze_runs([run("a:p"), run("a:p"), run("a:f")])
        # 2 of 3 executed runs passed; the value must be the exact quotient.
        self.assertEqual(report.tests[0].pass_rate, 2 / 3)

    def test_absent_runs_are_not_executions(self):
        report = analyze_runs([run("a:p"), run("b:p"), run("a:p")])
        t = {x.identifier: x for x in report.tests}["suite.a"]
        self.assertEqual((t.runs_seen, t.executed_runs), (2, 2))
        self.assertEqual(t.classification, STABLE_PASS)

    def test_run_order_matters(self):
        self.assertEqual(
            classes(analyze_runs([run("a:p"), run("a:f")])), {"suite.a": NEWLY_REGRESSED}
        )
        self.assertEqual(
            classes(analyze_runs([run("a:f"), run("a:p")])), {"suite.a": FLAKY}
        )


class TestSkipped(unittest.TestCase):
    def test_skipped_runs_do_not_count_as_executions(self):
        report = analyze_runs([run("a:p"), run("a:s"), run("a:p")])
        t = report.tests[0]
        self.assertEqual(t.runs_seen, 3)
        self.assertEqual(t.executed_runs, 2)
        self.assertEqual(t.pass_rate, 1.0)
        self.assertEqual(t.classification, STABLE_PASS)

    def test_skip_between_pass_and_fail_does_not_hide_regression(self):
        report = analyze_runs([run("a:p"), run("a:s"), run("a:f")])
        self.assertEqual(classes(report), {"suite.a": NEWLY_REGRESSED})

    def test_skipped_only_test_is_never_executed_not_classified(self):
        report = analyze_runs([run("a:s"), run("a:s")])
        self.assertEqual(report.tests, ())
        self.assertEqual(report.never_executed, ("suite.a",))

    def test_skipped_only_appears_in_markdown_and_json(self):
        report = analyze_runs([run("a:s", "b:p")])
        self.assertIn("suite.a", json.loads(to_json(report))["never_executed"])
        self.assertIn("Never executed", to_markdown(report))


class TestRankingAndOutput(unittest.TestCase):
    def test_ranking_by_flakiness_then_failures_then_name(self):
        runs = [
            run("flaky:p", "stable:p", "bad:f", "reg:p"),
            run("flaky:f", "stable:p", "bad:f", "reg:f"),
            run("flaky:p", "stable:p", "bad:f", "reg:f"),
        ]
        names = [t.identifier for t in analyze_runs(runs).tests]
        self.assertEqual(names, ["suite.flaky", "suite.reg", "suite.bad", "suite.stable"])

    def test_p95_nearest_rank(self):
        durations = [float(i) for i in range(1, 21)]  # 1..20
        runs = [run(f"a:p:{d}") for d in durations]
        self.assertEqual(analyze_runs(runs).tests[0].duration_p95, 19.0)

    def test_p95_single_value(self):
        self.assertEqual(analyze_runs([run("a:p:2.5")]).tests[0].duration_p95, 2.5)

    def test_json_is_sorted_and_deterministic(self):
        runs = [run("b:p", "a:f"), run("b:f", "a:f")]
        first = to_json(analyze_runs(runs))
        self.assertEqual(first, to_json(analyze_runs(runs)))
        data = json.loads(first)
        self.assertEqual(data["runs_analyzed"], 2)
        self.assertEqual([t["identifier"] for t in data["tests"]], ["suite.b", "suite.a"])
        self.assertEqual(list(data["tests"][0]), sorted(data["tests"][0]))

    def test_markdown_table_ranked_and_escaped(self):
        xml = '<testsuite><testcase classname="x" name="a|b" time="1"><failure/></testcase></testsuite>'
        md = to_markdown(analyze_runs([xml, xml]))
        self.assertIn("| 1 | x.a\\|b | stable_fail | 0/2 | 2 |", md)
        self.assertLess(md.index("| 1 |"), len(md))

    def test_classify_runs_accepts_parsed_cases(self):
        report = classify_runs([[JUnitCase("t", "passed", 1.0)], [JUnitCase("t", "failed", 1.0)]])
        self.assertEqual(report.tests[0].classification, NEWLY_REGRESSED)


if __name__ == "__main__":
    unittest.main()
