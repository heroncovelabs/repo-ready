import json
import unittest

from repo_ready.junit_flakiness_d25o6a_182 import (
    FLAKY,
    NEWLY_REGRESSED,
    STABLE_FAIL,
    STABLE_PASS,
    CaseResult,
    analyze_junit_reports,
    analyze_runs,
    parse_junit_xml,
    report_to_json,
    report_to_markdown,
)


def suite(*cases: str) -> str:
    return '<?xml version="1.0"?>\n<testsuites><testsuite name="s">' + "".join(cases) + "</testsuite></testsuites>"


def ok(name: str, time: str = "0.1") -> str:
    return f'<testcase classname="pkg" name="{name}" time="{time}"/>'


def bad(name: str, time: str = "0.1") -> str:
    return f'<testcase classname="pkg" name="{name}" time="{time}"><failure message="x"/></testcase>'


def skip(name: str) -> str:
    return f'<testcase classname="pkg" name="{name}"><skipped/></testcase>'


def classify_seq(*statuses: str) -> str:
    """Classify one test whose per-run status sequence is given ('p','f','s')."""
    mapping = {"p": "passed", "f": "failed", "s": "skipped"}
    runs = [[CaseResult("t", mapping[s], 1.0)] for s in statuses]
    report = analyze_runs(runs)
    if report.not_executed:
        return "not_executed"
    return report.tests[0].classification


class TestXmlParsing(unittest.TestCase):
    def test_parses_passed_failed_skipped_with_durations(self):
        results = parse_junit_xml(
            suite(ok("a", "0.5"), bad("b", "1.5"), skip("c"))
        )
        self.assertEqual(
            [(r.identifier, r.status, r.duration) for r in results],
            [
                ("pkg.a", "passed", 0.5),
                ("pkg.b", "failed", 1.5),
                ("pkg.c", "skipped", None),
            ],
        )

    def test_empty_suite_yields_no_results(self):
        self.assertEqual(parse_junit_xml("<testsuites><testsuite name='e'/></testsuites>"), ())

    def test_empty_document_yields_no_results(self):
        self.assertEqual(parse_junit_xml("   \n"), ())

    def test_doctype_is_rejected(self):
        with self.assertRaises(ValueError):
            parse_junit_xml('<?xml version="1.0"?><!DOCTYPE testsuites><testsuites/>')

    def test_internal_entity_declaration_is_rejected(self):
        payload = (
            '<?xml version="1.0"?><!DOCTYPE t [<!ENTITY a "boom">]>'
            "<testsuites><testcase name='x'>&a;</testcase></testsuites>"
        )
        with self.assertRaises(ValueError):
            parse_junit_xml(payload)

    def test_entity_marker_after_prolog_is_rejected(self):
        payload = "<testsuites><!-- x --><!ENTITY e 'v'><testcase name='x'/></testsuites>"
        with self.assertRaises(ValueError):
            parse_junit_xml(payload)

    def test_external_entity_doctype_is_rejected_case_insensitively(self):
        payload = '<!doctype testsuites [<!entity x SYSTEM "file:///etc/passwd">]><testsuites/>'
        with self.assertRaises(ValueError):
            parse_junit_xml(payload)

    def test_malformed_xml_error_hides_content(self):
        with self.assertRaises(ValueError) as ctx:
            parse_junit_xml("<testsuites><testcase name='secret-token-123'")
        self.assertNotIn("secret-token-123", str(ctx.exception))

    def test_non_string_input_raises_type_error(self):
        with self.assertRaises(TypeError):
            parse_junit_xml(b"<testsuites/>")


class TestMultiRunClassification(unittest.TestCase):
    def test_always_passing_is_stable_pass(self):
        self.assertEqual(classify_seq("p", "p", "p"), STABLE_PASS)

    def test_always_failing_is_stable_fail(self):
        self.assertEqual(classify_seq("f", "f"), STABLE_FAIL)

    def test_single_transition_to_failure_is_newly_regressed(self):
        self.assertEqual(classify_seq("p", "p", "f", "f"), NEWLY_REGRESSED)

    def test_pass_then_fail_on_first_later_run_is_newly_regressed(self):
        self.assertEqual(classify_seq("p", "f"), NEWLY_REGRESSED)

    def test_alternating_outcomes_are_flaky(self):
        self.assertEqual(classify_seq("p", "f", "p", "f"), FLAKY)

    def test_fail_then_recover_is_flaky_not_regressed(self):
        self.assertEqual(classify_seq("f", "p"), FLAKY)

    def test_regression_then_recovery_is_flaky(self):
        self.assertEqual(classify_seq("p", "f", "f", "p"), FLAKY)

    def test_multiple_regressions_are_flaky(self):
        self.assertEqual(classify_seq("p", "f", "p", "f", "f"), FLAKY)

    def test_skipped_runs_are_ignored_for_transitions(self):
        self.assertEqual(classify_seq("p", "s", "f"), NEWLY_REGRESSED)

    def test_all_skipped_is_not_executed(self):
        self.assertEqual(classify_seq("s", "s"), "not_executed")

    def test_skipped_run_counted_but_excluded_from_rate(self):
        runs = [
            [CaseResult("t", "passed")],
            [CaseResult("t", "skipped")],
            [CaseResult("t", "failed")],
            [CaseResult("t", "passed")],
        ]
        entry = analyze_runs(runs).tests[0]
        self.assertEqual(entry.skipped_runs, 1)
        self.assertEqual(entry.executed_runs, 3)
        self.assertEqual(entry.pass_rate_fraction, "2/3")

    def test_test_missing_from_some_runs_uses_only_present_runs(self):
        runs = [
            [CaseResult("a", "passed")],
            [CaseResult("b", "failed")],
            [CaseResult("a", "failed")],
        ]
        report = analyze_runs(runs)
        by_id = {t.identifier: t for t in report.tests}
        self.assertEqual(by_id["a"].executed_runs, 2)
        self.assertEqual(by_id["a"].classification, NEWLY_REGRESSED)
        self.assertEqual(by_id["b"].classification, STABLE_FAIL)

    def test_duplicate_case_in_one_run_fails_if_any_report_failed(self):
        runs = [[CaseResult("t", "passed"), CaseResult("t", "failed")]]
        self.assertEqual(analyze_runs(runs).tests[0].classification, STABLE_FAIL)

    def test_empty_runs_produce_empty_report(self):
        report = analyze_runs([[], []])
        self.assertEqual(report.run_count, 2)
        self.assertEqual(report.tests, ())
        self.assertEqual(report.not_executed, ())

    def test_no_runs_produce_empty_report(self):
        report = analyze_runs([])
        self.assertEqual(report.run_count, 0)
        self.assertEqual(report.tests, ())

    def test_exact_pass_rate_and_duration_p95(self):
        # durations 1..20 (one per run); run 0 fails with duration 0.5
        runs = [[CaseResult("t", "passed", float(d))] for d in range(1, 21)]
        runs[0] = [CaseResult("t", "failed", 0.5)]
        entry = analyze_runs(runs).tests[0]
        self.assertEqual(entry.pass_rate_fraction, "19/20")
        self.assertEqual(entry.pass_rate, 0.95)
        # sorted samples: 0.5, 2..20 (20 values); nearest rank ceil(0.95*20)=19 -> 19.0
        self.assertEqual(entry.duration_p95, 19.0)

    def test_p95_none_without_durations(self):
        runs = [[CaseResult("t", "passed")], [CaseResult("t", "passed")]]
        self.assertIsNone(analyze_runs(runs).tests[0].duration_p95)

    def test_analyze_junit_reports_end_to_end(self):
        report = analyze_junit_reports(
            [suite(ok("a"), bad("b")), suite(ok("a"), ok("b")), suite(bad("a"), ok("b"))]
        )
        by_id = {t.identifier: t for t in report.tests}
        # a: pass, pass, fail -> one transition ending in failure
        self.assertEqual(by_id["pkg.a"].classification, NEWLY_REGRESSED)
        # b: fail, pass, pass -> recovery, not a regression
        self.assertEqual(by_id["pkg.b"].classification, FLAKY)


class TestTriageOutput(unittest.TestCase):
    def _report(self):
        return analyze_junit_reports(
            [
                suite(ok("steady"), bad("broken"), ok("wobbly")),
                suite(ok("steady"), bad("broken"), bad("wobbly")),
                suite(ok("steady"), bad("broken"), ok("wobbly")),
            ]
        )

    def test_json_is_deterministic_and_sorted(self):
        report = self._report()
        first = report_to_json(report)
        self.assertEqual(first, report_to_json(report))
        payload = json.loads(first)
        self.assertEqual(
            [t["identifier"] for t in payload["tests"]],
            sorted(t["identifier"] for t in payload["tests"]),
        )
        keys = list(payload["tests"][0].keys())
        self.assertEqual(keys, sorted(keys))

    def test_json_contains_exact_rates_and_p95(self):
        payload = json.loads(report_to_json(self._report()))
        wobbly = next(t for t in payload["tests"] if t["identifier"] == "pkg.wobbly")
        self.assertEqual(wobbly["classification"], FLAKY)
        self.assertEqual(wobbly["pass_rate_fraction"], "2/3")
        self.assertEqual(wobbly["duration_p95"], 0.1)

    def test_markdown_ranks_by_flakiness_then_failures(self):
        md = report_to_markdown(self._report())
        rows = [line for line in md.splitlines() if line.startswith("| ") and "pkg." in line]
        self.assertIn("pkg.wobbly", rows[0])
        self.assertIn("pkg.broken", rows[1])
        self.assertIn("pkg.steady", rows[2])
        self.assertIn("stable_pass", rows[2])

    def test_markdown_lists_not_executed_tests(self):
        report = analyze_junit_reports([suite(skip("only_skipped")), suite(skip("only_skipped"))])
        md = report_to_markdown(report)
        self.assertIn("Not executed", md)
        self.assertIn("- pkg.only_skipped", md)

    def test_markdown_empty_report(self):
        self.assertIn("No executed tests.", report_to_markdown(analyze_runs([])))

    def test_json_empty_suites(self):
        payload = json.loads(report_to_json(analyze_junit_reports(["<testsuites/>"])))
        self.assertEqual(payload, {"not_executed": [], "run_count": 1, "tests": []})


if __name__ == "__main__":
    unittest.main()
