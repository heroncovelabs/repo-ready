import json
import unittest

from repo_ready.junit_flakiness_d25o6b_031 import (
    FLAKY,
    NEWLY_REGRESSED,
    STABLE_FAIL,
    STABLE_PASS,
    CaseResult,
    analyze_case_runs,
    analyze_junit_runs,
    parse_junit_run,
    report_to_json,
    report_to_markdown,
)


def run_xml(**statuses: str) -> str:
    """Build one JUnit run; values are 'p' (pass), 'f' (fail), 's' (skip)."""
    cases = []
    for name, code in statuses.items():
        if code == "f":
            body = '<failure message="x">secret-token</failure>'
        elif code == "s":
            body = '<skipped message="later"/>'
        else:
            body = ""
        cases.append(
            f'<testcase classname="pkg.mod" name="{name}" time="0.5">{body}</testcase>'
        )
    return '<?xml version="1.0"?><testsuites><testsuite name="u">' + "".join(cases) + "</testsuite></testsuites>"


def classify(*outcomes: str):
    """Classify one test over runs; outcomes are 'p', 'f' or 's' (absent = None)."""
    runs = []
    for code in outcomes:
        if code is None:
            runs.append([])
        else:
            status = {"p": "passed", "f": "failed", "s": "skipped"}[code]
            runs.append([CaseResult("t", status, 1.0)])
    report = analyze_case_runs(runs)
    return report.tests[0] if report.tests else None


class TestXmlParsing(unittest.TestCase):
    def test_parses_statuses_and_durations(self) -> None:
        cases = parse_junit_run(run_xml(a="p", b="f", c="s"))
        self.assertEqual([c.status for c in cases], ["passed", "failed", "skipped"])
        self.assertEqual([c.identifier for c in cases], ["pkg.mod.a", "pkg.mod.b", "pkg.mod.c"])
        self.assertEqual([c.duration for c in cases], [0.5, 0.5, 0.5])

    def test_rejects_doctype(self) -> None:
        xml = '<?xml version="1.0"?><!DOCTYPE testsuites><testsuites/>'
        with self.assertRaises(ValueError):
            parse_junit_run(xml)

    def test_rejects_doctype_with_internal_subset_even_when_not_in_prolog_start(self) -> None:
        xml = '<?xml version="1.0"?>\n<!-- c -->\n<!DOCTYPE x [<!ENTITY a "b">]><x/>'
        with self.assertRaises(ValueError):
            parse_junit_run(xml)

    def test_rejects_entity_declaration_fail_closed(self) -> None:
        xml = (
            '<testsuites><!ENTITY xxe "boom"><testsuite>'
            '<testcase name="a">&xxe;</testcase></testsuite></testsuites>'
        )
        with self.assertRaises(ValueError):
            parse_junit_run(xml)

    def test_rejects_external_entity_reference(self) -> None:
        xml = '<!DOCTYPE t [<!ENTITY x SYSTEM "file:///etc/passwd">]><t>&x;</t>'
        with self.assertRaises(ValueError) as ctx:
            parse_junit_run(xml)
        self.assertNotIn("passwd", str(ctx.exception))

    def test_rejects_invalid_time_attribute(self) -> None:
        xml = '<testsuites><testsuite><testcase name="a" time="-1"/></testsuite></testsuites>'
        with self.assertRaises(ValueError):
            parse_junit_run(xml)

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            parse_junit_run(b"<x/>")  # type: ignore[arg-type]


class TestEmptySuites(unittest.TestCase):
    def test_empty_testsuites_document_yields_no_cases(self) -> None:
        self.assertEqual(parse_junit_run("<testsuites/>"), ())

    def test_blank_document_yields_no_cases(self) -> None:
        self.assertEqual(parse_junit_run("   \n"), ())

    def test_suite_without_testcases_contributes_no_tests(self) -> None:
        report = analyze_junit_runs(
            ['<testsuites><testsuite name="e" tests="0"/></testsuites>']
        )
        self.assertEqual(report.run_count, 1)
        self.assertEqual(report.tests, ())
        self.assertEqual(report.unexecuted_tests, 0)

    def test_no_runs_yields_empty_report(self) -> None:
        report = analyze_junit_runs([])
        self.assertEqual(report.run_count, 0)
        self.assertEqual(report.tests, ())
        self.assertEqual(json.loads(report_to_json(report))["tests"], [])


class TestSkippedTests(unittest.TestCase):
    def test_skipped_runs_are_not_counted_as_executed(self) -> None:
        t = classify("p", "s", "p")
        self.assertEqual(t.classification, STABLE_PASS)
        self.assertEqual(t.runs_seen, 3)
        self.assertEqual(t.runs_executed, 2)
        self.assertEqual(t.pass_rate, 1.0)

    def test_skip_between_pass_and_fail_does_not_create_transition(self) -> None:
        t = classify("p", "s", "f")
        self.assertEqual(t.classification, NEWLY_REGRESSED)
        # Only one executed pair (p,f): the skipped run adds no transition.
        self.assertEqual(t.flakiness, 1.0)

    def test_all_skipped_test_is_unexecuted_not_classified(self) -> None:
        report = analyze_case_runs([[CaseResult("t", "skipped")], [CaseResult("t", "skipped")]])
        self.assertEqual(report.tests, ())
        self.assertEqual(report.unexecuted_tests, 1)

    def test_absent_runs_are_ignored_for_rates(self) -> None:
        t = classify("p", None, "p", None)
        self.assertEqual(t.runs_seen, 2)
        self.assertEqual(t.runs_executed, 2)
        self.assertEqual(t.classification, STABLE_PASS)


class TestMultiRunTransitions(unittest.TestCase):
    def test_always_pass_is_stable_pass(self) -> None:
        t = classify("p", "p", "p")
        self.assertEqual(t.classification, STABLE_PASS)
        self.assertEqual(t.pass_rate, 1.0)
        self.assertEqual(t.flakiness, 0.0)

    def test_always_fail_is_stable_fail(self) -> None:
        t = classify("f", "f")
        self.assertEqual(t.classification, STABLE_FAIL)
        self.assertEqual(t.pass_rate, 0.0)
        self.assertEqual(t.failed, 2)

    def test_pass_then_fail_tail_is_newly_regressed(self) -> None:
        t = classify("p", "p", "f", "f")
        self.assertEqual(t.classification, NEWLY_REGRESSED)
        self.assertEqual(t.passed, 2)
        self.assertEqual(t.failed, 2)
        self.assertEqual(t.pass_rate, 0.5)

    def test_single_latest_failure_after_passes_is_newly_regressed(self) -> None:
        self.assertEqual(classify("p", "p", "p", "f").classification, NEWLY_REGRESSED)

    def test_fail_then_pass_is_flaky_not_regression(self) -> None:
        # Starts failing and recovers: not a pass-to-fail regression.
        self.assertEqual(classify("f", "p").classification, FLAKY)

    def test_pass_fail_pass_is_flaky(self) -> None:
        t = classify("p", "f", "p")
        self.assertEqual(t.classification, FLAKY)
        self.assertEqual(t.flakiness, 1.0)

    def test_recovery_after_regression_is_flaky(self) -> None:
        self.assertEqual(classify("p", "f", "f", "p").classification, FLAKY)

    def test_flakiness_is_transitions_over_adjacent_pairs(self) -> None:
        # p,f,p,p,f -> transitions: 3 over 4 adjacent pairs.
        t = classify("p", "f", "p", "p", "f")
        self.assertEqual(t.classification, FLAKY)
        self.assertEqual(t.flakiness, 3 / 4)

    def test_pass_rate_is_exact_fraction(self) -> None:
        t = classify("p", "f", "p")
        self.assertEqual(t.pass_rate, 2 / 3)

    def test_duplicate_identifier_in_one_run_fails_if_any_fails(self) -> None:
        runs = [
            [CaseResult("t", "passed", 1.0), CaseResult("t", "failed", 1.0)],
            [CaseResult("t", "passed", 1.0)],
        ]
        t = analyze_case_runs(runs).tests[0]
        self.assertEqual(t.runs_executed, 2)
        self.assertEqual(t.failed, 1)
        self.assertEqual(t.classification, FLAKY)


class TestDurationP95(unittest.TestCase):
    def test_nearest_rank_p95(self) -> None:
        runs = [[CaseResult("t", "passed", float(i))] for i in range(1, 21)]
        t = analyze_case_runs(runs).tests[0]
        self.assertEqual(t.duration_p95, 19.0)

    def test_p95_of_single_sample(self) -> None:
        t = analyze_case_runs([[CaseResult("t", "passed", 2.5)]]).tests[0]
        self.assertEqual(t.duration_p95, 2.5)

    def test_missing_durations_give_none(self) -> None:
        t = analyze_case_runs([[CaseResult("t", "passed", None)]]).tests[0]
        self.assertIsNone(t.duration_p95)


class TestRankingAndRendering(unittest.TestCase):
    def setUp(self) -> None:
        self.docs = [
            run_xml(stable="p", broken="f", flip="p", reg="p"),
            run_xml(stable="p", broken="f", flip="f", reg="f"),
            run_xml(stable="p", broken="f", flip="p", reg="f"),
        ]

    def test_ranked_by_flakiness_then_failures_then_name(self) -> None:
        report = analyze_junit_runs(self.docs)
        names = [t.identifier for t in report.tests]
        self.assertEqual(names[0], "pkg.mod.flip")
        self.assertEqual(names[-1], "pkg.mod.stable")
        # flip (1.0) > reg (0.5) > broken (0.0, 3 failures) > stable (0.0, 0 failures)
        self.assertEqual(names, ["pkg.mod.flip", "pkg.mod.reg", "pkg.mod.broken", "pkg.mod.stable"])

    def test_json_is_deterministic_and_sorted(self) -> None:
        first = report_to_json(analyze_junit_runs(self.docs))
        second = report_to_json(analyze_junit_runs(self.docs))
        self.assertEqual(first, second)
        data = json.loads(first)
        self.assertEqual(list(data.keys()), sorted(data.keys()))
        self.assertEqual(data["counts"][STABLE_FAIL], 1)
        self.assertEqual(data["counts"][NEWLY_REGRESSED], 1)
        self.assertEqual(data["counts"][FLAKY], 1)
        self.assertEqual(data["counts"][STABLE_PASS], 1)

    def test_markdown_table_ranked_and_deterministic(self) -> None:
        md = report_to_markdown(analyze_junit_runs(self.docs))
        self.assertEqual(md, report_to_markdown(analyze_junit_runs(self.docs)))
        rows = [line for line in md.splitlines() if line.startswith("| ") and "---" not in line]
        self.assertIn("pkg.mod.flip", rows[1])
        self.assertIn("| 1 |", rows[1])
        self.assertIn("pkg.mod.stable", rows[-1])

    def test_markdown_escapes_pipes_in_identifiers(self) -> None:
        report = analyze_case_runs([[CaseResult("a|b", "passed", 1.0)]])
        self.assertIn("a\\|b", report_to_markdown(report))


if __name__ == "__main__":
    unittest.main()
