import json
import unittest

from repo_ready.junit_flakiness_d26o7a_194 import (
    FLAKY,
    NEWLY_REGRESSED,
    STABLE_FAIL,
    STABLE_PASS,
    CaseResult,
    aggregate_runs,
    parse_junit_xml,
    report_to_json,
    report_to_markdown,
)


def case(identifier, status, duration=None):
    return CaseResult(identifier=identifier, status=status, duration=duration)


def classify(runs):
    report = aggregate_runs(runs)
    return {t.identifier: t for t in report.tests}


def xml_suite(*cases):
    body = "".join(cases)
    return f'<?xml version="1.0"?><testsuites><testsuite name="s">{body}</testsuite></testsuites>'


OK = '<testcase classname="pkg.a" name="{name}" time="{time}"/>'
FAIL = '<testcase classname="pkg.a" name="{name}" time="{time}"><failure message="x">secret</failure></testcase>'
SKIP = '<testcase classname="pkg.a" name="{name}"><skipped/></testcase>'


class TestParseJunit(unittest.TestCase):
    def test_parses_statuses_and_durations_in_document_order(self):
        xml = xml_suite(
            OK.format(name="t1", time="0.5"),
            FAIL.format(name="t2", time="1.25"),
            SKIP.format(name="t3"),
        )
        cases = parse_junit_xml(xml)
        self.assertEqual(
            cases,
            (
                case("pkg.a.t1", "passed", 0.5),
                case("pkg.a.t2", "failed", 1.25),
                case("pkg.a.t3", "skipped", None),
            ),
        )

    def test_rejects_doctype_before_root(self):
        xml = '<!DOCTYPE testsuites [<!ENTITY x "y">]><testsuites/>'
        with self.assertRaises(ValueError):
            parse_junit_xml(xml)

    def test_rejects_entity_declaration_anywhere(self):
        xml = (
            '<?xml version="1.0"?><!-- <!ENTITY a "b"> -->'
            '<testsuites><testsuite name="s"/></testsuites>'
        )
        with self.assertRaises(ValueError):
            parse_junit_xml(xml)

    def test_rejects_entity_reference_expansion_payload(self):
        xml = (
            '<?xml version="1.0"?><testsuites><testsuite name="&xxe;">'
            "</testsuite></testsuites>"
        )
        with self.assertRaises(ValueError):
            parse_junit_xml(xml)

    def test_rejects_malformed_xml_without_echoing_content(self):
        with self.assertRaises(ValueError) as ctx:
            parse_junit_xml("<testsuites><testcase name='hunter2'></testsuites")
        self.assertNotIn("hunter2", str(ctx.exception))

    def test_rejects_non_string_input(self):
        with self.assertRaises(TypeError):
            parse_junit_xml(b"<testsuites/>")

    def test_rejects_negative_time(self):
        with self.assertRaises(ValueError):
            parse_junit_xml(xml_suite(OK.format(name="t", time="-1")))


class TestMultiRunTransitions(unittest.TestCase):
    def test_stable_pass_when_every_run_passes(self):
        runs = [[case("a", "passed")], [case("a", "passed")]]
        self.assertEqual(classify(runs)["a"].classification, STABLE_PASS)

    def test_stable_fail_when_every_run_fails(self):
        runs = [[case("a", "failed")], [case("a", "failed")]]
        self.assertEqual(classify(runs)["a"].classification, STABLE_FAIL)

    def test_newly_regressed_on_pass_to_fail_transition(self):
        runs = [[case("a", "passed")], [case("a", "passed")], [case("a", "failed")]]
        self.assertEqual(classify(runs)["a"].classification, NEWLY_REGRESSED)

    def test_fail_then_pass_is_flaky_not_regressed(self):
        runs = [[case("a", "failed")], [case("a", "passed")]]
        self.assertEqual(classify(runs)["a"].classification, FLAKY)

    def test_pass_fail_pass_is_flaky(self):
        runs = [[case("a", "passed")], [case("a", "failed")], [case("a", "passed")]]
        self.assertEqual(classify(runs)["a"].classification, FLAKY)

    def test_regression_after_earlier_flakiness_is_flaky(self):
        runs = [
            [case("a", "passed")],
            [case("a", "failed")],
            [case("a", "passed")],
            [case("a", "failed")],
        ]
        self.assertEqual(classify(runs)["a"].classification, FLAKY)

    def test_exact_pass_rate_and_scores(self):
        runs = [[case("a", "passed")], [case("a", "failed")], [case("a", "passed")]]
        t = classify(runs)["a"]
        self.assertEqual((t.passed_runs, t.failed_runs, t.executed_runs), (2, 1, 3))
        self.assertEqual(t.pass_rate, 2 / 3)
        self.assertEqual(t.flakiness_score, 2 / 3)

    def test_missing_test_in_run_is_not_counted_as_run(self):
        runs = [[case("a", "passed")], [], [case("a", "passed")]]
        t = classify(runs)["a"]
        self.assertEqual(t.runs, 2)

    def test_duplicate_identifier_in_one_run_fails_if_any_failed(self):
        runs = [[case("a", "passed"), case("a", "failed")]]
        t = classify(runs)["a"]
        self.assertEqual((t.passed_runs, t.failed_runs), (0, 1))

    def test_p95_duration_nearest_rank(self):
        durations = [float(i) for i in range(1, 21)]  # 1..20
        runs = [[case("a", "passed", d)] for d in durations]
        self.assertEqual(classify(runs)["a"].duration_p95, 19.0)

    def test_p95_none_without_durations(self):
        runs = [[case("a", "passed")]]
        self.assertIsNone(classify(runs)["a"].duration_p95)


class TestSkippedTests(unittest.TestCase):
    def test_skipped_runs_excluded_from_pass_rate(self):
        runs = [[case("a", "passed")], [case("a", "skipped")], [case("a", "passed")]]
        t = classify(runs)["a"]
        self.assertEqual(t.skipped_runs, 1)
        self.assertEqual(t.executed_runs, 2)
        self.assertEqual(t.pass_rate, 1.0)
        self.assertEqual(t.classification, STABLE_PASS)

    def test_skip_between_pass_and_fail_still_regresses(self):
        runs = [[case("a", "passed")], [case("a", "skipped")], [case("a", "failed")]]
        self.assertEqual(classify(runs)["a"].classification, NEWLY_REGRESSED)

    def test_always_skipped_test_is_not_classified(self):
        runs = [[case("a", "skipped")], [case("a", "skipped")]]
        report = aggregate_runs(runs)
        self.assertEqual(report.tests, ())
        self.assertEqual(report.never_executed, ("a",))

    def test_skipped_durations_ignored_for_p95(self):
        runs = [[case("a", "skipped", 99.0)], [case("a", "passed", 1.0)]]
        self.assertEqual(classify(runs)["a"].duration_p95, 1.0)


class TestEmptySuites(unittest.TestCase):
    def test_empty_xml_text_yields_no_cases(self):
        self.assertEqual(parse_junit_xml("   \n"), ())

    def test_suite_without_testcases_yields_no_cases(self):
        self.assertEqual(parse_junit_xml(xml_suite()), ())

    def test_no_runs_produces_empty_report(self):
        report = aggregate_runs([])
        self.assertEqual(report.run_count, 0)
        self.assertEqual(report.tests, ())

    def test_runs_without_cases_still_counted_as_runs(self):
        report = aggregate_runs([[], []])
        self.assertEqual(report.run_count, 2)
        self.assertEqual(report.tests, ())
        self.assertEqual(report.never_executed, ())

    def test_empty_report_renders(self):
        self.assertIn("0 runs", report_to_markdown(aggregate_runs([])))
        self.assertEqual(json.loads(report_to_json(aggregate_runs([]))),
                         {"run_count": 0, "never_executed": [], "tests": []})


class TestDeterministicOutput(unittest.TestCase):
    def setUp(self):
        self.runs = [
            [case("b.stable", "passed", 0.2), case("a.flaky", "passed", 0.1),
             case("c.fail", "failed", 0.3), case("d.reg", "passed", 0.4)],
            [case("b.stable", "passed", 0.2), case("a.flaky", "failed", 0.1),
             case("c.fail", "failed", 0.3), case("d.reg", "passed", 0.4)],
            [case("b.stable", "passed", 0.2), case("a.flaky", "passed", 0.1),
             case("c.fail", "failed", 0.3), case("d.reg", "failed", 0.4)],
        ]

    def test_json_is_sorted_and_stable(self):
        text = report_to_json(aggregate_runs(self.runs))
        data = json.loads(text)
        self.assertEqual([t["identifier"] for t in data["tests"]],
                         ["a.flaky", "b.stable", "c.fail", "d.reg"])
        self.assertEqual(text, report_to_json(aggregate_runs(self.runs)))

    def test_markdown_ranked_by_flakiness_then_failures(self):
        lines = report_to_markdown(aggregate_runs(self.runs)).splitlines()
        rows = [l for l in lines if l.startswith("| ") and "Rank" not in l and "---" not in l]
        names = [r.split("|")[2].strip() for r in rows]
        self.assertEqual(names, ["a.flaky", "d.reg", "c.fail", "b.stable"])

    def test_markdown_escapes_pipes(self):
        runs = [[case("a|b", "passed")], [case("a|b", "failed")]]
        md = report_to_markdown(aggregate_runs(runs))
        self.assertIn("a\\|b", md)


if __name__ == "__main__":
    unittest.main()
