import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d25o6b_055 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    CaseResult,
    JUnitParseError,
    UnsafeXMLError,
    aggregate_runs,
    parse_junit_xml,
    render_json,
    render_markdown,
)


def R(identifier, status, duration=0.0):
    return CaseResult(identifier, status, duration)


def suite(*cases):
    body = "".join(cases)
    return f'<?xml version="1.0"?><testsuites><testsuite name="s">{body}</testsuite></testsuites>'


def case(name, status="ok", time=None, classname="pkg.mod"):
    t = f' time="{time}"' if time is not None else ""
    head = f'<testcase classname="{classname}" name="{name}"{t}'
    if status == "ok":
        return head + "/>"
    if status == "skipped":
        return head + '><skipped message="x"/></testcase>'
    if status == "failed":
        return head + '><failure message="boom">trace</failure></testcase>'
    if status == "error":
        return head + '><error type="E">trace</error></testcase>'
    raise AssertionError(status)


class ParseJUnitTests(unittest.TestCase):
    def test_parses_statuses_identifiers_and_durations(self):
        xml = suite(
            case("test_ok", time="0.5"),
            case("test_fail", "failed", time="1.25"),
            case("test_err", "error"),
            case("test_skip", "skipped", time="0"),
        )
        results = parse_junit_xml(xml)
        self.assertEqual(
            results,
            (
                R("pkg.mod.test_ok", PASSED, 0.5),
                R("pkg.mod.test_fail", FAILED, 1.25),
                R("pkg.mod.test_err", FAILED, 0.0),
                R("pkg.mod.test_skip", SKIPPED, 0.0),
            ),
        )

    def test_bare_testsuite_root_and_missing_classname(self):
        xml = '<testsuite><testcase name="top" time="2"/></testsuite>'
        self.assertEqual(parse_junit_xml(xml), (R("top", PASSED, 2.0),))

    def test_accepts_bytes(self):
        xml = suite(case("a")).encode("utf-8")
        self.assertEqual(parse_junit_xml(xml), (R("pkg.mod.a", PASSED, 0.0),))

    def test_empty_testsuite_yields_no_results(self):
        self.assertEqual(parse_junit_xml("<testsuites><testsuite/></testsuites>"), ())
        self.assertEqual(parse_junit_xml('<testsuite name="none"/>'), ())
        self.assertEqual(parse_junit_xml("<testsuites/>"), ())

    def test_rejects_doctype(self):
        xml = '<?xml version="1.0"?><!DOCTYPE testsuites [<!ENTITY x "y">]><testsuites/>'
        with self.assertRaises(UnsafeXMLError):
            parse_junit_xml(xml)

    def test_rejects_doctype_with_external_system_reference(self):
        xml = '<!DOCTYPE testsuites SYSTEM "http://example.invalid/x.dtd"><testsuites/>'
        with self.assertRaises(UnsafeXMLError):
            parse_junit_xml(xml)

    def test_rejects_entity_declaration_without_doctype_keyword_case(self):
        xml = '<!doctype testsuites><testsuites/>'
        with self.assertRaises(UnsafeXMLError):
            parse_junit_xml(xml)

    def test_rejects_entity_reference_payload(self):
        xml = (
            '<?xml version="1.0"?><testsuites><testsuite>'
            '<testcase name="&xxe;"/></testsuite></testsuites>'
        )
        # Undefined entity: rejected as malformed, never expanded.
        with self.assertRaises(JUnitParseError):
            parse_junit_xml(xml)

    def test_rejects_entity_declaration_in_bytes_utf16(self):
        xml = '<!DOCTYPE testsuites [<!ENTITY a "b">]><testsuites/>'
        data = xml.encode("utf-16")  # BOM + UTF-16 payload
        with self.assertRaises(UnsafeXMLError):
            parse_junit_xml(data)

    def test_rejects_malformed_xml_and_unknown_root(self):
        with self.assertRaises(JUnitParseError):
            parse_junit_xml("<testsuites>")
        with self.assertRaises(JUnitParseError):
            parse_junit_xml("<html/>")

    def test_rejects_invalid_time(self):
        with self.assertRaises(JUnitParseError):
            parse_junit_xml(suite(case("a", time="soon")))
        with self.assertRaises(JUnitParseError):
            parse_junit_xml(suite(case("a", time="-1")))


class AggregateTransitionTests(unittest.TestCase):
    def classify(self, *statuses):
        runs = [[R("t", s, 1.0)] for s in statuses]
        report = aggregate_runs(runs)
        self.assertEqual(len(report.entries), 1)
        return report.entries[0]

    def test_stable_pass(self):
        entry = self.classify(PASSED, PASSED, PASSED)
        self.assertEqual(entry.category, STABLE_PASS)
        self.assertEqual(entry.pass_rate, Fraction(1))
        self.assertEqual(entry.flakiness, Fraction(0))

    def test_stable_fail(self):
        entry = self.classify(FAILED, FAILED)
        self.assertEqual(entry.category, STABLE_FAIL)
        self.assertEqual(entry.pass_rate, Fraction(0))

    def test_newly_regressed_pass_then_persistent_failure(self):
        entry = self.classify(PASSED, PASSED, FAILED, FAILED)
        self.assertEqual(entry.category, NEWLY_REGRESSED)
        self.assertEqual(entry.pass_rate, Fraction(2, 4))
        self.assertEqual(entry.flakiness, Fraction(1, 3))

    def test_flaky_when_status_flips_back_to_pass(self):
        entry = self.classify(PASSED, FAILED, PASSED)
        self.assertEqual(entry.category, FLAKY)
        self.assertEqual(entry.flakiness, Fraction(1))
        self.assertEqual(entry.pass_rate, Fraction(2, 3))

    def test_flaky_when_failure_is_followed_by_recovery(self):
        # Failing first then passing is a flip, not a regression.
        entry = self.classify(FAILED, PASSED, PASSED)
        self.assertEqual(entry.category, FLAKY)
        self.assertEqual(entry.flakiness, Fraction(1, 2))

    def test_flaky_when_regression_recovers_then_fails_again(self):
        entry = self.classify(PASSED, FAILED, PASSED, FAILED)
        self.assertEqual(entry.category, FLAKY)

    def test_single_execution_has_zero_flakiness(self):
        entry = self.classify(FAILED)
        self.assertEqual(entry.category, STABLE_FAIL)
        self.assertEqual(entry.flakiness, Fraction(0))

    def test_test_missing_from_some_runs_only_counts_executions(self):
        runs = [
            [R("a", PASSED)],
            [R("b", FAILED)],
            [R("a", FAILED)],
        ]
        report = aggregate_runs(runs)
        by_id = {e.identifier: e for e in report.entries}
        self.assertEqual(by_id["a"].category, NEWLY_REGRESSED)
        self.assertEqual(by_id["a"].runs_seen, 2)
        self.assertEqual(by_id["b"].category, STABLE_FAIL)
        self.assertEqual(by_id["b"].runs_seen, 1)
        self.assertEqual(report.runs, 3)


class SkippedTests(unittest.TestCase):
    def test_skipped_results_do_not_count_toward_pass_rate(self):
        runs = [[R("t", PASSED)], [R("t", SKIPPED)], [R("t", PASSED)]]
        entry = aggregate_runs(runs).entries[0]
        self.assertEqual(entry.category, STABLE_PASS)
        self.assertEqual(entry.executed, 2)
        self.assertEqual(entry.skipped, 1)
        self.assertEqual(entry.pass_rate, Fraction(1))

    def test_skip_between_pass_and_fail_still_counts_as_regression(self):
        runs = [[R("t", PASSED)], [R("t", SKIPPED)], [R("t", FAILED)]]
        entry = aggregate_runs(runs).entries[0]
        self.assertEqual(entry.category, NEWLY_REGRESSED)
        self.assertEqual(entry.executed, 2)

    def test_only_skipped_is_unclassified(self):
        runs = [[R("s", SKIPPED)], [R("s", SKIPPED)]]
        report = aggregate_runs(runs)
        self.assertEqual(report.entries, ())
        self.assertEqual(len(report.unclassified), 1)
        entry = report.unclassified[0]
        self.assertEqual(entry.identifier, "s")
        self.assertIsNone(entry.category)
        self.assertEqual(entry.skipped, 2)
        self.assertIsNone(entry.pass_rate)

    def test_no_runs_or_empty_suites(self):
        report = aggregate_runs([])
        self.assertEqual(report.runs, 0)
        self.assertEqual(report.entries, ())
        self.assertEqual(report.unclassified, ())
        self.assertEqual(
            report.counts(),
            {STABLE_PASS: 0, STABLE_FAIL: 0, FLAKY: 0, NEWLY_REGRESSED: 0},
        )
        report = aggregate_runs([[], [R("a", PASSED)], []])
        self.assertEqual(report.runs, 3)
        self.assertEqual([e.identifier for e in report.entries], ["a"])


class StatisticsAndRankingTests(unittest.TestCase):
    def test_p95_nearest_rank(self):
        durations = [float(i) for i in range(1, 21)]  # 1..20
        runs = [[R("t", PASSED, d)] for d in durations]
        self.assertEqual(aggregate_runs(runs).entries[0].duration_p95, 19.0)

    def test_p95_single_and_small_samples(self):
        self.assertEqual(
            aggregate_runs([[R("t", PASSED, 3.5)]]).entries[0].duration_p95, 3.5
        )
        runs = [[R("t", PASSED, 1.0)], [R("t", PASSED, 9.0)]]
        self.assertEqual(aggregate_runs(runs).entries[0].duration_p95, 9.0)

    def test_p95_ignores_skipped_durations(self):
        runs = [[R("t", PASSED, 1.0)], [R("t", SKIPPED, 100.0)]]
        self.assertEqual(aggregate_runs(runs).entries[0].duration_p95, 1.0)

    def test_ranking_by_flakiness_then_failures_then_identifier(self):
        runs = [
            [R("b_flaky", PASSED), R("a_fail", FAILED), R("c_pass", PASSED)],
            [R("b_flaky", FAILED), R("a_fail", FAILED), R("c_pass", PASSED)],
            [R("b_flaky", PASSED), R("a_fail", FAILED), R("c_pass", PASSED)],
        ]
        report = aggregate_runs(runs)
        self.assertEqual(
            [(e.rank, e.identifier) for e in report.entries],
            [(1, "b_flaky"), (2, "a_fail"), (3, "c_pass")],
        )
        self.assertEqual(report.counts()[FLAKY], 1)
        self.assertEqual(report.counts()[STABLE_FAIL], 1)
        self.assertEqual(report.counts()[STABLE_PASS], 1)

    def test_ranking_tie_breaks_on_failure_count_then_name(self):
        runs = [
            [R("y", FAILED), R("x", FAILED)],
            [R("y", FAILED), R("x", FAILED)],
            [R("z", FAILED)],
        ]
        report = aggregate_runs(runs)
        self.assertEqual(
            [e.identifier for e in report.entries], ["x", "y", "z"]
        )


class RenderTests(unittest.TestCase):
    def sample(self):
        runs = [
            [R("a|b", PASSED, 0.1), R("flip", PASSED), R("skip", SKIPPED)],
            [R("a|b", FAILED, 0.3), R("flip", FAILED), R("skip", SKIPPED)],
            [R("a|b", FAILED, 0.2), R("flip", PASSED)],
        ]
        return aggregate_runs(runs)

    def test_json_is_deterministic_and_sorted(self):
        report = self.sample()
        first = render_json(report)
        self.assertEqual(first, render_json(self.sample()))
        data = json.loads(first)
        self.assertEqual(list(data), sorted(data))
        self.assertEqual(data["runs"], 3)
        self.assertEqual(data["counts"][NEWLY_REGRESSED], 1)
        self.assertEqual(data["tests"][0]["identifier"], "flip")
        self.assertEqual(data["tests"][0]["pass_rate"], "2/3")
        self.assertEqual(data["tests"][0]["flakiness"], "1")
        self.assertEqual(data["unclassified"][0]["identifier"], "skip")

    def test_markdown_table_ranked_and_escaped(self):
        report = self.sample()
        md = render_markdown(report)
        self.assertEqual(md, render_markdown(self.sample()))
        rows = [line for line in md.splitlines() if line.startswith("| ") and "---" not in line]
        self.assertTrue(rows[0].startswith("| Rank |"))
        self.assertIn("| 1 | flip | flaky | 3 | 2 | 1 |", rows[1])
        self.assertIn("| 2 | a\\|b | newly_regressed | 3 | 1 | 2 |", rows[2])
        self.assertIn("66.67%", rows[1])
        self.assertIn("## Unclassified (only skipped)", md)
        self.assertIn("- skip", md)

    def test_empty_report_renders(self):
        report = aggregate_runs([])
        data = json.loads(render_json(report))
        self.assertEqual(data["tests"], [])
        self.assertIn("# Flaky test triage (0 runs)", render_markdown(report))


if __name__ == "__main__":
    unittest.main()
