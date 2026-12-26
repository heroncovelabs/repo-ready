import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d26o7b_195 import (
    FLAKY,
    NEWLY_REGRESSED,
    STABLE_FAIL,
    STABLE_PASS,
    CaseResult,
    aggregate_runs,
    parse_junit_xml,
    rank_tests,
    to_json,
    to_markdown,
)


def suite(*cases: str) -> str:
    return '<?xml version="1.0"?><testsuites><testsuite name="s">' + "".join(cases) + "</testsuite></testsuites>"


def ok(name: str, time: str = "1.0") -> str:
    return f'<testcase classname="pkg" name="{name}" time="{time}"/>'


def bad(name: str, time: str = "1.0") -> str:
    return f'<testcase classname="pkg" name="{name}" time="{time}"><failure message="x"/></testcase>'


def skip(name: str) -> str:
    return f'<testcase classname="pkg" name="{name}" time="0.5"><skipped/></testcase>'


def case(name: str, status: str, duration: float = 1.0) -> CaseResult:
    return CaseResult(identifier=f"pkg.{name}", status=status, duration=duration)


def run_of(*pairs: tuple[str, str]) -> list[CaseResult]:
    return [case(n, s) for n, s in pairs]


class TestXmlParsing(unittest.TestCase):
    def test_parses_status_and_duration_per_case(self):
        cases = parse_junit_xml(suite(ok("a", "0.25"), bad("b", "2"), skip("c")))
        self.assertEqual(
            [(c.identifier, c.status, c.duration) for c in cases],
            [("pkg.a", "passed", 0.25), ("pkg.b", "failed", 2.0), ("pkg.c", "skipped", 0.5)],
        )

    def test_error_child_counts_as_failure(self):
        xml = suite('<testcase classname="pkg" name="e"><error type="E"/></testcase>')
        self.assertEqual(parse_junit_xml(xml)[0].status, "failed")

    def test_namespaced_report_is_parsed(self):
        xml = '<testsuites xmlns="urn:x"><testsuite><testcase classname="pkg" name="n"/></testsuite></testsuites>'
        self.assertEqual([c.identifier for c in parse_junit_xml(xml)], ["pkg.n"])

    def test_doctype_is_rejected_fail_closed(self):
        xml = '<?xml version="1.0"?><!DOCTYPE testsuites><testsuites/>'
        with self.assertRaises(ValueError):
            parse_junit_xml(xml)

    def test_internal_entity_declaration_is_rejected(self):
        xml = (
            '<?xml version="1.0"?><!DOCTYPE t [<!ENTITY e "boom">]>'
            '<testsuites><testsuite><testcase classname="p" name="&e;"/></testsuite></testsuites>'
        )
        with self.assertRaises(ValueError):
            parse_junit_xml(xml)

    def test_external_entity_is_rejected_without_resolving(self):
        xml = (
            '<?xml version="1.0"?><!DOCTYPE t [<!ENTITY x SYSTEM "file:///etc/passwd">]>'
            '<testsuites><testsuite><testcase classname="p" name="&x;"/></testsuite></testsuites>'
        )
        with self.assertRaises(ValueError) as ctx:
            parse_junit_xml(xml)
        self.assertNotIn("passwd", str(ctx.exception))

    def test_entity_declaration_after_comment_is_rejected(self):
        xml = '<!-- hi --><!ENTITY e "x"><testsuites/>'
        with self.assertRaises(ValueError):
            parse_junit_xml(xml)

    def test_malformed_xml_is_value_error(self):
        with self.assertRaises(ValueError):
            parse_junit_xml("<testsuites><testsuite>")

    def test_non_string_is_type_error(self):
        with self.assertRaises(TypeError):
            parse_junit_xml(b"<testsuites/>")

    def test_invalid_time_attribute_is_rejected(self):
        with self.assertRaises(ValueError):
            parse_junit_xml(suite('<testcase classname="p" name="t" time="fast"/>'))


class TestEmptyInputs(unittest.TestCase):
    def test_empty_text_yields_no_cases(self):
        self.assertEqual(parse_junit_xml("   \n"), ())

    def test_suite_without_testcases_yields_no_cases(self):
        self.assertEqual(parse_junit_xml('<testsuites><testsuite name="e" tests="0"/></testsuites>'), ())

    def test_no_runs_yields_empty_report(self):
        report = aggregate_runs([])
        self.assertEqual(report.run_count, 0)
        self.assertEqual(report.tests, ())
        self.assertEqual(report.counts(), {STABLE_PASS: 0, STABLE_FAIL: 0, FLAKY: 0, NEWLY_REGRESSED: 0})

    def test_empty_runs_are_counted_but_classify_nothing(self):
        report = aggregate_runs([[], []])
        self.assertEqual(report.run_count, 2)
        self.assertEqual(report.tests, ())
        self.assertIn("(no classified tests)", to_markdown(report))


class TestClassificationTransitions(unittest.TestCase):
    def classify(self, *statuses: str):
        runs = [[case("t", s)] for s in statuses]
        report = aggregate_runs(runs)
        self.assertEqual(len(report.tests), 1)
        return report.tests[0]

    def test_all_passes_is_stable_pass(self):
        self.assertEqual(self.classify("passed", "passed", "passed").classification, STABLE_PASS)

    def test_all_failures_is_stable_fail(self):
        self.assertEqual(self.classify("failed", "failed").classification, STABLE_FAIL)

    def test_pass_then_persistent_failure_is_newly_regressed(self):
        result = self.classify("passed", "passed", "failed", "failed")
        self.assertEqual(result.classification, NEWLY_REGRESSED)

    def test_single_trailing_failure_after_passes_is_flaky_not_regressed(self):
        self.assertEqual(self.classify("passed", "passed", "failed").classification, FLAKY)

    def test_alternating_results_are_flaky(self):
        self.assertEqual(self.classify("passed", "failed", "passed", "failed").classification, FLAKY)

    def test_failure_then_recovery_is_flaky_not_regressed(self):
        self.assertEqual(self.classify("failed", "failed", "passed").classification, FLAKY)

    def test_failures_only_before_recovery_are_flaky(self):
        self.assertEqual(self.classify("failed", "passed", "passed").classification, FLAKY)

    def test_regression_streak_needs_prior_pass(self):
        # Failing from the very first run is stable_fail, not a regression.
        self.assertEqual(self.classify("failed", "failed", "failed").classification, STABLE_FAIL)

    def test_absent_test_in_some_runs_uses_only_present_runs(self):
        runs = [[case("a", "passed")], [case("b", "failed")], [case("a", "passed")]]
        report = aggregate_runs(runs)
        by_id = {t.identifier: t for t in report.tests}
        self.assertEqual(by_id["pkg.a"].runs, 2)
        self.assertEqual(by_id["pkg.a"].classification, STABLE_PASS)
        self.assertEqual(by_id["pkg.b"].classification, STABLE_FAIL)


class TestSkippedTests(unittest.TestCase):
    def test_skipped_runs_do_not_count_as_passes(self):
        runs = [[case("t", "passed")], [case("t", "skipped")], [case("t", "passed")]]
        t = aggregate_runs(runs).tests[0]
        self.assertEqual((t.runs, t.executed, t.passed, t.skipped), (3, 2, 2, 1))
        self.assertEqual(t.pass_rate, Fraction(1))
        self.assertEqual(t.classification, STABLE_PASS)

    def test_skipped_runs_do_not_hide_failures(self):
        runs = [[case("t", "failed")], [case("t", "skipped")], [case("t", "failed")]]
        t = aggregate_runs(runs).tests[0]
        self.assertEqual(t.classification, STABLE_FAIL)
        self.assertEqual(t.failed, 2)

    def test_skipped_only_test_is_not_classified(self):
        report = aggregate_runs([[case("s", "skipped")], [case("s", "skipped")]])
        self.assertEqual(report.tests, ())
        self.assertEqual(report.skipped_only, ("pkg.s",))

    def test_skipped_durations_do_not_affect_p95(self):
        runs = [[case("t", "passed", 1.0)], [case("t", "skipped", 100.0)]]
        self.assertEqual(aggregate_runs(runs).tests[0].duration_p95, 1.0)


class TestMetrics(unittest.TestCase):
    def test_pass_rate_is_exact_fraction(self):
        runs = [[case("t", "passed")], [case("t", "failed")], [case("t", "passed")]]
        t = aggregate_runs(runs).tests[0]
        self.assertEqual(t.pass_rate, Fraction(2, 3))
        self.assertEqual(t.flakiness, Fraction(1, 3))

    def test_p95_uses_nearest_rank(self):
        durations = [float(i) for i in range(1, 21)]  # 1..20
        runs = [[case("t", "passed", d)] for d in durations]
        self.assertEqual(aggregate_runs(runs).tests[0].duration_p95, 19.0)

    def test_p95_of_single_run_is_that_run(self):
        self.assertEqual(aggregate_runs([[case("t", "passed", 3.5)]]).tests[0].duration_p95, 3.5)


class TestDeterministicOutput(unittest.TestCase):
    def runs(self):
        return [
            [case("stable", "passed"), case("flip", "passed"), case("bad", "failed"), case("reg", "passed")],
            [case("stable", "passed"), case("flip", "failed"), case("bad", "failed"), case("reg", "failed")],
            [case("stable", "passed"), case("flip", "passed"), case("bad", "failed"), case("reg", "failed")],
        ]

    def test_ranking_is_flakiness_then_failures_then_name(self):
        order = [t.identifier for t in rank_tests(aggregate_runs(self.runs()))]
        self.assertEqual(order, ["pkg.reg", "pkg.flip", "pkg.bad", "pkg.stable"])

    def test_json_is_sorted_and_stable(self):
        report = aggregate_runs(self.runs())
        text = to_json(report)
        self.assertEqual(text, to_json(aggregate_runs(self.runs())))
        data = json.loads(text)
        self.assertEqual(data["counts"][FLAKY], 1)
        self.assertEqual(data["counts"][NEWLY_REGRESSED], 1)
        self.assertEqual(data["tests"][0]["identifier"], "pkg.reg")
        self.assertEqual(data["tests"][0]["pass_rate"], 0.3333)
        self.assertEqual(list(data["tests"][0]), sorted(data["tests"][0]))

    def test_markdown_table_is_ranked(self):
        md = to_markdown(aggregate_runs(self.runs()))
        rows = [line for line in md.splitlines() if line.startswith("| ") and "pkg." in line]
        self.assertTrue(rows[0].startswith("| 1 | pkg.reg |"))
        self.assertTrue(rows[1].startswith("| 2 | pkg.flip |"))
        self.assertTrue(rows[2].startswith("| 3 | pkg.bad |"))
        self.assertIn("newly_regressed", md)

    def test_markdown_lists_skipped_only_tests(self):
        md = to_markdown(aggregate_runs([[case("s", "skipped")]]))
        self.assertIn("Skipped in every run", md)
        self.assertIn("pkg.s", md)


class TestEndToEndFromXml(unittest.TestCase):
    def test_three_ordered_xml_runs(self):
        runs = [
            parse_junit_xml(suite(ok("a"), ok("b"), skip("c"))),
            parse_junit_xml(suite(ok("a"), bad("b"), skip("c"))),
            parse_junit_xml(suite(ok("a"), bad("b"), ok("c"))),
        ]
        report = aggregate_runs(runs)
        by_id = {t.identifier: t for t in report.tests}
        self.assertEqual(by_id["pkg.a"].classification, STABLE_PASS)
        self.assertEqual(by_id["pkg.b"].classification, NEWLY_REGRESSED)
        self.assertEqual(by_id["pkg.c"].classification, STABLE_PASS)
        self.assertEqual(by_id["pkg.c"].skipped, 2)


if __name__ == "__main__":
    unittest.main()
