import json
import re
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d26o7a_167 import (
    FLAKY,
    NEWLY_REGRESSED,
    STABLE_FAIL,
    STABLE_PASS,
    FAILED,
    PASSED,
    SKIPPED,
    JUnitCase,
    analyze_runs,
    parse_junit_xml,
    to_json,
    to_markdown,
)


def case(name: str, status: str = PASSED, duration: float = 0.1) -> JUnitCase:
    return JUnitCase(identifier=f"suite.{name}", status=status, duration=duration)


def run_xml(*cases: str) -> str:
    return '<?xml version="1.0"?><testsuites><testsuite name="s">' + "".join(
        cases
    ) + "</testsuite></testsuites>"


def xml_case(name: str, body: str = "", time: str | None = None) -> str:
    attr = f' time="{time}"' if time is not None else ""
    if body:
        return f'<testcase classname="suite" name="{name}"{attr}>{body}</testcase>'
    return f'<testcase classname="suite" name="{name}"{attr}/>'


FAIL_BODY = '<failure message="boom">token=hunter2</failure>'


class TestParseJUnitXml(unittest.TestCase):
    def test_parses_testcases_across_nested_suites_in_document_order(self) -> None:
        xml = (
            "<testsuites><testsuite><testcase classname='a' name='one'/></testsuite>"
            "<testsuite><testcase name='two'><failure/></testcase></testsuite>"
            "</testsuites>"
        )
        cases = parse_junit_xml(xml)
        self.assertEqual(
            [(c.identifier, c.status) for c in cases],
            [("a.one", PASSED), ("two", FAILED)],
        )

    def test_error_and_skipped_children_map_to_statuses(self) -> None:
        xml = run_xml(
            xml_case("err", "<error>x</error>"),
            xml_case("skip", '<skipped message="later"/>'),
        )
        statuses = {c.identifier: c.status for c in parse_junit_xml(xml)}
        self.assertEqual(statuses, {"suite.err": FAILED, "suite.skip": SKIPPED})

    def test_time_attribute_becomes_duration_and_defaults_to_zero(self) -> None:
        xml = run_xml(xml_case("timed", time="1.25"), xml_case("untimed"))
        durations = {c.identifier: c.duration for c in parse_junit_xml(xml)}
        self.assertEqual(durations, {"suite.timed": 1.25, "suite.untimed": 0.0})

    def test_free_text_is_not_retained_in_outcomes(self) -> None:
        cases = parse_junit_xml(run_xml(xml_case("leaky", FAIL_BODY)))
        self.assertNotIn("hunter2", repr(cases))

    def test_rejects_doctype_declaration(self) -> None:
        xml = '<?xml version="1.0"?><!DOCTYPE testsuites><testsuites/>'
        with self.assertRaisesRegex(ValueError, "DOCTYPE or ENTITY"):
            parse_junit_xml(xml)

    def test_rejects_entity_declaration_inside_doctype(self) -> None:
        xml = (
            '<?xml version="1.0"?>\n<!DOCTYPE t [<!ENTITY x "payload">]>\n'
            "<testsuites><testsuite><testcase name='&x;'/></testsuite></testsuites>"
        )
        with self.assertRaisesRegex(ValueError, "DOCTYPE or ENTITY"):
            parse_junit_xml(xml)

    def test_rejects_external_entity_declaration(self) -> None:
        xml = (
            '<!DOCTYPE t [<!ENTITY ext SYSTEM "file:///etc/passwd">]>'
            "<testsuites><testsuite name='&ext;'/></testsuites>"
        )
        with self.assertRaisesRegex(ValueError, "DOCTYPE or ENTITY"):
            parse_junit_xml(xml)

    def test_rejects_entity_declaration_after_bom_and_whitespace(self) -> None:
        xml = "\ufeff  \n<!entity x 'y'><testsuites/>"
        with self.assertRaisesRegex(ValueError, "DOCTYPE or ENTITY"):
            parse_junit_xml(xml)

    def test_undefined_entity_reference_without_dtd_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "malformed"):
            parse_junit_xml(run_xml(xml_case("x&amp;y&unknown;")))

    def test_malformed_xml_is_rejected_without_echoing_content(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            parse_junit_xml("<testsuites><testcase name='hunter2'>")
        self.assertNotIn("hunter2", str(ctx.exception))

    def test_invalid_time_attribute_is_rejected(self) -> None:
        for bad in ("abc", "-1", "nan", "inf"):
            with self.subTest(time=bad):
                with self.assertRaisesRegex(ValueError, "invalid time"):
                    parse_junit_xml(run_xml(xml_case("t", time=bad)))

    def test_non_string_input_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_junit_xml(b"<testsuites/>")  # type: ignore[arg-type]


class TestEmptySuites(unittest.TestCase):
    def test_empty_testsuites_document_has_no_cases(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), ())

    def test_suite_without_testcases_contributes_nothing(self) -> None:
        cases = parse_junit_xml('<testsuites><testsuite name="e" tests="0"/></testsuites>')
        self.assertEqual(cases, ())

    def test_blank_input_yields_no_cases(self) -> None:
        self.assertEqual(parse_junit_xml("   \n"), ())

    def test_analyze_with_empty_runs_reports_nothing(self) -> None:
        report = analyze_runs([[], []])
        self.assertEqual(report.run_count, 2)
        self.assertEqual(report.tests, ())
        self.assertEqual(report.skipped_only, ())
        self.assertIn("No executed tests", to_markdown(report))

    def test_analyze_without_runs_reports_zero_runs(self) -> None:
        report = analyze_runs([])
        self.assertEqual(report.run_count, 0)
        self.assertEqual(report.tests, ())


class TestClassification(unittest.TestCase):
    def classify(self, *statuses: str) -> str:
        runs = [[case("t", status)] for status in statuses]
        (test,) = analyze_runs(runs).tests
        return test.classification

    def test_all_passes_is_stable_pass(self) -> None:
        self.assertEqual(self.classify(PASSED, PASSED, PASSED), STABLE_PASS)

    def test_all_failures_is_stable_fail(self) -> None:
        self.assertEqual(self.classify(FAILED, FAILED), STABLE_FAIL)

    def test_single_run_is_stable_by_its_outcome(self) -> None:
        self.assertEqual(self.classify(PASSED), STABLE_PASS)
        self.assertEqual(self.classify(FAILED), STABLE_FAIL)

    def test_pass_then_sustained_failure_is_newly_regressed(self) -> None:
        self.assertEqual(self.classify(PASSED, PASSED, FAILED), NEWLY_REGRESSED)
        self.assertEqual(self.classify(PASSED, FAILED, FAILED), NEWLY_REGRESSED)

    def test_failure_that_recovers_is_flaky(self) -> None:
        self.assertEqual(self.classify(FAILED, PASSED), FLAKY)

    def test_alternating_outcomes_are_flaky(self) -> None:
        self.assertEqual(self.classify(PASSED, FAILED, PASSED, FAILED), FLAKY)

    def test_pass_fail_then_pass_is_flaky_not_regressed(self) -> None:
        self.assertEqual(self.classify(PASSED, FAILED, PASSED), FLAKY)

    def test_failing_then_passing_then_failing_is_flaky(self) -> None:
        self.assertEqual(self.classify(FAILED, PASSED, FAILED), FLAKY)


class TestMultiRunTransitions(unittest.TestCase):
    def test_transitions_and_exact_pass_rate_across_runs(self) -> None:
        runs = [
            [case("a", PASSED)],
            [case("a", FAILED)],
            [case("a", PASSED)],
            [case("a", PASSED)],
        ]
        (test,) = analyze_runs(runs).tests
        self.assertEqual(test.executions, 4)
        self.assertEqual(test.passes, 3)
        self.assertEqual(test.failures, 1)
        self.assertEqual(test.transitions, 2)
        self.assertEqual(test.pass_rate, Fraction(3, 4))
        self.assertEqual(test.flakiness, Fraction(2, 3))
        self.assertEqual(test.classification, FLAKY)

    def test_pass_rate_is_exact_for_non_terminating_decimal(self) -> None:
        runs = [[case("a", PASSED)], [case("a", PASSED)], [case("a", FAILED)]]
        (test,) = analyze_runs(runs).tests
        self.assertEqual(test.pass_rate, Fraction(2, 3))
        self.assertEqual(test.pass_rate.numerator, 2)
        self.assertEqual(test.pass_rate.denominator, 3)

    def test_test_absent_from_some_runs_uses_only_runs_it_appeared_in(self) -> None:
        runs = [
            [case("a", PASSED)],
            [case("b", FAILED)],
            [case("a", FAILED)],
        ]
        report = analyze_runs(runs)
        by_name = {t.identifier: t for t in report.tests}
        self.assertEqual(by_name["suite.a"].executions, 2)
        self.assertEqual(by_name["suite.a"].classification, NEWLY_REGRESSED)
        self.assertEqual(by_name["suite.b"].classification, STABLE_FAIL)

    def test_run_order_determines_newly_regressed(self) -> None:
        # Same outcomes in reverse order describe a fix, not a regression.
        runs = [[case("a", FAILED)], [case("a", PASSED)], [case("a", PASSED)]]
        (test,) = analyze_runs(runs).tests
        self.assertEqual(test.classification, FLAKY)

    def test_p95_uses_nearest_rank_over_executed_durations(self) -> None:
        durations = [float(i) for i in range(1, 21)]  # 1.0 .. 20.0
        runs = [[case("a", PASSED, d)] for d in durations]
        (test,) = analyze_runs(runs).tests
        self.assertEqual(test.duration_p95, 19.0)

    def test_p95_of_single_sample_is_that_sample(self) -> None:
        (test,) = analyze_runs([[case("a", PASSED, 0.5)]]).tests
        self.assertEqual(test.duration_p95, 0.5)


class TestSkippedTests(unittest.TestCase):
    def test_skipped_outcomes_do_not_count_as_passes_or_failures(self) -> None:
        runs = [
            [case("a", PASSED)],
            [case("a", SKIPPED)],
            [case("a", PASSED)],
        ]
        (test,) = analyze_runs(runs).tests
        self.assertEqual(test.executions, 2)
        self.assertEqual(test.pass_rate, Fraction(1))
        self.assertEqual(test.classification, STABLE_PASS)

    def test_skip_between_pass_and_fail_does_not_hide_regression(self) -> None:
        runs = [
            [case("a", PASSED)],
            [case("a", SKIPPED)],
            [case("a", FAILED)],
        ]
        (test,) = analyze_runs(runs).tests
        self.assertEqual(test.transitions, 1)
        self.assertEqual(test.classification, NEWLY_REGRESSED)

    def test_skipped_durations_are_excluded_from_p95(self) -> None:
        runs = [[case("a", SKIPPED, 999.0)], [case("a", PASSED, 2.0)]]
        (test,) = analyze_runs(runs).tests
        self.assertEqual(test.duration_p95, 2.0)

    def test_test_skipped_in_every_run_is_listed_not_classified(self) -> None:
        runs = [[case("off", SKIPPED), case("on", PASSED)], [case("off", SKIPPED)]]
        report = analyze_runs(runs)
        self.assertEqual(report.skipped_only, ("suite.off",))
        self.assertEqual([t.identifier for t in report.tests], ["suite.on"])
        self.assertEqual(report.counts()[STABLE_PASS], 1)

    def test_skipped_only_test_is_absent_from_classification_counts(self) -> None:
        report = analyze_runs([[case("off", SKIPPED)]])
        self.assertEqual(report.tests, ())
        self.assertEqual(sum(report.counts().values()), 0)
        self.assertIn("suite.off", to_markdown(report))


class TestDeterministicOutput(unittest.TestCase):
    def sample_runs(self) -> list[list[JUnitCase]]:
        return [
            [case("zeta", PASSED), case("alpha", FAILED), case("mid", PASSED)],
            [case("zeta", FAILED), case("alpha", FAILED), case("mid", PASSED)],
            [case("zeta", PASSED), case("alpha", FAILED), case("mid", FAILED)],
        ]

    def test_tests_ranked_by_flakiness_then_failures_then_identifier(self) -> None:
        report = analyze_runs(self.sample_runs())
        order = [t.identifier for t in report.tests]
        # zeta: P F P -> 2 transitions (flakiness 1), 1 failure
        # alpha: all fail -> flakiness 0, 3 failures
        # mid: P P F -> newly regressed, flakiness 1/2, 1 failure
        self.assertEqual(order, ["suite.zeta", "suite.mid", "suite.alpha"])

    def test_identifier_breaks_ties_deterministically(self) -> None:
        runs = [[case("b", PASSED), case("a", PASSED)]]
        report = analyze_runs(runs)
        self.assertEqual([t.identifier for t in report.tests], ["suite.a", "suite.b"])

    def test_json_is_sorted_and_stable_across_calls(self) -> None:
        first = to_json(analyze_runs(self.sample_runs()))
        second = to_json(analyze_runs(self.sample_runs()))
        self.assertEqual(first, second)
        self.assertTrue(first.endswith("\n"))
        data = json.loads(first)
        self.assertEqual(list(data), sorted(data))
        self.assertEqual(data["counts"]["flaky"], 1)
        self.assertEqual(data["tests"][0]["identifier"], "suite.zeta")

    def test_json_carries_exact_pass_rate_string(self) -> None:
        data = json.loads(to_json(analyze_runs(self.sample_runs())))
        by_name = {t["identifier"]: t for t in data["tests"]}
        self.assertEqual(by_name["suite.mid"]["pass_rate_exact"], "2/3")
        self.assertAlmostEqual(by_name["suite.mid"]["pass_rate"], 2 / 3)

    def test_json_key_order_is_independent_of_input_order(self) -> None:
        runs = self.sample_runs()
        shuffled = [list(reversed(run)) for run in runs]
        self.assertEqual(
            to_json(analyze_runs(runs)), to_json(analyze_runs(shuffled))
        )

    def test_markdown_table_ranks_rows_in_order(self) -> None:
        md = to_markdown(analyze_runs(self.sample_runs()))
        rows = [line for line in md.splitlines() if re.match(r"\| \d+ \|", line)]
        self.assertEqual(len(rows), 3)
        self.assertIn("| 1 | suite.zeta | flaky |", rows[0])
        self.assertIn("| 2 | suite.mid | newly_regressed |", rows[1])
        self.assertIn("| 3 | suite.alpha | stable_fail |", rows[2])

    def test_markdown_shows_exact_fractions(self) -> None:
        md = to_markdown(analyze_runs(self.sample_runs()))
        self.assertIn("| 2/3 |", md)

    def test_markdown_escapes_pipes_in_identifiers(self) -> None:
        runs = [[JUnitCase("a|b", PASSED, 0.0)]]
        md = to_markdown(analyze_runs(runs))
        self.assertIn("a\\|b", md)

    def test_markdown_is_identical_for_identical_inputs(self) -> None:
        self.assertEqual(
            to_markdown(analyze_runs(self.sample_runs())),
            to_markdown(analyze_runs(self.sample_runs())),
        )

    def test_counts_include_every_classification(self) -> None:
        counts = analyze_runs(self.sample_runs()).counts()
        self.assertEqual(
            counts,
            {STABLE_PASS: 0, STABLE_FAIL: 1, FLAKY: 1, NEWLY_REGRESSED: 1},
        )


class TestEndToEndFromXml(unittest.TestCase):
    def test_multi_run_xml_pipeline(self) -> None:
        run1 = parse_junit_xml(run_xml(xml_case("a", time="0.2"), xml_case("b")))
        run2 = parse_junit_xml(
            run_xml(xml_case("a", FAIL_BODY, time="0.4"), xml_case("b"))
        )
        run3 = parse_junit_xml(
            run_xml(xml_case("a", FAIL_BODY, time="0.6"), xml_case("b", '<skipped/>'))
        )
        report = analyze_runs([run1, run2, run3])
        by_name = {t.identifier: t for t in report.tests}
        self.assertEqual(by_name["suite.a"].classification, NEWLY_REGRESSED)
        self.assertEqual(by_name["suite.a"].duration_p95, 0.6)
        self.assertEqual(by_name["suite.b"].classification, STABLE_PASS)
        self.assertEqual(by_name["suite.b"].executions, 2)
        self.assertNotIn("hunter2", to_json(report))


if __name__ == "__main__":
    unittest.main()
