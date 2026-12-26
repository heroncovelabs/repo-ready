import json
import unittest

from repo_ready.junit_flakiness_d26o7b_131 import (
    FLAKY,
    NEWLY_REGRESSED,
    STABLE_FAIL,
    STABLE_PASS,
    CaseResult,
    analyze_junit_documents,
    analyze_runs,
    parse_junit_xml,
    to_json,
    to_markdown,
)


def _case(name, status, duration=None):
    return CaseResult(identifier=name, status=status, duration=duration)


def _run(*pairs):
    return [_case(name, status, 0.1) for name, status in pairs]


def _suite(*cases):
    body = "".join(cases)
    return f'<?xml version="1.0"?><testsuites><testsuite name="s">{body}</testsuite></testsuites>'


def _tc(name, inner="", time=None, classname="pkg"):
    t = f' time="{time}"' if time is not None else ""
    if inner:
        return f'<testcase classname="{classname}" name="{name}"{t}>{inner}</testcase>'
    return f'<testcase classname="{classname}" name="{name}"{t}/>'


class ParseJUnitTests(unittest.TestCase):
    def test_parses_status_and_duration_from_testsuites(self):
        xml = _suite(
            _tc("ok", time="0.5"),
            _tc("bad", '<failure message="x"/>', time="1.25"),
            _tc("err", "<error/>"),
            _tc("skip", "<skipped/>"),
        )
        cases = parse_junit_xml(xml)
        self.assertEqual(
            [(c.identifier, c.status, c.duration) for c in cases],
            [
                ("pkg.ok", "passed", 0.5),
                ("pkg.bad", "failed", 1.25),
                ("pkg.err", "failed", None),
                ("pkg.skip", "skipped", None),
            ],
        )

    def test_rejects_doctype_before_root(self):
        xml = '<?xml version="1.0"?><!DOCTYPE testsuites [<!ENTITY a "b">]><testsuites/>'
        with self.assertRaises(ValueError):
            parse_junit_xml(xml)

    def test_rejects_entity_declaration_and_expansion(self):
        xml = (
            '<?xml version="1.0"?><testsuites><testsuite>'
            '<testcase name="&xxe;"/></testsuite></testsuites>'
        )
        # Expansion needs a declaration; the bare reference must not parse either.
        with self.assertRaises(ValueError):
            parse_junit_xml(xml)
        with self.assertRaises(ValueError):
            parse_junit_xml('<!ENTITY x "y"><testsuites/>')

    def test_rejects_lowercase_doctype_fail_closed(self):
        with self.assertRaises(ValueError):
            parse_junit_xml("<!doctype testsuites><testsuites/>")

    def test_rejects_non_string(self):
        with self.assertRaises(TypeError):
            parse_junit_xml(b"<testsuites/>")

    def test_malformed_xml_message_has_no_content(self):
        with self.assertRaises(ValueError) as ctx:
            parse_junit_xml("<testsuites><testcase name='hunter2'></testsuites>")
        self.assertNotIn("hunter2", str(ctx.exception))

    def test_rejects_negative_time(self):
        with self.assertRaises(ValueError):
            parse_junit_xml(_suite(_tc("a", time="-1")))


class EmptySuiteTests(unittest.TestCase):
    def test_empty_document_yields_no_cases(self):
        self.assertEqual(parse_junit_xml("  \n"), ())

    def test_suite_without_testcases_yields_no_cases(self):
        self.assertEqual(parse_junit_xml(_suite()), ())

    def test_empty_run_list_and_empty_runs_produce_empty_report(self):
        report = analyze_runs([[], []])
        self.assertEqual(report.run_count, 2)
        self.assertEqual(report.verdicts, ())
        self.assertEqual(report.unclassified, ())
        self.assertEqual(report.counts(), {
            "stable_pass": 0, "stable_fail": 0, "flaky": 0, "newly_regressed": 0,
        })
        self.assertIn("No executed tests.", to_markdown(report))

    def test_run_with_no_tests_does_not_count_as_failure(self):
        report = analyze_runs([_run(("a", "passed")), [], _run(("a", "passed"))])
        (v,) = report.verdicts
        self.assertEqual((v.runs, v.pass_rate, v.history), (2, 1.0, "PP"))


class SkippedTests(unittest.TestCase):
    def test_skipped_outcomes_are_excluded_from_pass_rate(self):
        report = analyze_runs([
            _run(("a", "passed")),
            _run(("a", "skipped")),
            _run(("a", "failed")),
        ])
        (v,) = report.verdicts
        self.assertEqual(v.skipped, 1)
        self.assertEqual(v.runs, 2)
        self.assertEqual(v.pass_rate, 0.5)
        self.assertEqual(v.history, "PSF")
        self.assertEqual(v.classification, NEWLY_REGRESSED)

    def test_skips_do_not_create_transitions(self):
        report = analyze_runs([
            _run(("a", "passed")),
            _run(("a", "skipped")),
            _run(("a", "passed")),
        ])
        (v,) = report.verdicts
        self.assertEqual(v.flakiness, 0.0)
        self.assertEqual(v.classification, STABLE_PASS)

    def test_only_skipped_test_is_unclassified(self):
        report = analyze_runs([_run(("s", "skipped")), _run(("s", "skipped"))])
        self.assertEqual(report.verdicts, ())
        self.assertEqual(report.unclassified, ("s",))
        self.assertIn("Not classified", to_markdown(report))

    def test_skipped_durations_do_not_feed_p95(self):
        report = analyze_runs([
            [_case("a", "passed", 1.0)],
            [_case("a", "skipped", 999.0)],
        ])
        self.assertEqual(report.verdicts[0].duration_p95, 1.0)


class TransitionTests(unittest.TestCase):
    def _classify(self, *statuses):
        runs = [_run(("t", s)) for s in statuses]
        return analyze_runs(runs).verdicts[0].classification

    def test_always_passing_is_stable_pass(self):
        self.assertEqual(self._classify("passed", "passed", "passed"), STABLE_PASS)

    def test_always_failing_is_stable_fail(self):
        self.assertEqual(self._classify("failed", "failed"), STABLE_FAIL)

    def test_pass_then_sustained_failure_is_newly_regressed(self):
        self.assertEqual(
            self._classify("passed", "passed", "failed", "failed"), NEWLY_REGRESSED
        )

    def test_single_regression_at_latest_run_is_newly_regressed(self):
        self.assertEqual(self._classify("passed", "passed", "failed"), NEWLY_REGRESSED)

    def test_failure_then_recovery_is_flaky(self):
        self.assertEqual(self._classify("failed", "passed"), FLAKY)

    def test_alternating_outcomes_are_flaky(self):
        self.assertEqual(
            self._classify("passed", "failed", "passed", "failed"), FLAKY
        )

    def test_regression_then_recovery_is_flaky(self):
        self.assertEqual(
            self._classify("passed", "failed", "failed", "passed"), FLAKY
        )

    def test_flakiness_counts_transitions_over_gaps(self):
        report = analyze_runs([
            _run(("t", "passed")),
            _run(("t", "failed")),
            _run(("t", "passed")),
            _run(("t", "passed")),
        ])
        v = report.verdicts[0]
        self.assertEqual(v.flakiness, 2 / 3)
        self.assertEqual(v.pass_rate, 3 / 4)
        self.assertEqual(v.history, "PFPP")

    def test_order_of_runs_matters(self):
        # Same multiset of outcomes, different order: different class.
        self.assertEqual(self._classify("failed", "passed"), FLAKY)
        self.assertEqual(self._classify("passed", "failed"), NEWLY_REGRESSED)

    def test_duplicate_identifier_in_one_run_fails_if_any_fails(self):
        report = analyze_runs([
            [_case("d", "passed"), _case("d", "failed")],
            [_case("d", "passed")],
        ])
        (v,) = report.verdicts
        self.assertEqual(v.history, "FP")
        self.assertEqual(v.classification, FLAKY)

    def test_absent_test_is_not_counted_for_that_run(self):
        report = analyze_runs([_run(("a", "passed")), _run(("b", "failed"))])
        by_name = {v.identifier: v for v in report.verdicts}
        self.assertEqual(by_name["a"].history, "P")
        self.assertEqual(by_name["b"].history, "F")
        self.assertEqual(by_name["a"].classification, STABLE_PASS)


class PassRateAndP95Tests(unittest.TestCase):
    def test_pass_rate_is_exact_fraction(self):
        report = analyze_runs([
            _run(("t", "passed")), _run(("t", "passed")), _run(("t", "failed")),
        ])
        self.assertEqual(report.verdicts[0].pass_rate, 2 / 3)

    def test_p95_uses_nearest_rank(self):
        durations = [float(i) for i in range(1, 21)]  # 1..20
        runs = [[_case("t", "passed", d)] for d in durations]
        self.assertEqual(analyze_runs(runs).verdicts[0].duration_p95, 19.0)

    def test_p95_single_value(self):
        report = analyze_runs([[_case("t", "passed", 0.3)]])
        self.assertEqual(report.verdicts[0].duration_p95, 0.3)

    def test_p95_none_without_durations(self):
        report = analyze_runs([[_case("t", "passed")]])
        self.assertIsNone(report.verdicts[0].duration_p95)


class RankingAndRenderingTests(unittest.TestCase):
    def _report(self):
        return analyze_junit_documents([
            _suite(_tc("a", time="0.1"), _tc("b", "<failure/>"), _tc("c", time="0.2")),
            _suite(_tc("a", "<failure/>"), _tc("b", "<failure/>"), _tc("c", time="0.4")),
            _suite(_tc("a", time="0.1"), _tc("b", "<failure/>"), _tc("c", time="0.3")),
        ])

    def test_verdicts_ranked_by_flakiness_then_failures(self):
        report = self._report()
        self.assertEqual([v.identifier for v in report.verdicts], ["pkg.a", "pkg.b", "pkg.c"])
        self.assertEqual(report.verdicts[0].classification, FLAKY)
        self.assertEqual(report.verdicts[1].classification, STABLE_FAIL)
        self.assertEqual(report.verdicts[2].classification, STABLE_PASS)

    def test_json_is_deterministic_and_sorted(self):
        report = self._report()
        first = to_json(report)
        self.assertEqual(first, to_json(self._report()))
        data = json.loads(first)
        self.assertEqual(data["run_count"], 3)
        self.assertEqual(list(data), sorted(data))
        self.assertEqual(data["verdicts"][0]["pass_rate"], 2 / 3)
        self.assertEqual(data["verdicts"][0]["duration_p95"], 0.1)

    def test_markdown_table_rows_follow_ranking(self):
        md = to_markdown(self._report())
        rows = [line for line in md.splitlines() if line.startswith("| ") and "pkg." in line]
        self.assertEqual(len(rows), 3)
        self.assertIn("| 1 | pkg.a | flaky |", rows[0])
        self.assertIn("| 2 | pkg.b | stable_fail |", rows[1])
        self.assertEqual(md, to_markdown(self._report()))

    def test_markdown_escapes_pipes_in_identifiers(self):
        report = analyze_runs([[_case("x|y", "passed")]])
        self.assertIn("x\\|y", to_markdown(report))


if __name__ == "__main__":
    unittest.main()
