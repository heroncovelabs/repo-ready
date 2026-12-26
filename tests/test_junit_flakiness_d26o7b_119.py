import json
import unittest

from repo_ready.junit_flakiness_d26o7b_119 import (
    FLAKY,
    NEWLY_REGRESSED,
    STABLE_FAIL,
    STABLE_PASS,
    JUnitParseError,
    TestCaseResult,
    build_report,
    parse_junit_xml,
)


def suite(*cases: str) -> str:
    return '<?xml version="1.0"?><testsuites><testsuite name="s">' + "".join(cases) + "</testsuite></testsuites>"


def ok(name: str, time: str = "0.1") -> str:
    return f'<testcase classname="pkg.t" name="{name}" time="{time}"/>'


def bad(name: str, time: str = "0.1") -> str:
    return f'<testcase classname="pkg.t" name="{name}" time="{time}"><failure message="x"/></testcase>'


def skip(name: str) -> str:
    return f'<testcase classname="pkg.t" name="{name}"><skipped/></testcase>'


def run(*cases: str):
    return parse_junit_xml(suite(*cases))


def history_for(report, identifier):
    matches = [h for h in report.histories if h.identifier == identifier]
    assert len(matches) == 1, identifier
    return matches[0]


class ParseTests(unittest.TestCase):
    def test_parses_passed_failed_and_skipped_statuses(self):
        cases = run(ok("a"), bad("b"), skip("c"))
        self.assertEqual(
            [(c.identifier, c.status) for c in cases],
            [("pkg.t.a", "passed"), ("pkg.t.b", "failed"), ("pkg.t.c", "skipped")],
        )

    def test_error_element_counts_as_failed(self):
        cases = parse_junit_xml(
            '<testsuite><testcase classname="c" name="e"><error type="E"/></testcase></testsuite>'
        )
        self.assertEqual(cases[0].status, "failed")

    def test_duration_is_read_from_time_attribute(self):
        self.assertEqual(run(ok("a", "1.5"))[0].duration, 1.5)

    def test_missing_time_defaults_to_zero(self):
        cases = parse_junit_xml('<testsuite><testcase name="n"/></testsuite>')
        self.assertEqual(cases[0].duration, 0.0)

    def test_invalid_time_is_rejected(self):
        with self.assertRaises(JUnitParseError):
            parse_junit_xml('<testsuite><testcase name="n" time="fast"/></testsuite>')

    def test_negative_time_is_rejected(self):
        with self.assertRaises(JUnitParseError):
            parse_junit_xml('<testsuite><testcase name="n" time="-1"/></testsuite>')

    def test_empty_testsuites_yields_no_cases(self):
        self.assertEqual(parse_junit_xml('<testsuites><testsuite name="x" tests="0"/></testsuites>'), ())

    def test_empty_and_whitespace_input_yields_no_cases(self):
        self.assertEqual(parse_junit_xml(""), ())
        self.assertEqual(parse_junit_xml("  \n"), ())

    def test_bytes_input_is_accepted(self):
        self.assertEqual(parse_junit_xml(suite(ok("a")).encode("utf-8"))[0].status, "passed")

    def test_non_utf8_bytes_are_rejected(self):
        with self.assertRaises(JUnitParseError):
            parse_junit_xml(b"<testsuite>\xff</testsuite>")

    def test_non_string_input_is_type_error(self):
        with self.assertRaises(TypeError):
            parse_junit_xml(None)  # type: ignore[arg-type]

    def test_malformed_xml_is_rejected_without_echoing_content(self):
        with self.assertRaises(JUnitParseError) as ctx:
            parse_junit_xml("<testsuite><testcase name='hunter2'></testsuite>")
        self.assertNotIn("hunter2", str(ctx.exception))


class EntityRejectionTests(unittest.TestCase):
    def test_rejects_doctype(self):
        with self.assertRaises(JUnitParseError):
            parse_junit_xml('<!DOCTYPE testsuites><testsuites/>')

    def test_rejects_doctype_after_xml_declaration(self):
        with self.assertRaises(JUnitParseError):
            parse_junit_xml('<?xml version="1.0"?>\n<!DOCTYPE testsuites SYSTEM "x.dtd"><testsuites/>')

    def test_rejects_internal_entity_declaration(self):
        payload = (
            '<?xml version="1.0"?><!DOCTYPE t [<!ENTITY a "AAAA">]>'
            '<testsuite><testcase name="&a;"/></testsuite>'
        )
        with self.assertRaises(JUnitParseError):
            parse_junit_xml(payload)

    def test_rejects_external_entity_declaration(self):
        payload = (
            '<!DOCTYPE t [<!ENTITY xxe SYSTEM "file:///etc/passwd">]>'
            '<testsuite><testcase name="&xxe;"/></testsuite>'
        )
        with self.assertRaises(JUnitParseError):
            parse_junit_xml(payload)

    def test_rejects_bare_entity_declaration_without_doctype(self):
        with self.assertRaises(JUnitParseError):
            parse_junit_xml('<!ENTITY a "x"><testsuite/>')

    def test_rejects_doctype_in_bytes_input(self):
        with self.assertRaises(JUnitParseError):
            parse_junit_xml(b'<!DOCTYPE testsuite><testsuite/>')

    def test_comments_and_cdata_are_still_accepted(self):
        cases = parse_junit_xml(
            '<!-- note --><testsuite><testcase name="a"><system-out><![CDATA[<x>]]></system-out></testcase></testsuite>'
        )
        self.assertEqual(cases[0].status, "passed")


class ClassificationTests(unittest.TestCase):
    def test_stable_pass(self):
        report = build_report([run(ok("a")), run(ok("a")), run(ok("a"))])
        self.assertEqual(history_for(report, "pkg.t.a").classification, STABLE_PASS)

    def test_stable_fail(self):
        report = build_report([run(bad("a")), run(bad("a"))])
        self.assertEqual(history_for(report, "pkg.t.a").classification, STABLE_FAIL)

    def test_newly_regressed_pass_then_fail(self):
        report = build_report([run(ok("a")), run(ok("a")), run(bad("a")), run(bad("a"))])
        self.assertEqual(history_for(report, "pkg.t.a").classification, NEWLY_REGRESSED)

    def test_single_transition_pass_to_fail_is_newly_regressed(self):
        report = build_report([run(ok("a")), run(bad("a"))])
        self.assertEqual(history_for(report, "pkg.t.a").classification, NEWLY_REGRESSED)

    def test_fail_then_recovery_is_flaky(self):
        report = build_report([run(bad("a")), run(ok("a"))])
        self.assertEqual(history_for(report, "pkg.t.a").classification, FLAKY)

    def test_alternating_outcomes_are_flaky(self):
        report = build_report([run(ok("a")), run(bad("a")), run(ok("a")), run(bad("a"))])
        self.assertEqual(history_for(report, "pkg.t.a").classification, FLAKY)

    def test_regression_then_recovery_is_flaky_not_newly_regressed(self):
        report = build_report([run(ok("a")), run(bad("a")), run(ok("a"))])
        self.assertEqual(history_for(report, "pkg.t.a").classification, FLAKY)

    def test_pass_rate_is_exact(self):
        report = build_report([run(ok("a")), run(bad("a")), run(ok("a"))])
        h = history_for(report, "pkg.t.a")
        self.assertEqual(h.pass_count, 2)
        self.assertEqual(h.fail_count, 1)
        self.assertEqual(h.pass_rate_fraction, "2/3")
        self.assertEqual(h.pass_rate, 2 / 3)

    def test_flakiness_score_counts_transitions(self):
        report = build_report([run(ok("a")), run(bad("a")), run(ok("a")), run(ok("a"))])
        self.assertEqual(history_for(report, "pkg.t.a").flakiness_score, 2 / 3)

    def test_single_run_has_zero_flakiness(self):
        report = build_report([run(bad("a"))])
        self.assertEqual(history_for(report, "pkg.t.a").flakiness_score, 0.0)

    def test_test_absent_from_some_runs_uses_only_observed_runs(self):
        report = build_report([run(ok("a")), run(), run(ok("a"))])
        h = history_for(report, "pkg.t.a")
        self.assertEqual(h.run_count, 2)
        self.assertEqual(h.classification, STABLE_PASS)


class SkippedTests(unittest.TestCase):
    def test_skipped_runs_do_not_count_as_passes_or_failures(self):
        report = build_report([run(bad("a")), run(skip("a")), run(bad("a"))])
        h = history_for(report, "pkg.t.a")
        self.assertEqual(h.run_count, 2)
        self.assertEqual(h.fail_count, 2)
        self.assertEqual(h.pass_count, 0)
        self.assertEqual(h.skipped_runs, 1)
        self.assertEqual(h.classification, STABLE_FAIL)

    def test_skipped_run_does_not_break_transition_detection(self):
        report = build_report([run(ok("a")), run(skip("a")), run(bad("a"))])
        self.assertEqual(history_for(report, "pkg.t.a").classification, NEWLY_REGRESSED)

    def test_skipped_runs_are_excluded_from_pass_rate(self):
        report = build_report([run(ok("a")), run(skip("a")), run(skip("a")), run(ok("a"))])
        h = history_for(report, "pkg.t.a")
        self.assertEqual(h.pass_rate_fraction, "2/2")
        self.assertEqual(h.pass_rate, 1.0)

    def test_skipped_runs_are_excluded_from_duration_p95(self):
        report = build_report([run(ok("a", "1.0")), run(skip("a")), run(ok("a", "2.0"))])
        self.assertEqual(history_for(report, "pkg.t.a").duration_p95, 2.0)

    def test_test_skipped_in_every_run_is_not_classified(self):
        report = build_report([run(skip("a")), run(skip("a"))])
        self.assertEqual(report.histories, ())
        self.assertEqual(report.skipped_only, ("pkg.t.a",))

    def test_skipped_only_test_is_listed_in_json_and_markdown(self):
        report = build_report([run(skip("a"))])
        self.assertEqual(json.loads(report.to_json())["skipped_only"], ["pkg.t.a"])
        self.assertIn("Skipped in every run", report.to_markdown())


class EmptyInputTests(unittest.TestCase):
    def test_no_runs_gives_empty_report(self):
        report = build_report([])
        self.assertEqual(report.run_count, 0)
        self.assertEqual(report.histories, ())
        self.assertEqual(report.counts(), {STABLE_PASS: 0, STABLE_FAIL: 0, FLAKY: 0, NEWLY_REGRESSED: 0})

    def test_runs_with_empty_suites_give_empty_report(self):
        report = build_report([parse_junit_xml("<testsuites/>"), parse_junit_xml("")])
        self.assertEqual(report.run_count, 2)
        self.assertEqual(report.histories, ())
        self.assertEqual(json.loads(report.to_json())["tests"], [])

    def test_empty_report_markdown_has_header_and_no_rows(self):
        md = build_report([]).to_markdown()
        self.assertIn("Runs analysed: 0", md)
        self.assertNotIn("| 1 |", md)


class DurationTests(unittest.TestCase):
    def test_p95_uses_nearest_rank(self):
        durations = [str(i) for i in range(1, 21)]  # 1..20
        runs = [run(ok("a", d)) for d in durations]
        self.assertEqual(history_for(build_report(runs), "pkg.t.a").duration_p95, 19.0)

    def test_p95_of_single_sample_is_that_sample(self):
        self.assertEqual(history_for(build_report([run(ok("a", "0.25"))]), "pkg.t.a").duration_p95, 0.25)

    def test_p95_is_per_test_across_runs(self):
        report = build_report([run(ok("a", "1.0"), ok("b", "9.0")), run(ok("a", "3.0"), ok("b", "1.0"))])
        self.assertEqual(history_for(report, "pkg.t.a").duration_p95, 3.0)
        self.assertEqual(history_for(report, "pkg.t.b").duration_p95, 9.0)


class RankingAndOutputTests(unittest.TestCase):
    def setUp(self):
        self.runs = [
            run(ok("steady"), bad("broken"), ok("wobbly"), ok("regress")),
            run(ok("steady"), bad("broken"), bad("wobbly"), bad("regress")),
            run(ok("steady"), bad("broken"), ok("wobbly"), bad("regress")),
        ]

    def test_ranking_by_flakiness_then_failures_then_identifier(self):
        report = build_report(self.runs)
        self.assertEqual(
            [h.identifier for h in report.histories],
            ["pkg.t.wobbly", "pkg.t.regress", "pkg.t.broken", "pkg.t.steady"],
        )

    def test_json_is_deterministic_and_sorted(self):
        first = build_report(self.runs).to_json()
        second = build_report(list(self.runs)).to_json()
        self.assertEqual(first, second)
        data = json.loads(first)
        self.assertEqual(data["summary"][FLAKY], 1)
        self.assertEqual(data["summary"][STABLE_FAIL], 1)
        self.assertEqual(data["summary"][STABLE_PASS], 1)
        self.assertEqual(data["summary"][NEWLY_REGRESSED], 1)
        self.assertEqual(list(data.keys()), sorted(data.keys()))
        self.assertEqual(data["tests"][0]["identifier"], "pkg.t.wobbly")
        self.assertEqual(data["tests"][0]["pass_rate_fraction"], "2/3")

    def test_markdown_rows_follow_ranking(self):
        md = build_report(self.runs).to_markdown()
        rows = [line for line in md.splitlines() if line.startswith("| ") and line[2:3].isdigit()]
        self.assertEqual(len(rows), 4)
        self.assertIn("pkg.t.wobbly", rows[0])
        self.assertIn("pkg.t.steady", rows[3])
        self.assertIn("newly_regressed", rows[1])
        self.assertIn("2/3", rows[0])

    def test_markdown_escapes_pipes_in_identifiers(self):
        report = build_report([parse_junit_xml('<testsuite><testcase name="a|b"/></testsuite>')])
        self.assertIn("a\\|b", report.to_markdown())

    def test_duplicate_case_in_one_run_prefers_failure(self):
        report = build_report([run(ok("a"), bad("a"))])
        self.assertEqual(history_for(report, "pkg.t.a").classification, STABLE_FAIL)
        self.assertEqual(history_for(report, "pkg.t.a").run_count, 1)


if __name__ == "__main__":
    unittest.main()
