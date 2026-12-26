import json
import unittest

from repo_ready.junit_flakiness_d26o7b_143 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    CaseResult,
    aggregate_runs,
    build_report,
    classify,
    parse_junit_xml,
    to_json,
    to_markdown,
)


def case(ident, status, duration=0.1):
    return CaseResult(ident, status, duration)


def run_of(**statuses):
    # keyword names use "__" in place of "." so identifiers stay readable
    return [case(k.replace("__", "."), v) for k, v in statuses.items()]


def history_for(outcomes):
    """Single-test history from a list of statuses (None = absent)."""
    runs = [[case("t", s)] if s is not None else [] for s in outcomes]
    (history,) = aggregate_runs(runs)
    return history


def xml(body):
    return f'<?xml version="1.0"?><testsuites>{body}</testsuites>'


class TestXmlParsing(unittest.TestCase):
    def test_statuses_and_durations_in_document_order(self):
        doc = xml(
            '<testsuite name="s">'
            '<testcase classname="a.B" name="ok" time="0.5"/>'
            '<testcase classname="a.B" name="bad" time="1.25">'
            '<failure message="m">trace</failure></testcase>'
            '<testcase classname="a.B" name="err"><error type="E"/></testcase>'
            '<testcase classname="a.B" name="skip" time="0"><skipped/></testcase>'
            "</testsuite>"
        )
        self.assertEqual(
            parse_junit_xml(doc),
            (
                CaseResult("a.B.ok", PASSED, 0.5),
                CaseResult("a.B.bad", FAILED, 1.25),
                CaseResult("a.B.err", FAILED, 0.0),
                CaseResult("a.B.skip", SKIPPED, 0.0),
            ),
        )

    def test_bare_testsuite_root_is_accepted(self):
        doc = '<testsuite><testcase name="t" time="2"/></testsuite>'
        self.assertEqual(parse_junit_xml(doc), (CaseResult("t", PASSED, 2.0),))

    def test_bytes_input_is_accepted(self):
        doc = '<testsuite><testcase name="t"/></testsuite>'.encode("utf-8")
        self.assertEqual(parse_junit_xml(doc), (CaseResult("t", PASSED, 0.0),))

    def test_doctype_is_rejected(self):
        doc = '<!DOCTYPE testsuites><testsuites><testsuite/></testsuites>'
        with self.assertRaisesRegex(ValueError, "DOCTYPE"):
            parse_junit_xml(doc)

    def test_entity_declaration_in_doctype_is_rejected(self):
        doc = (
            '<?xml version="1.0"?>\n'
            '<!DOCTYPE testsuites [<!ENTITY boom "x">]>\n'
            '<testsuites><testsuite><testcase name="&boom;"/></testsuite></testsuites>'
        )
        with self.assertRaisesRegex(ValueError, "DOCTYPE"):
            parse_junit_xml(doc)

    def test_external_entity_doctype_is_rejected_in_utf8_bytes(self):
        doc = (
            b'<?xml version="1.0"?><!DOCTYPE r SYSTEM "file:///etc/passwd">'
            b"<r><testsuite/></r>"
        )
        with self.assertRaisesRegex(ValueError, "DOCTYPE"):
            parse_junit_xml(doc)

    def test_undefined_entity_reference_fails_closed(self):
        with self.assertRaises(ValueError):
            parse_junit_xml('<testsuite><testcase name="&nope;"/></testsuite>')

    def test_unexpected_root_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "root"):
            parse_junit_xml("<report/>")

    def test_malformed_xml_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "malformed"):
            parse_junit_xml("<testsuites><testsuite>")

    def test_negative_or_nan_time_is_rejected(self):
        for bad in ("-1", "nan", "inf", "soon"):
            doc = f'<testsuite><testcase name="t" time="{bad}"/></testsuite>'
            with self.subTest(time=bad), self.assertRaises(ValueError):
                parse_junit_xml(doc)

    def test_testcase_without_name_is_rejected(self):
        with self.assertRaises(ValueError):
            parse_junit_xml('<testsuite><testcase classname="c"/></testsuite>')


class TestEmptySuites(unittest.TestCase):
    def test_empty_testsuites_yields_no_cases(self):
        self.assertEqual(parse_junit_xml("<testsuites/>"), ())

    def test_suite_without_testcases_yields_no_cases(self):
        self.assertEqual(parse_junit_xml(xml('<testsuite name="e" tests="0"/>')), ())

    def test_no_runs_produces_empty_report(self):
        report = build_report([])
        self.assertEqual(report.runs, 0)
        self.assertEqual(report.tests, ())
        self.assertEqual(report.skipped_only, ())
        self.assertIn("No classified tests.", to_markdown(report))

    def test_runs_with_only_empty_suites(self):
        report = build_report([[], []])
        self.assertEqual(report.runs, 2)
        self.assertEqual(report.tests, ())


class TestSkippedTests(unittest.TestCase):
    def test_skip_is_not_counted_as_pass_or_fail(self):
        h = history_for([FAILED, SKIPPED, PASSED])
        self.assertEqual((h.passed, h.failed, h.skipped, h.executed), (1, 1, 1, 2))
        self.assertEqual(classify(h), FLAKY)

    def test_skip_does_not_break_stable_pass(self):
        self.assertEqual(classify(history_for([PASSED, SKIPPED, PASSED])), STABLE_PASS)

    def test_skip_between_pass_and_fail_is_not_a_transition(self):
        # executed sequence is PASS, FAIL: a single regression despite the gap
        self.assertEqual(
            classify(history_for([PASSED, SKIPPED, FAILED, FAILED])), NEWLY_REGRESSED
        )

    def test_skipped_in_every_run_is_not_classified(self):
        runs = [run_of(a__b=SKIPPED), run_of(a__b=SKIPPED)]
        report = build_report(runs)
        self.assertEqual(report.tests, ())
        self.assertEqual(report.skipped_only, ("a.b",))

    def test_pass_rate_excludes_skips(self):
        runs = [run_of(a__b=PASSED), run_of(a__b=SKIPPED), run_of(a__b=PASSED)]
        (t,) = build_report(runs).tests
        self.assertEqual(t.pass_rate, 1.0)
        self.assertEqual(t.executed, 2)
        self.assertEqual(t.skipped, 1)

    def test_absent_run_is_not_a_skip(self):
        h = history_for([PASSED, None, FAILED])
        self.assertEqual((h.skipped, h.executed), (0, 2))
        self.assertEqual(classify(h), NEWLY_REGRESSED)


class TestMultiRunTransitions(unittest.TestCase):
    def test_stable_pass(self):
        self.assertEqual(classify(history_for([PASSED, PASSED, PASSED])), STABLE_PASS)

    def test_stable_fail(self):
        self.assertEqual(classify(history_for([FAILED, FAILED])), STABLE_FAIL)

    def test_single_run_pass_is_stable_pass(self):
        self.assertEqual(classify(history_for([PASSED])), STABLE_PASS)

    def test_pass_then_fail_is_newly_regressed(self):
        self.assertEqual(classify(history_for([PASSED, PASSED, FAILED, FAILED])), NEWLY_REGRESSED)

    def test_fail_then_pass_is_flaky_not_regression(self):
        self.assertEqual(classify(history_for([FAILED, PASSED])), FLAKY)

    def test_pass_fail_pass_is_flaky(self):
        self.assertEqual(classify(history_for([PASSED, FAILED, PASSED])), FLAKY)

    def test_recovery_after_regression_is_flaky(self):
        self.assertEqual(classify(history_for([PASSED, FAILED, PASSED, FAILED])), FLAKY)

    def test_regression_then_flip_back_and_forth_is_flaky(self):
        self.assertEqual(classify(history_for([PASSED, FAILED, FAILED, PASSED])), FLAKY)

    def test_single_run_fail_is_stable_fail(self):
        self.assertEqual(classify(history_for([FAILED])), STABLE_FAIL)

    def test_never_executed_is_unclassified(self):
        self.assertIsNone(classify(history_for([None, SKIPPED])))

    def test_flakiness_is_fraction_of_status_changes(self):
        runs = [run_of(a__b=PASSED), run_of(a__b=FAILED), run_of(a__b=PASSED),
                run_of(a__b=PASSED)]
        (t,) = build_report(runs).tests
        self.assertEqual(t.flakiness, 2 / 3)
        self.assertEqual(t.pass_rate, 3 / 4)

    def test_exact_pass_rate_and_p95(self):
        durations = [float(i) for i in range(1, 21)]  # 1..20
        runs = [[case("t", PASSED, d)] for d in durations]
        runs[3] = [case("t", FAILED, 4.0)]
        (t,) = build_report(runs).tests
        self.assertEqual(t.executed, 20)
        self.assertEqual(t.pass_rate, 19 / 20)
        # nearest rank: ceil(0.95 * 20) = 19th smallest of 1..20
        self.assertEqual(t.duration_p95_s, 19.0)

    def test_p95_uses_nearest_rank_on_small_sample(self):
        runs = [[case("t", PASSED, 1.0)], [case("t", PASSED, 3.0)]]
        (t,) = build_report(runs).tests
        self.assertEqual(t.duration_p95_s, 3.0)

    def test_repeated_identifier_in_one_run_fails_if_any_case_fails(self):
        runs = [[case("t", PASSED, 1.0), case("t", FAILED, 2.0)]]
        (t,) = build_report(runs).tests
        self.assertEqual((t.failed, t.passed), (1, 0))
        self.assertEqual(t.duration_p95_s, 3.0)


class TestTriageOutput(unittest.TestCase):
    def sample_runs(self):
        return [
            [case("z.flaky", PASSED), case("a.reg", PASSED), case("m.bad", FAILED),
             case("q.ok", PASSED), case("s.skip", SKIPPED)],
            [case("z.flaky", FAILED), case("a.reg", FAILED), case("m.bad", FAILED),
             case("q.ok", PASSED), case("s.skip", SKIPPED)],
            [case("z.flaky", PASSED), case("a.reg", FAILED), case("m.bad", FAILED),
             case("q.ok", PASSED)],
        ]

    def test_classifications_in_report(self):
        report = build_report(self.sample_runs())
        by_id = {t.identifier: t.classification for t in report.tests}
        self.assertEqual(by_id, {
            "z.flaky": FLAKY,
            "a.reg": NEWLY_REGRESSED,
            "m.bad": STABLE_FAIL,
            "q.ok": STABLE_PASS,
        })
        self.assertEqual(report.skipped_only, ("s.skip",))

    def test_ranking_by_flakiness_then_failures_then_name(self):
        report = build_report(self.sample_runs())
        order = [t.identifier for t in report.tests]
        # flakiness: z.flaky 2/2, a.reg 1/2, m.bad and q.ok 0;
        # m.bad has more failures than q.ok so it ranks first among them.
        self.assertEqual(order, ["z.flaky", "a.reg", "m.bad", "q.ok"])
        self.assertEqual([t.rank for t in report.tests], [1, 2, 3, 4])

    def test_json_is_sorted_and_stable(self):
        runs = self.sample_runs()
        first = to_json(build_report(runs))
        second = to_json(build_report(runs))
        self.assertEqual(first, second)
        self.assertTrue(first.endswith("\n"))
        data = json.loads(first)
        self.assertEqual(list(data.keys()), sorted(data.keys()))
        self.assertEqual(data["summary"]["classifications"][NEWLY_REGRESSED], 1)
        self.assertEqual(data["tests"][0]["identifier"], "z.flaky")
        self.assertEqual(first, json.dumps(data, sort_keys=True, indent=2) + "\n")

    def test_markdown_table_rows_match_ranking(self):
        md = to_markdown(build_report(self.sample_runs()))
        rows = [
            line for line in md.splitlines()
            if line.startswith("| ") and "Rank" not in line and "---" not in line
        ]
        self.assertEqual(len(rows), 4)
        self.assertIn("| 1 | z.flaky | flaky |", rows[0])
        self.assertIn("| 2 | a.reg | newly_regressed |", rows[1])

    def test_markdown_escapes_pipes_in_identifiers(self):
        report = build_report([[case("a|b", PASSED)]])
        self.assertIn("a\\|b", to_markdown(report))

    def test_markdown_lists_skipped_only_tests(self):
        report = build_report([[case("only.skip", SKIPPED)]])
        self.assertIn("- only.skip", to_markdown(report))
        self.assertEqual(json.loads(to_json(report))["summary"]["skipped_only"], ["only.skip"])


if __name__ == "__main__":
    unittest.main()
