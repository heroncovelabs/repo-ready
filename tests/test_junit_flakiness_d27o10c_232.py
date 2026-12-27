import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d27o10c_232 import (
    FLAKY,
    NEWLY_REGRESSED,
    STABLE_FAIL,
    STABLE_PASS,
    UnsafeXMLError,
    analyze_runs,
    parse_junit_run,
)


def suite(*cases: str) -> str:
    return '<?xml version="1.0" encoding="UTF-8"?>\n<testsuites><testsuite name="s">' + "".join(cases) + "</testsuite></testsuites>"


def ok(name: str, time: str | None = None, cls: str = "pkg.t") -> str:
    t = f' time="{time}"' if time is not None else ""
    return f'<testcase classname="{cls}" name="{name}"{t}/>'


def bad(name: str, time: str | None = None, cls: str = "pkg.t") -> str:
    t = f' time="{time}"' if time is not None else ""
    return f'<testcase classname="{cls}" name="{name}"{t}><failure message="x">secret</failure></testcase>'


def skip(name: str, cls: str = "pkg.t") -> str:
    return f'<testcase classname="{cls}" name="{name}"><skipped/></testcase>'


def run_for(name: str, outcome: str) -> str:
    """Single-test run with the given outcome: 'p', 'f' or 's'."""
    return suite({"p": ok, "f": bad, "s": skip}[outcome](name))


def history(name: str, outcomes: str):
    return analyze_runs([run_for(name, o) for o in outcomes])


DOCTYPE_DOC = (
    '<?xml version="1.0"?>\n<!DOCTYPE testsuites [<!ENTITY e "boom">]>'
    '<testsuites><testsuite><testcase classname="c" name="n">'
    "<failure>&e;</failure></testcase></testsuite></testsuites>"
)


class TestXmlEntityRejection(unittest.TestCase):
    def test_plain_xml_without_doctype_is_parsed(self):
        cases = parse_junit_run(suite(ok("a"), bad("b")))
        self.assertEqual([c.identifier for c in cases], ["pkg.t.a", "pkg.t.b"])

    def test_doctype_with_entity_in_str_is_refused(self):
        with self.assertRaises(UnsafeXMLError):
            parse_junit_run(DOCTYPE_DOC)

    def test_doctype_with_entity_in_utf8_bytes_is_refused(self):
        with self.assertRaises(UnsafeXMLError):
            parse_junit_run(DOCTYPE_DOC.encode("utf-8"))

    def test_doctype_in_utf16_with_bom_is_refused(self):
        with self.assertRaises(UnsafeXMLError):
            parse_junit_run(DOCTYPE_DOC.encode("utf-16"))

    def test_doctype_in_utf16_without_bom_is_refused(self):
        # Expat detects UTF-16 without a BOM by itself, so a byte or text
        # search for "<!DOCTYPE" would miss this.  The parser must refuse it.
        data = DOCTYPE_DOC.encode("utf-16-le")
        self.assertNotIn(b"<!DOCTYPE", data)
        with self.assertRaises(UnsafeXMLError):
            parse_junit_run(data)

    def test_doctype_in_utf16_be_without_bom_is_refused(self):
        with self.assertRaises(UnsafeXMLError):
            parse_junit_run(DOCTYPE_DOC.encode("utf-16-be"))

    def test_text_decoded_from_utf16_without_bom_is_refused(self):
        text = DOCTYPE_DOC.encode("utf-16-le").decode("utf-16-le")
        self.assertTrue(text.startswith("<?xml"))
        with self.assertRaises(UnsafeXMLError):
            parse_junit_run(text)

    def test_doctype_after_comment_is_refused(self):
        with self.assertRaises(UnsafeXMLError):
            parse_junit_run("<!-- hi --><!DOCTYPE x [<!ENTITY e 'a'>]><x/>")

    def test_entity_reference_without_declaration_is_malformed(self):
        with self.assertRaises(ValueError) as ctx:
            parse_junit_run(suite("<testcase name='&nope;'/>"))
        self.assertNotIsInstance(ctx.exception, UnsafeXMLError)

    def test_doctype_refusal_is_fail_closed_value_error(self):
        self.assertTrue(issubclass(UnsafeXMLError, ValueError))

    def test_malformed_xml_message_has_no_content(self):
        with self.assertRaises(ValueError) as ctx:
            parse_junit_run("<testsuites><secret-token-42")
        self.assertNotIn("secret-token-42", str(ctx.exception))

    def test_non_text_input_is_type_error(self):
        with self.assertRaises(TypeError):
            parse_junit_run(123)  # type: ignore[arg-type]

    def test_invalid_time_is_rejected(self):
        for value in ("abc", "-1", "nan", "inf"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                parse_junit_run(suite(ok("a", time=value)))


class TestRunParsing(unittest.TestCase):
    def test_empty_document_has_no_cases(self):
        self.assertEqual(parse_junit_run(""), ())
        self.assertEqual(parse_junit_run("  \n"), ())
        self.assertEqual(parse_junit_run(b""), ())

    def test_empty_suite_has_no_cases(self):
        self.assertEqual(parse_junit_run('<testsuites><testsuite name="e"/></testsuites>'), ())

    def test_skipped_case_is_skip_status(self):
        (case,) = parse_junit_run(suite(skip("s")))
        self.assertEqual(case.status, "skipped")

    def test_error_element_counts_as_failure(self):
        (case,) = parse_junit_run(suite('<testcase classname="c" name="e"><error/></testcase>'))
        self.assertEqual(case.status, "failed")


class TestMultiRunClassification(unittest.TestCase):
    def test_always_passing_is_stable_pass(self):
        report = history("t", "ppp")
        (t,) = report.tests
        self.assertEqual(t.classification, STABLE_PASS)
        self.assertEqual(t.pass_rate, Fraction(1))

    def test_always_failing_is_stable_fail(self):
        (t,) = history("t", "fff").tests
        self.assertEqual(t.classification, STABLE_FAIL)
        self.assertEqual(t.pass_rate, Fraction(0))

    def test_pass_then_fail_is_newly_regressed(self):
        (t,) = history("t", "pf").tests
        self.assertEqual(t.classification, NEWLY_REGRESSED)

    def test_pass_then_persistent_failures_is_newly_regressed(self):
        (t,) = history("t", "ppff").tests
        self.assertEqual(t.classification, NEWLY_REGRESSED)

    def test_fail_then_pass_is_flaky(self):
        (t,) = history("t", "fp").tests
        self.assertEqual(t.classification, FLAKY)

    def test_alternating_is_flaky(self):
        (t,) = history("t", "pfpf").tests
        self.assertEqual(t.classification, FLAKY)

    def test_pass_fail_pass_is_flaky(self):
        (t,) = history("t", "pfp").tests
        self.assertEqual(t.classification, FLAKY)

    def test_failure_before_recent_regression_is_flaky(self):
        (t,) = history("t", "fpf").tests
        self.assertEqual(t.classification, FLAKY)

    def test_exact_pass_rate_and_flip_rate(self):
        (t,) = history("t", "pfpp").tests
        self.assertEqual(t.pass_rate, Fraction(3, 4))
        self.assertEqual(t.flip_rate, Fraction(2, 3))
        self.assertEqual((t.executed_runs, t.passed_runs, t.failed_runs), (4, 3, 1))

    def test_single_run_has_zero_flip_rate(self):
        (t,) = history("t", "f").tests
        self.assertEqual(t.flip_rate, Fraction(0))
        self.assertEqual(t.classification, STABLE_FAIL)

    def test_duration_p95_nearest_rank(self):
        runs = [suite(ok("t", time=str(v))) for v in range(1, 21)]
        (t,) = analyze_runs(runs).tests
        self.assertEqual(t.duration_p95, 19.0)

    def test_duration_p95_none_without_times(self):
        (t,) = analyze_runs([suite(ok("t")), suite(ok("t"))]).tests
        self.assertIsNone(t.duration_p95)

    def test_failing_run_durations_are_included_in_p95(self):
        runs = [suite(ok("t", time="1.0")), suite(bad("t", time="9.0"))]
        (t,) = analyze_runs(runs).tests
        self.assertEqual(t.duration_p95, 9.0)

    def test_test_absent_from_some_runs_counts_only_where_present(self):
        runs = [suite(ok("a")), suite(ok("b")), suite(bad("a"))]
        report = analyze_runs(runs)
        a = next(t for t in report.tests if t.identifier == "pkg.t.a")
        self.assertEqual(a.executed_runs, 2)
        self.assertEqual(a.classification, NEWLY_REGRESSED)

    def test_run_order_matters(self):
        self.assertEqual(history("t", "pf").tests[0].classification, NEWLY_REGRESSED)
        self.assertEqual(history("t", "fp").tests[0].classification, FLAKY)


class TestSkippedAndEmpty(unittest.TestCase):
    def test_skipped_run_does_not_count_towards_pass_rate(self):
        (t,) = history("t", "psp").tests
        self.assertEqual(t.executed_runs, 2)
        self.assertEqual(t.pass_rate, Fraction(1))
        self.assertEqual(t.classification, STABLE_PASS)

    def test_skip_between_pass_and_fail_still_newly_regressed(self):
        (t,) = history("t", "psf").tests
        self.assertEqual(t.classification, NEWLY_REGRESSED)

    def test_skip_does_not_break_flip_detection(self):
        (t,) = history("t", "pfsp").tests
        self.assertEqual(t.classification, FLAKY)
        self.assertEqual(t.flip_rate, Fraction(2, 2))

    def test_only_skipped_test_is_listed_not_classified(self):
        report = history("t", "ss")
        self.assertEqual(report.tests, ())
        self.assertEqual(report.skipped_only, ("pkg.t.t",))

    def test_skipped_durations_are_excluded_from_p95(self):
        runs = [suite('<testcase classname="c" name="t" time="50"><skipped/></testcase>'), suite(ok("t", time="2", cls="c"))]
        report = analyze_runs(runs)
        (t,) = [x for x in report.tests if x.identifier == "c.t"]
        self.assertEqual(t.duration_p95, 2.0)

    def test_empty_suite_run_does_not_change_classification(self):
        runs = [run_for("t", "p"), suite(), run_for("t", "f")]
        report = analyze_runs(runs)
        self.assertEqual(report.run_count, 3)
        self.assertEqual(report.tests[0].executed_runs, 2)
        self.assertEqual(report.tests[0].classification, NEWLY_REGRESSED)

    def test_no_runs_gives_empty_report(self):
        report = analyze_runs([])
        self.assertEqual(report.run_count, 0)
        self.assertEqual(report.tests, ())
        self.assertIn("No executed tests", report.to_markdown())

    def test_only_empty_suites_gives_empty_report(self):
        report = analyze_runs(["", suite()])
        self.assertEqual(report.run_count, 2)
        self.assertEqual(report.tests, ())
        self.assertEqual(report.skipped_only, ())

    def test_duplicate_case_in_one_run_fail_wins(self):
        runs = [suite(ok("t"), bad("t")), suite(ok("t"))]
        (t,) = analyze_runs(runs).tests
        self.assertEqual((t.executed_runs, t.failed_runs), (2, 1))
        self.assertEqual(t.classification, FLAKY)

    def test_invalid_run_raises_for_that_run(self):
        with self.assertRaises(UnsafeXMLError):
            analyze_runs([suite(ok("a")), DOCTYPE_DOC])


class TestDeterministicOutput(unittest.TestCase):
    def setUp(self):
        self.runs = [
            suite(ok("steady"), bad("broken"), ok("wobbly"), ok("regress"), ok("always"), skip("never")),
            suite(bad("steady"), bad("broken"), bad("wobbly"), ok("regress"), ok("always"), skip("never")),
            suite(ok("steady"), bad("broken"), ok("wobbly"), bad("regress"), ok("always")),
        ]

    def test_json_is_sorted_and_stable(self):
        first = analyze_runs(self.runs).to_json()
        second = analyze_runs(list(self.runs)).to_json()
        self.assertEqual(first, second)
        document = json.loads(first)
        self.assertEqual(list(document), sorted(document))
        self.assertEqual(json.dumps(document, sort_keys=True, indent=2) + "\n", first)

    def test_json_counts_and_skipped_only(self):
        document = json.loads(analyze_runs(self.runs).to_json())
        self.assertEqual(document["counts"], {STABLE_PASS: 1, STABLE_FAIL: 1, FLAKY: 2, NEWLY_REGRESSED: 1})
        self.assertEqual(document["skipped_only"], ["pkg.t.never"])
        self.assertEqual(document["run_count"], 3)

    def test_json_test_entries_have_exact_pass_fraction(self):
        document = json.loads(analyze_runs(self.runs).to_json())
        wobbly = next(t for t in document["tests"] if t["identifier"] == "pkg.t.wobbly")
        self.assertEqual(wobbly["pass_fraction"], "2/3")
        self.assertEqual(wobbly["classification"], FLAKY)

    def test_triage_ranks_by_flakiness_then_failures(self):
        ranked = [t.identifier for t in analyze_runs(self.runs).triage]
        # steady and wobbly: p,f,p (flip 1, failed 1; tie broken by name);
        # regress: p,p,f (flip 1/2, failed 1); broken: f,f,f (flip 0, failed 3);
        # always: p,p,p (flip 0, failed 0)
        self.assertEqual(ranked[0], "pkg.t.steady")
        self.assertEqual(ranked[1], "pkg.t.wobbly")
        self.assertEqual(ranked[2], "pkg.t.regress")
        self.assertEqual(ranked[3], "pkg.t.broken")
        self.assertEqual(ranked[4], "pkg.t.always")

    def test_triage_breaks_ties_by_failure_count(self):
        runs = [suite(ok("a"), ok("b")), suite(bad("a"), bad("b")), suite(ok("a"), bad("b"))]
        report = analyze_runs(runs)
        # a: pass,fail,pass -> flip 1, failed 1; b: pass,fail,fail -> flip 1/2
        self.assertEqual([t.identifier for t in report.triage], ["pkg.t.a", "pkg.t.b"])

    def test_markdown_table_has_rows_in_triage_order(self):
        md = analyze_runs(self.runs).to_markdown()
        rows = [line for line in md.splitlines() if line.startswith("| ") and not line.startswith(("| Rank", "| ---"))]
        self.assertEqual(len(rows), 5)
        self.assertIn("| 1 | pkg.t.steady | flaky |", rows[0])
        self.assertIn("| 4 | pkg.t.broken | stable_fail |", rows[3])
        self.assertIn("| 2/3 |", md)
        self.assertIn("Never executed", md)
        self.assertIn("- pkg.t.never", md)

    def test_markdown_is_deterministic(self):
        self.assertEqual(analyze_runs(self.runs).to_markdown(), analyze_runs(self.runs).to_markdown())

    def test_markdown_escapes_pipe_in_identifier(self):
        md = analyze_runs([suite(ok("a|b"))]).to_markdown()
        self.assertIn("pkg.t.a\\|b", md)

    def test_markdown_shows_p95_only_when_known(self):
        md = analyze_runs([suite(ok("a", time="1.5"))]).to_markdown()
        self.assertIn("| 1.500 |", md)
        md2 = analyze_runs([suite(ok("a"))]).to_markdown()
        self.assertTrue(md2.splitlines()[-1].endswith("|  |") or "|  |" in md2)


if __name__ == "__main__":
    unittest.main()
