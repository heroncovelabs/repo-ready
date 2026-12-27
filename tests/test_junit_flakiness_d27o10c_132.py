import json
import unittest
from decimal import Decimal
from fractions import Fraction

from repo_ready.junit_flakiness_d27o10c_132 import (
    CATEGORY_FLAKY,
    CATEGORY_NEWLY_REGRESSED,
    CATEGORY_STABLE_FAIL,
    CATEGORY_STABLE_PASS,
    FAILED,
    PASSED,
    SKIPPED,
    JUnitCase,
    analyze_outcomes,
    analyze_runs,
    classify_statuses,
    parse_junit_xml,
    render_json,
    render_markdown,
)

BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
DOCTYPE_DOC = (
    '<?xml version="1.0" encoding="UTF-8"?>\n'
    '<!DOCTYPE r [<!ENTITY e "expanded">]>\n'
    "<testsuites><testsuite><testcase classname=\"a\" name=\"t\">"
    "<system-out>&e;</system-out></testcase></testsuite></testsuites>"
)


def run_xml(*cases: str) -> str:
    """Build one JUnit document; each case is a ``name:status[:time]`` triple."""
    parts = []
    for spec in cases:
        bits = spec.split(":")
        name, status = bits[0], bits[1]
        attrs = f' classname="mod" name="{name}"'
        if len(bits) > 2:
            attrs += f' time="{bits[2]}"'
        if status == "pass":
            parts.append(f"<testcase{attrs}/>")
        elif status == "fail":
            parts.append(f"<testcase{attrs}><failure message=\"x\"/></testcase>")
        elif status == "skip":
            parts.append(f"<testcase{attrs}><skipped/></testcase>")
        else:
            raise AssertionError(status)
    return "<testsuites><testsuite>" + "".join(parts) + "</testsuite></testsuites>"


def by_name(report, identifier):
    return next(test for test in report.tests if test.identifier == identifier)


class TestXmlParsing(unittest.TestCase):
    def test_parses_cases_across_nested_suites_with_status_and_time(self):
        xml = (
            '<testsuites><testsuite name="s">'
            '<testcase classname="pkg.a" name="ok" time="0.5"/>'
            '<testcase classname="pkg.a" name="bad"><failure/></testcase>'
            '<testcase classname="pkg.b" name="err"><error/></testcase>'
            '<testcase classname="pkg.b" name="skip"><skipped/></testcase>'
            "</testsuite></testsuites>"
        )
        cases = parse_junit_xml(xml)
        self.assertEqual(
            cases,
            (
                JUnitCase("pkg.a.ok", PASSED, Decimal("0.5")),
                JUnitCase("pkg.a.bad", FAILED, None),
                JUnitCase("pkg.b.err", FAILED, None),
                JUnitCase("pkg.b.skip", SKIPPED, None),
            ),
        )

    def test_doctype_is_rejected_for_utf8_text_and_bytes(self):
        with self.assertRaisesRegex(ValueError, "DOCTYPE"):
            parse_junit_xml(DOCTYPE_DOC)
        with self.assertRaisesRegex(ValueError, "DOCTYPE"):
            parse_junit_xml(DOCTYPE_DOC.encode("utf-8"))

    def test_doctype_without_internal_subset_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "DOCTYPE"):
            parse_junit_xml('<!DOCTYPE testsuites SYSTEM "http://x/y.dtd"><testsuites/>')

    def test_entity_declarations_are_never_expanded(self):
        # Without a DOCTYPE the reference is undefined and must not expand.
        with self.assertRaises(ValueError):
            parse_junit_xml('<testsuites><testcase name="&e;"/></testsuites>')

    def test_utf16_doctype_with_byte_order_mark_is_rejected(self):
        # Bytes-level search for b"<!DOCTYPE" would miss this encoding.
        data = DOCTYPE_DOC.replace('encoding="UTF-8"', "").encode("utf-16")
        self.assertNotIn(b"<!DOCTYPE", data)
        with self.assertRaisesRegex(ValueError, "DOCTYPE"):
            parse_junit_xml(data)

    def test_utf16_doctype_without_byte_order_mark_is_rejected(self):
        # expat detects UTF-16 without a BOM by itself; the parser target must refuse it.
        data = DOCTYPE_DOC.replace('encoding="UTF-8"', "").encode("utf-16-le")
        self.assertNotIn(b"<!DOCTYPE", data)
        with self.assertRaisesRegex(ValueError, "DOCTYPE"):
            parse_junit_xml(data)

    def test_utf16_doctype_without_byte_order_mark_as_text_is_rejected(self):
        # Bytes that are UTF-16 but were decoded as UTF-8 text must still be refused.
        raw = DOCTYPE_DOC.replace('encoding="UTF-8"', "").encode("utf-16-le")
        text = raw.decode("utf-8", errors="replace")
        self.assertNotIn("<!DOCTYPE", text)
        with self.assertRaisesRegex(ValueError, "DOCTYPE"):
            parse_junit_xml(text)

    def test_leading_bom_in_text_is_ignored(self):
        self.assertEqual(
            parse_junit_xml(BOM + run_xml("t:pass")),
            (JUnitCase("mod.t", PASSED, None),),
        )

    def test_malformed_xml_is_rejected_without_leaking_content(self):
        with self.assertRaises(ValueError) as ctx:
            parse_junit_xml("<testsuites><testcase name='hunter2'></testsuites>")
        self.assertIn("malformed", str(ctx.exception))
        self.assertNotIn("hunter2", str(ctx.exception))

    def test_invalid_time_attribute_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "time"):
            parse_junit_xml('<testsuites><testcase name="t" time="soon"/></testsuites>')
        with self.assertRaisesRegex(ValueError, "time"):
            parse_junit_xml('<testsuites><testcase name="t" time="-1"/></testsuites>')

    def test_non_string_input_raises_type_error(self):
        with self.assertRaises(TypeError):
            parse_junit_xml(None)


class TestEmptySuites(unittest.TestCase):
    def test_empty_testsuites_yield_no_cases(self):
        self.assertEqual(parse_junit_xml("<testsuites></testsuites>"), ())

    def test_empty_testsuite_inside_testsuites_yields_no_cases(self):
        self.assertEqual(parse_junit_xml('<testsuites><testsuite name="x" tests="0"/></testsuites>'), ())

    def test_run_without_cases_contributes_no_tests(self):
        report = analyze_runs(["<testsuites/>", run_xml("t:pass")])
        self.assertEqual(report.runs, 2)
        self.assertEqual([test.identifier for test in report.tests], ["mod.t"])
        self.assertEqual(by_name(report, "mod.t").executed, 1)

    def test_no_runs_produce_empty_report(self):
        report = analyze_runs([])
        self.assertEqual(report.runs, 0)
        self.assertEqual(report.tests, ())
        self.assertEqual(report.skipped_only, ())
        self.assertIn("No executed tests", render_markdown(report))


class TestTransitions(unittest.TestCase):
    def test_always_passing_is_stable_pass(self):
        report = analyze_runs([run_xml("t:pass"), run_xml("t:pass"), run_xml("t:pass")])
        test = by_name(report, "mod.t")
        self.assertEqual(test.category, CATEGORY_STABLE_PASS)
        self.assertEqual(test.pass_rate, Fraction(1))
        self.assertEqual(test.flip_rate, Fraction(0))

    def test_always_failing_is_stable_fail(self):
        report = analyze_runs([run_xml("t:fail"), run_xml("t:fail")])
        test = by_name(report, "mod.t")
        self.assertEqual(test.category, CATEGORY_STABLE_FAIL)
        self.assertEqual(test.pass_rate, Fraction(0))

    def test_pass_then_fail_run_is_newly_regressed(self):
        report = analyze_runs([run_xml("t:pass"), run_xml("t:pass"), run_xml("t:fail")])
        test = by_name(report, "mod.t")
        self.assertEqual(test.category, CATEGORY_NEWLY_REGRESSED)
        self.assertEqual(test.pass_rate, Fraction(2, 3))
        self.assertEqual(test.flip_rate, Fraction(1, 2))

    def test_alternating_outcomes_are_flaky(self):
        report = analyze_runs(
            [run_xml("t:pass"), run_xml("t:fail"), run_xml("t:pass"), run_xml("t:fail")]
        )
        test = by_name(report, "mod.t")
        self.assertEqual(test.category, CATEGORY_FLAKY)
        self.assertEqual(test.pass_rate, Fraction(1, 2))
        self.assertEqual(test.flip_rate, Fraction(1))

    def test_fail_then_recover_is_flaky_not_regressed(self):
        report = analyze_runs([run_xml("t:fail"), run_xml("t:pass"), run_xml("t:pass")])
        self.assertEqual(by_name(report, "mod.t").category, CATEGORY_FLAKY)

    def test_regression_that_recovers_then_fails_again_is_flaky(self):
        self.assertEqual(
            classify_statuses([PASSED, FAILED, PASSED, FAILED]), CATEGORY_FLAKY
        )

    def test_classify_statuses_ignores_skips(self):
        self.assertIsNone(classify_statuses([]))
        self.assertIsNone(classify_statuses([SKIPPED, SKIPPED]))
        self.assertEqual(classify_statuses([PASSED, SKIPPED, FAILED]), CATEGORY_NEWLY_REGRESSED)

    def test_test_absent_from_some_runs_uses_observed_runs_only(self):
        report = analyze_runs([run_xml("t:fail"), run_xml("other:pass"), run_xml("t:fail")])
        test = by_name(report, "mod.t")
        self.assertEqual(test.category, CATEGORY_STABLE_FAIL)
        self.assertEqual(test.executed, 2)

    def test_pass_rate_is_exact_fraction(self):
        runs = [run_xml("t:pass")] * 2 + [run_xml("t:fail")]
        test = by_name(analyze_runs(runs), "mod.t")
        self.assertEqual(test.pass_rate, Fraction(2, 3))
        self.assertEqual(render_json(analyze_runs(runs)).count('"2/3"'), 1)

    def test_duration_p95_uses_nearest_rank(self):
        cases = [JUnitCase("mod.t", PASSED, Decimal(str(value))) for value in range(1, 21)]
        test = by_name(analyze_outcomes([cases]), "mod.t")
        self.assertEqual(test.duration_p95, Decimal("19"))

    def test_duration_p95_uses_executed_timed_cases_only(self):
        runs = [
            [JUnitCase("mod.t", PASSED, Decimal("0.2"))],
            [JUnitCase("mod.t", FAILED, Decimal("9"))],
            [JUnitCase("mod.t", PASSED, None)],
            [JUnitCase("mod.t", SKIPPED, Decimal("100"))],
        ]
        # Failed timings count, untimed and skipped outcomes do not: [0.2, 9] -> nearest rank 2.
        self.assertEqual(by_name(analyze_outcomes(runs), "mod.t").duration_p95, Decimal("9"))

    def test_duration_p95_none_without_timings(self):
        self.assertIsNone(by_name(analyze_runs([run_xml("t:pass")]), "mod.t").duration_p95)


class TestSkippedTests(unittest.TestCase):
    def test_skipped_outcomes_do_not_affect_pass_rate(self):
        runs = [run_xml("t:pass"), run_xml("t:skip"), run_xml("t:pass")]
        test = by_name(analyze_runs(runs), "mod.t")
        self.assertEqual(test.category, CATEGORY_STABLE_PASS)
        self.assertEqual(test.pass_rate, Fraction(1))
        self.assertEqual(test.skipped, 1)
        self.assertEqual(test.executed, 2)

    def test_skip_between_pass_and_fail_does_not_hide_transition(self):
        runs = [run_xml("t:pass"), run_xml("t:skip"), run_xml("t:fail")]
        self.assertEqual(by_name(analyze_runs(runs), "mod.t").category, CATEGORY_NEWLY_REGRESSED)

    def test_test_only_ever_skipped_is_listed_not_classified(self):
        report = analyze_runs([run_xml("t:skip"), run_xml("t:skip", "u:pass")])
        self.assertEqual(report.skipped_only, ("mod.t",))
        self.assertEqual([test.identifier for test in report.tests], ["mod.u"])
        self.assertIn("## Skipped only", render_markdown(report))


class TestDeterministicOutput(unittest.TestCase):
    def setUp(self):
        self.runs = [
            run_xml("steady:pass:0.1", "flip:pass:0.2", "broken:fail", "skipme:skip"),
            run_xml("steady:pass:0.1", "flip:fail:0.3", "broken:fail"),
            run_xml("steady:pass:0.1", "flip:pass:0.2", "broken:fail"),
            run_xml("steady:pass:0.1", "flip:fail:0.4", "broken:fail"),
        ]

    def test_ranking_orders_by_flakiness_then_failures(self):
        report = analyze_runs(self.runs)
        self.assertEqual(
            [test.identifier for test in report.tests],
            ["mod.flip", "mod.broken", "mod.steady"],
        )

    def test_json_is_sorted_and_stable_across_calls(self):
        first = render_json(analyze_runs(self.runs))
        second = render_json(analyze_runs(list(self.runs)))
        self.assertEqual(first, second)
        data = json.loads(first)
        self.assertEqual(list(data), sorted(data))
        self.assertEqual(data["tests"][0]["rank"], 1)
        self.assertEqual(data["tests"][0]["identifier"], "mod.flip")
        self.assertEqual(data["tests"][0]["pass_rate"], "1/2")
        self.assertEqual(data["tests"][0]["duration_p95"], "0.4")
        self.assertEqual(data["skipped_only"], ["mod.skipme"])

    def test_markdown_table_rows_follow_ranking(self):
        md = render_markdown(analyze_runs(self.runs))
        rows = [line for line in md.splitlines() if line.startswith("| ") and "`" in line]
        self.assertEqual(len(rows), 3)
        self.assertIn("`mod.flip`", rows[0])
        self.assertIn("`mod.broken`", rows[1])
        self.assertIn("`mod.steady`", rows[2])
        self.assertIn("flaky", rows[0])
        self.assertIn("50.00%", rows[0])

    def test_markdown_escapes_pipes_in_identifiers(self):
        md = render_markdown(analyze_runs([run_xml("a|b:pass")]))
        self.assertIn("`mod.a\\|b`", md)


if __name__ == "__main__":
    unittest.main()
