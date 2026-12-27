import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d27n2_044 import (
    FLAKY,
    NEWLY_REGRESSED,
    STABLE_FAIL,
    STABLE_PASS,
    CaseResult,
    JunitRun,
    analyze_runs,
    classify_outcomes,
    parse_junit_xml,
)

BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
PASS, FAIL, SKIP = "passed", "failed", "skipped"


def suite(*cases: tuple[str, str, str, str]) -> str:
    """Build a JUnit document from (classname, name, time, status) tuples."""
    body = []
    for classname, name, time, status in cases:
        head = f'<testcase classname="{classname}" name="{name}" time="{time}"'
        if status == PASS:
            body.append(head + "/>")
        elif status == FAIL:
            body.append(head + '><failure message="boom"/></testcase>')
        else:
            body.append(head + "><skipped/></testcase>")
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        "<testsuites><testsuite name=\"s\">"
        + "".join(body)
        + "</testsuite></testsuites>"
    )


def run_of(**statuses: str) -> str:
    """One run where each keyword is a test name and the value its status."""
    return suite(*[("pkg", name, "1", status) for name, status in statuses.items()])


DOCTYPE_DOC = (
    '<?xml version="1.0"?>\n'
    '<!DOCTYPE testsuites [<!ENTITY e "expanded">]>\n'
    "<testsuites><testsuite><testcase name=\"t\">&e;</testcase>"
    "</testsuite></testsuites>"
)


def by_name(report, identifier):
    return next(test for test in report.tests if test.identifier == identifier)


class TestParseJunitXml(unittest.TestCase):
    def assertDoctypeRejected(self, document) -> None:
        with self.assertRaises(ValueError) as ctx:
            parse_junit_xml(document)
        self.assertIn("DOCTYPE", str(ctx.exception))

    def test_outcomes_and_durations(self) -> None:
        run = parse_junit_xml(
            suite(
                ("pkg", "ok", "0.5", PASS),
                ("pkg", "bad", "1.25", FAIL),
                ("pkg", "skip", "0", SKIP),
            )
        )
        self.assertEqual(
            run.cases,
            (
                CaseResult("pkg.ok", PASS, 0.5),
                CaseResult("pkg.bad", FAIL, 1.25),
                CaseResult("pkg.skip", SKIP, 0.0),
            ),
        )

    def test_error_element_counts_as_failure_and_missing_time_is_zero(self) -> None:
        run = parse_junit_xml(
            '<testsuite><testcase name="e"><error type="X"/></testcase>'
            '<testcase name="p"/></testsuite>'
        )
        self.assertEqual(
            run.cases,
            (CaseResult("e", FAIL, 0.0), CaseResult("p", PASS, 0.0)),
        )

    def test_invalid_time_is_rejected_without_echoing_it(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            parse_junit_xml('<testsuite><testcase name="t" time="secret-9"/></testsuite>')
        self.assertNotIn("secret", str(ctx.exception))

    def test_negative_time_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_junit_xml('<testsuite><testcase name="t" time="-1"/></testsuite>')

    def test_empty_suite_yields_no_cases(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), JunitRun(cases=()))
        self.assertEqual(
            parse_junit_xml('<testsuites><testsuite name="empty"/></testsuites>'),
            JunitRun(cases=()),
        )

    def test_blank_documents_are_empty_runs(self) -> None:
        self.assertEqual(parse_junit_xml("  \n "), JunitRun(cases=()))
        self.assertEqual(parse_junit_xml(b""), JunitRun(cases=()))
        self.assertEqual(parse_junit_xml(BOM + "<testsuites/>"), JunitRun(cases=()))

    def test_malformed_xml_raises_value_error(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            parse_junit_xml("<testsuites><testcase></testsuites>")
        self.assertIn("malformed", str(ctx.exception))

    def test_non_document_input_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_junit_xml(None)  # type: ignore[arg-type]

    def test_doctype_utf8_is_rejected(self) -> None:
        self.assertDoctypeRejected(DOCTYPE_DOC)
        self.assertDoctypeRejected(DOCTYPE_DOC.encode("utf-8"))

    def test_doctype_after_comment_and_pi_is_rejected(self) -> None:
        self.assertDoctypeRejected(
            '<!-- c --><?pi x?><!DOCTYPE t [<!ENTITY e "x">]><testsuite/>'
        )

    def test_entity_declaration_in_doctype_is_rejected(self) -> None:
        self.assertDoctypeRejected('<!DOCTYPE t [<!ENTITY x "y">]><testsuite/>')

    def test_utf16_doctype_with_bom_is_rejected_as_bytes(self) -> None:
        data = DOCTYPE_DOC.encode("utf-16")
        self.assertTrue(data.startswith(b"\xff\xfe"))
        self.assertDoctypeRejected(data)

    def test_utf16_doctype_without_bom_is_rejected_as_bytes(self) -> None:
        # No byte order mark: expat detects UTF-16 itself, so a byte-level or
        # UTF-8-decoded pre-check would miss this DOCTYPE.
        for codec in ("utf-16-le", "utf-16-be"):
            data = DOCTYPE_DOC.encode(codec)
            self.assertFalse(data.startswith((b"\xff\xfe", b"\xfe\xff")))
            with self.subTest(codec=codec):
                self.assertDoctypeRejected(data)

    def test_utf16_doctype_as_text_is_rejected(self) -> None:
        self.assertDoctypeRejected(
            DOCTYPE_DOC.replace('encoding="UTF-8"', 'encoding="UTF-16"')
        )
        self.assertDoctypeRejected(BOM + DOCTYPE_DOC)

    def test_doctype_rejection_does_not_echo_content(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            parse_junit_xml(DOCTYPE_DOC)
        self.assertNotIn("expanded", str(ctx.exception))
        self.assertNotIn("testsuites", str(ctx.exception))

    def test_doctype_text_inside_cdata_is_allowed(self) -> None:
        run = parse_junit_xml(
            '<testsuite><testcase name="c"><system-out>'
            "<![CDATA[<!DOCTYPE x>]]></system-out></testcase></testsuite>"
        )
        self.assertEqual(run.cases, (CaseResult("c", PASS, 0.0),))


class TestClassifyOutcomes(unittest.TestCase):
    def test_stable_pass(self) -> None:
        self.assertEqual(classify_outcomes([PASS, PASS]), STABLE_PASS)

    def test_stable_fail(self) -> None:
        self.assertEqual(classify_outcomes([FAIL, FAIL]), STABLE_FAIL)

    def test_newly_regressed_single_persistent_transition(self) -> None:
        self.assertEqual(classify_outcomes([PASS, PASS, FAIL, FAIL]), NEWLY_REGRESSED)
        self.assertEqual(classify_outcomes([PASS, FAIL]), NEWLY_REGRESSED)

    def test_pass_then_fail_then_pass_is_flaky(self) -> None:
        self.assertEqual(classify_outcomes([PASS, FAIL, PASS]), FLAKY)

    def test_fail_then_pass_is_flaky(self) -> None:
        self.assertEqual(classify_outcomes([FAIL, PASS]), FLAKY)

    def test_intermittent_failures_are_flaky(self) -> None:
        self.assertEqual(classify_outcomes([PASS, FAIL, PASS, FAIL]), FLAKY)

    def test_skipped_outcomes_are_ignored(self) -> None:
        self.assertEqual(classify_outcomes([PASS, SKIP, PASS]), STABLE_PASS)
        self.assertEqual(classify_outcomes([PASS, SKIP, FAIL]), NEWLY_REGRESSED)

    def test_never_executed_is_unclassified(self) -> None:
        self.assertIsNone(classify_outcomes([SKIP, SKIP]))
        self.assertIsNone(classify_outcomes([]))


class TestAnalyzeRuns(unittest.TestCase):
    def test_each_classification_from_ordered_runs(self) -> None:
        runs = [
            run_of(stable_p=PASS, stable_f=FAIL, flaky=PASS, regress=PASS),
            run_of(stable_p=PASS, stable_f=FAIL, flaky=FAIL, regress=PASS),
            run_of(stable_p=PASS, stable_f=FAIL, flaky=PASS, regress=FAIL),
            run_of(stable_p=PASS, stable_f=FAIL, flaky=FAIL, regress=FAIL),
        ]
        report = analyze_runs(runs)
        self.assertEqual(report.run_count, 4)
        self.assertEqual(by_name(report, "pkg.stable_p").classification, STABLE_PASS)
        self.assertEqual(by_name(report, "pkg.stable_f").classification, STABLE_FAIL)
        self.assertEqual(by_name(report, "pkg.flaky").classification, FLAKY)
        self.assertEqual(by_name(report, "pkg.regress").classification, NEWLY_REGRESSED)

    def test_order_of_runs_changes_transition_classification(self) -> None:
        forward = analyze_runs([run_of(t=PASS), run_of(t=FAIL)])
        backward = analyze_runs([run_of(t=FAIL), run_of(t=PASS)])
        self.assertEqual(by_name(forward, "pkg.t").classification, NEWLY_REGRESSED)
        self.assertEqual(by_name(backward, "pkg.t").classification, FLAKY)

    def test_exact_pass_rate_and_flakiness(self) -> None:
        runs = [run_of(t=PASS), run_of(t=FAIL), run_of(t=PASS)]
        test = by_name(analyze_runs(runs), "pkg.t")
        self.assertEqual(test.executed_runs, 3)
        self.assertEqual(test.passed_runs, 2)
        self.assertEqual(test.failed_runs, 1)
        self.assertEqual(test.pass_rate, Fraction(2, 3))
        self.assertEqual(test.flakiness, Fraction(1, 3))
        self.assertEqual(test.failure_count, 1)

    def test_skipped_runs_excluded_from_pass_rate(self) -> None:
        runs = [run_of(t=PASS), run_of(t=SKIP), run_of(t=FAIL), run_of(t=SKIP)]
        test = by_name(analyze_runs(runs), "pkg.t")
        self.assertEqual(test.skipped_runs, 2)
        self.assertEqual(test.executed_runs, 2)
        self.assertEqual(test.pass_rate, Fraction(1, 2))
        self.assertEqual(test.classification, NEWLY_REGRESSED)

    def test_skipped_only_test_is_unclassified_not_ranked(self) -> None:
        report = analyze_runs([run_of(t=SKIP, u=PASS), run_of(t=SKIP, u=PASS)])
        self.assertEqual([test.identifier for test in report.tests], ["pkg.u"])
        self.assertEqual(len(report.unclassified), 1)
        self.assertEqual(report.unclassified[0].identifier, "pkg.t")
        self.assertEqual(report.unclassified[0].skipped_runs, 2)

    def test_test_absent_from_some_runs_uses_observed_runs_only(self) -> None:
        runs = [run_of(t=PASS), run_of(other=FAIL), run_of(t=PASS)]
        test = by_name(analyze_runs(runs), "pkg.t")
        self.assertEqual(test.executed_runs, 2)
        self.assertEqual(test.classification, STABLE_PASS)

    def test_p95_is_nearest_rank_over_observed_durations(self) -> None:
        durations = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20]
        runs = [suite(("pkg", "t", str(d), PASS)) for d in durations]
        test = by_name(analyze_runs(runs), "pkg.t")
        self.assertEqual(test.p95_duration_s, 19.0)

    def test_p95_single_run(self) -> None:
        test = by_name(analyze_runs([suite(("pkg", "t", "0.25", PASS))]), "pkg.t")
        self.assertEqual(test.p95_duration_s, 0.25)

    def test_ranking_by_flakiness_then_failures_then_name(self) -> None:
        runs = [
            run_of(stable_f=FAIL, flaky_a=PASS, flaky_b=PASS, reg=PASS),
            run_of(stable_f=FAIL, flaky_a=FAIL, flaky_b=FAIL, reg=FAIL),
            run_of(stable_f=FAIL, flaky_a=PASS, flaky_b=PASS, reg=FAIL),
            run_of(stable_f=FAIL, flaky_a=FAIL, flaky_b=PASS, reg=FAIL),
        ]
        # flakiness: flaky_a 2/4, reg 1/4 (3 failures), flaky_b 1/4 (1 failure),
        # stable_f 0. Ties on flakiness break on failure count.
        order = [test.identifier for test in analyze_runs(runs).tests]
        self.assertEqual(order, ["pkg.flaky_a", "pkg.reg", "pkg.flaky_b", "pkg.stable_f"])

    def test_ranking_ties_break_on_identifier(self) -> None:
        runs = [run_of(b=PASS, a=PASS), run_of(b=FAIL, a=FAIL)]
        order = [test.identifier for test in analyze_runs(runs).tests]
        self.assertEqual(order, ["pkg.a", "pkg.b"])

    def test_identical_inputs_produce_identical_reports(self) -> None:
        runs = [run_of(b=PASS, a=FAIL), run_of(b=FAIL, a=PASS, c=SKIP)]
        self.assertEqual(analyze_runs(runs), analyze_runs(list(runs)))

    def test_empty_suites_and_no_runs(self) -> None:
        empty = analyze_runs([])
        self.assertEqual((empty.run_count, empty.tests, empty.unclassified), (0, (), ()))
        report = analyze_runs(["<testsuites/>", "<testsuites><testsuite/></testsuites>"])
        self.assertEqual(report.run_count, 2)
        self.assertEqual(report.tests, ())
        self.assertIn("no classified tests", report.to_markdown())

    def test_accepts_parsed_runs(self) -> None:
        run = JunitRun(cases=(CaseResult("a", PASS, 1.0),))
        self.assertEqual(by_name(analyze_runs([run]), "a").p95_duration_s, 1.0)

    def test_document_rejection_propagates(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            analyze_runs([run_of(t=PASS), DOCTYPE_DOC])
        self.assertIn("DOCTYPE", str(ctx.exception))

    def test_duplicate_identifiers_in_one_run_collapse(self) -> None:
        doc = suite(("pkg", "t", "1", PASS), ("pkg", "t", "2", FAIL))
        test = by_name(analyze_runs([doc, run_of(t=PASS)]), "pkg.t")
        self.assertEqual(test.executed_runs, 2)
        self.assertEqual(test.failed_runs, 1)
        self.assertEqual(test.classification, FLAKY)


class TestRendering(unittest.TestCase):
    def setUp(self) -> None:
        self.report = analyze_runs(
            [
                run_of(stable=PASS, flaky=PASS, gone=SKIP, regress=PASS),
                run_of(stable=PASS, flaky=FAIL, gone=SKIP, regress=FAIL),
                run_of(stable=PASS, flaky=PASS, gone=SKIP, regress=FAIL),
            ]
        )

    def test_json_is_sorted_and_deterministic(self) -> None:
        text = self.report.to_json()
        data = json.loads(text)
        self.assertEqual(text, json.dumps(data, sort_keys=True, indent=2) + "\n")
        self.assertEqual(data["run_count"], 3)
        self.assertEqual([t["rank"] for t in data["tests"]], [1, 2, 3])
        first = data["tests"][0]
        self.assertEqual(first["identifier"], "pkg.regress")
        self.assertEqual(first["pass_rate"], "1/3")
        self.assertEqual(first["flakiness"], "1/3")
        self.assertEqual(first["failure_count"], 2)
        flaky = data["tests"][1]
        self.assertEqual(flaky["identifier"], "pkg.flaky")
        self.assertEqual(flaky["pass_rate"], "2/3")
        self.assertEqual(data["unclassified"], [{"identifier": "pkg.gone", "skipped_runs": 3}])
        self.assertEqual(data["tests"][2]["identifier"], "pkg.stable")

    def test_json_reflects_classifications(self) -> None:
        data = json.loads(self.report.to_json())
        kinds = {t["identifier"]: t["classification"] for t in data["tests"]}
        self.assertEqual(
            kinds,
            {
                "pkg.flaky": FLAKY,
                "pkg.regress": NEWLY_REGRESSED,
                "pkg.stable": STABLE_PASS,
            },
        )

    def test_markdown_table_ranked_and_escaped(self) -> None:
        report = analyze_runs([suite(("a|b", "t", "1", FAIL)), suite(("a|b", "t", "1", PASS))])
        md = report.to_markdown()
        self.assertIn("| 1 | a\\|b.t | flaky |", md)
        full = self.report.to_markdown()
        rows = [line for line in full.splitlines() if line.startswith("| ")][1:]
        self.assertTrue(rows[0].startswith("| 1 | pkg.regress | newly_regressed |"))
        self.assertTrue(rows[1].startswith("| 2 | pkg.flaky | flaky |"))
        self.assertIn("## Unclassified (skipped only)", full)
        self.assertEqual(full, self.report.to_markdown())

    def test_markdown_percent_formatting(self) -> None:
        self.assertIn("2/3 (66.67%)", self.report.to_markdown())


if __name__ == "__main__":
    unittest.main()
