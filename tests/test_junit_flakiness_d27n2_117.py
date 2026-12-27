import json
import unittest

from repo_ready.junit_flakiness_d27n2_117 import (
    FAIL,
    FLAKY,
    NEWLY_REGRESSED,
    PASS,
    SKIP,
    STABLE_FAIL,
    STABLE_PASS,
    CaseResult,
    analyze_junit_documents,
    build_report,
    parse_junit_xml,
    report_to_json,
    report_to_markdown,
)

BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"

ENTITY_DOC = """\
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE testsuites [
  <!ENTITY secret "hunter2">
]>
<testsuites>
  <testsuite name="unit">
    <testcase classname="pkg.test_a" name="test_leak">
      <failure message="&secret;">&secret;</failure>
    </testcase>
  </testsuite>
</testsuites>
"""


def run_of(**outcomes: str) -> list[CaseResult]:
    """Build one run from ``name=status`` pairs (durations default to 1.0s)."""
    return [CaseResult(name, status, 1.0) for name, status in outcomes.items()]


def junit_run(*cases: tuple[str, str, float]) -> str:
    """One JUnit document from ``(name, status, seconds)`` tuples."""
    body = []
    for name, status, seconds in cases:
        if status == PASS:
            child = ""
        elif status == FAIL:
            child = '<failure message="x"/>'
        else:
            child = "<skipped/>"
        body.append(
            f'<testcase classname="pkg" name="{name}" time="{seconds}">{child}</testcase>'
        )
    return "<testsuites><testsuite name=\"s\">" + "".join(body) + "</testsuite></testsuites>"


class TestParseJunitXml(unittest.TestCase):
    def test_outcomes_in_document_order(self) -> None:
        cases = parse_junit_xml(
            '<testsuites><testsuite>'
            '<testcase classname="a" name="ok" time="0.5"/>'
            '<testcase classname="a" name="bad"><failure/></testcase>'
            '<testcase name="err"><error/></testcase>'
            '<testcase classname="a" name="skip"><skipped/></testcase>'
            '</testsuite></testsuites>'
        )
        self.assertEqual(
            [(c.identifier, c.status, c.duration_s) for c in cases],
            [
                ("a.ok", PASS, 0.5),
                ("a.bad", FAIL, 0.0),
                ("err", FAIL, 0.0),
                ("a.skip", SKIP, 0.0),
            ],
        )

    def test_bytes_utf8_and_utf16_with_bom_are_parsed(self) -> None:
        text = junit_run(("t", PASS, 1))
        self.assertEqual(len(parse_junit_xml(text.encode("utf-8"))), 1)
        self.assertEqual(len(parse_junit_xml(text.encode("utf-16"))), 1)

    def test_empty_and_whitespace_input_yield_no_cases(self) -> None:
        self.assertEqual(parse_junit_xml(""), ())
        self.assertEqual(parse_junit_xml(b"  \n"), ())

    def test_empty_suite_yields_no_cases(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), ())
        self.assertEqual(
            parse_junit_xml('<testsuites><testsuite name="empty" tests="0"/></testsuites>'),
            (),
        )

    def test_rejects_non_text_input(self) -> None:
        with self.assertRaises(TypeError):
            parse_junit_xml(None)  # type: ignore[arg-type]

    def test_malformed_xml_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_junit_xml("<testsuites><testsuite>")

    def test_invalid_time_is_rejected(self) -> None:
        for bad in ("abc", "-1", "nan", "inf"):
            with self.subTest(time=bad):
                with self.assertRaises(ValueError):
                    parse_junit_xml(
                        f'<testsuites><testcase name="t" time="{bad}"/></testsuites>'
                    )


class TestEntityRejection(unittest.TestCase):
    def test_doctype_with_entity_is_rejected_utf8(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            parse_junit_xml(ENTITY_DOC)
        self.assertNotIn("hunter2", str(ctx.exception))

    def test_doctype_without_internal_subset_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_junit_xml('<!DOCTYPE testsuites><testsuites/>')

    def test_doctype_after_comment_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_junit_xml('<!-- c --><!DOCTYPE r [<!ENTITY e "x">]><r/>')

    def test_doctype_without_xml_declaration_utf8_bytes_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_junit_xml(ENTITY_DOC.split("\n", 1)[1].encode("utf-8"))

    def test_doctype_utf16_with_bom_bytes_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_junit_xml(ENTITY_DOC.encode("utf-16"))

    def test_doctype_utf16_without_bom_bytes_is_rejected(self) -> None:
        # Expat detects UTF-16 without a BOM by itself; a byte search for
        # "<!DOCTYPE" would not find it.
        data = ENTITY_DOC.encode("utf-16-le")
        self.assertNotIn(b"<!DOCTYPE", data)
        with self.assertRaises(ValueError):
            parse_junit_xml(data)

    def test_doctype_as_text_utf16_declared_is_rejected(self) -> None:
        text = ENTITY_DOC.replace('encoding="UTF-8"', 'encoding="UTF-16"')
        with self.assertRaises(ValueError):
            parse_junit_xml(text)

    def test_doctype_text_decoded_from_utf16_without_bom_is_rejected(self) -> None:
        text = ENTITY_DOC.encode("utf-16-le").decode("utf-16-le")
        with self.assertRaises(ValueError):
            parse_junit_xml(text)

    def test_doctype_text_decoded_from_utf16_with_bom_is_rejected(self) -> None:
        text = ENTITY_DOC.encode("utf-16").decode("utf-16")
        with self.assertRaises(ValueError):
            parse_junit_xml(text)

    def test_bom_prefixed_text_doctype_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_junit_xml(BOM + ENTITY_DOC)

    def test_entity_reference_without_doctype_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_junit_xml('<testsuites><testcase name="&nope;"/></testsuites>')


class TestMultiRunTransitions(unittest.TestCase):
    def test_always_passing_is_stable_pass(self) -> None:
        report = build_report([run_of(t=PASS), run_of(t=PASS), run_of(t=PASS)])
        test = report.tests[0]
        self.assertEqual(test.classification, STABLE_PASS)
        self.assertEqual((test.passes, test.failures, test.runs_executed), (3, 0, 3))

    def test_always_failing_is_stable_fail(self) -> None:
        report = build_report([run_of(t=FAIL), run_of(t=FAIL)])
        self.assertEqual(report.tests[0].classification, STABLE_FAIL)

    def test_pass_then_persistent_failure_is_newly_regressed(self) -> None:
        report = build_report([run_of(t=PASS), run_of(t=PASS), run_of(t=FAIL), run_of(t=FAIL)])
        self.assertEqual(report.tests[0].classification, NEWLY_REGRESSED)

    def test_single_failure_after_pass_is_newly_regressed(self) -> None:
        report = build_report([run_of(t=PASS), run_of(t=FAIL)])
        self.assertEqual(report.tests[0].classification, NEWLY_REGRESSED)

    def test_fail_then_pass_is_flaky(self) -> None:
        report = build_report([run_of(t=FAIL), run_of(t=PASS)])
        self.assertEqual(report.tests[0].classification, FLAKY)

    def test_pass_fail_pass_fail_is_flaky_not_regressed(self) -> None:
        report = build_report([run_of(t=PASS), run_of(t=FAIL), run_of(t=PASS), run_of(t=FAIL)])
        self.assertEqual(report.tests[0].classification, FLAKY)

    def test_recovery_after_regression_is_flaky(self) -> None:
        report = build_report([run_of(t=PASS), run_of(t=FAIL), run_of(t=FAIL), run_of(t=PASS)])
        self.assertEqual(report.tests[0].classification, FLAKY)

    def test_exact_pass_rate_and_flip_rate(self) -> None:
        report = build_report([run_of(t=PASS), run_of(t=FAIL), run_of(t=PASS)])
        test = report.tests[0]
        self.assertEqual(test.pass_rate, 2 / 3)
        self.assertEqual(test.flakiness, 1.0)

    def test_duration_p95_uses_interpolation(self) -> None:
        runs = [
            [CaseResult("t", PASS, d)] for d in (1.0, 2.0, 3.0, 4.0, 5.0)
        ]
        test = build_report(runs).tests[0]
        # position = (5 - 1) * 0.95 = 3.8 -> 4.0 + 0.8 * (5.0 - 4.0)
        self.assertAlmostEqual(test.duration_p95_s, 4.8)

    def test_test_absent_from_some_runs_counts_only_present_runs(self) -> None:
        report = build_report([run_of(a=PASS), run_of(b=FAIL), run_of(a=PASS, b=FAIL)])
        by_name = {t.identifier: t for t in report.tests}
        self.assertEqual(by_name["a"].runs_executed, 2)
        self.assertEqual(by_name["b"].runs_executed, 2)
        self.assertEqual(by_name["a"].classification, STABLE_PASS)
        self.assertEqual(by_name["b"].classification, STABLE_FAIL)

    def test_duplicate_identifier_in_one_run_failure_wins(self) -> None:
        run = [CaseResult("t", PASS, 1.0), CaseResult("t", FAIL, 1.0)]
        test = build_report([run]).tests[0]
        self.assertEqual((test.passes, test.failures), (0, 1))

    def test_no_runs_gives_empty_report(self) -> None:
        report = build_report([])
        self.assertEqual((report.run_count, report.tests, report.skipped_only), (0, (), ()))


class TestSkippedTests(unittest.TestCase):
    def test_skipped_outcomes_do_not_count_toward_pass_rate(self) -> None:
        report = build_report([run_of(t=PASS), run_of(t=SKIP), run_of(t=PASS), run_of(t=FAIL)])
        test = report.tests[0]
        self.assertEqual(test.runs_executed, 3)
        self.assertEqual(test.skipped_runs, 1)
        self.assertEqual(test.pass_rate, 2 / 3)
        self.assertEqual(test.classification, NEWLY_REGRESSED)

    def test_skipped_outcomes_do_not_count_toward_duration(self) -> None:
        runs = [
            [CaseResult("t", PASS, 1.0)],
            [CaseResult("t", SKIP, 1000.0)],
            [CaseResult("t", PASS, 3.0)],
        ]
        test = build_report(runs).tests[0]
        self.assertAlmostEqual(test.duration_p95_s, 2.9)

    def test_only_skipped_test_is_listed_not_classified(self) -> None:
        report = build_report([run_of(t=SKIP), run_of(t=SKIP), run_of(u=PASS)])
        self.assertEqual(report.skipped_only, ("t",))
        self.assertEqual([t.identifier for t in report.tests], ["u"])

    def test_skipped_test_in_junit_documents(self) -> None:
        report = analyze_junit_documents(
            [junit_run(("t", SKIP, 0)), junit_run(("t", PASS, 2))]
        )
        self.assertEqual(report.tests[0].classification, STABLE_PASS)
        self.assertEqual(report.tests[0].skipped_runs, 1)


class TestEmptySuites(unittest.TestCase):
    def test_empty_run_in_sequence_does_not_change_history(self) -> None:
        report = build_report([run_of(t=PASS), [], run_of(t=FAIL)])
        self.assertEqual(report.run_count, 3)
        self.assertEqual(report.tests[0].runs_executed, 2)
        self.assertEqual(report.tests[0].classification, NEWLY_REGRESSED)

    def test_empty_documents_give_empty_report(self) -> None:
        report = analyze_junit_documents(["<testsuites/>", "", "<testsuites><testsuite/></testsuites>"])
        self.assertEqual(report.run_count, 3)
        self.assertEqual(report.tests, ())
        self.assertEqual(report.skipped_only, ())


class TestRanking(unittest.TestCase):
    def test_ranked_by_flakiness_then_failures_then_identifier(self) -> None:
        report = build_report(
            [
                run_of(flaky=PASS, stable=FAIL, zz=FAIL, aa=FAIL),
                run_of(flaky=FAIL, stable=FAIL, zz=FAIL, aa=FAIL),
                run_of(flaky=PASS, stable=FAIL, zz=FAIL, aa=FAIL),
            ]
        )
        self.assertEqual([t.identifier for t in report.tests], ["flaky", "aa", "stable", "zz"])


class TestDeterministicOutput(unittest.TestCase):
    def setUp(self) -> None:
        self.report = build_report(
            [
                run_of(a=PASS, b=FAIL, c=PASS, d=SKIP),
                run_of(a=FAIL, b=FAIL, c=PASS),
                run_of(a=PASS, b=FAIL, c=FAIL, d=PASS),
            ]
        )

    def test_json_is_sorted_and_stable(self) -> None:
        first = report_to_json(self.report)
        self.assertEqual(first, report_to_json(self.report))
        data = json.loads(first)
        self.assertEqual(list(data), sorted(data))
        self.assertEqual(data["run_count"], 3)
        row = data["tests"][0]
        self.assertEqual(list(row), sorted(row))
        self.assertEqual(row["identifier"], "a")
        self.assertEqual(row["pass_rate"], 2 / 3)

    def test_markdown_table_is_ranked_and_stable(self) -> None:
        text = report_to_markdown(self.report)
        self.assertEqual(text, report_to_markdown(self.report))
        rows = [line for line in text.splitlines() if line.startswith("| ") and line[2:3].isdigit()]
        self.assertEqual(len(rows), 4)
        self.assertIn("| 1 | a |", rows[0])
        self.assertIn("| 2 | c |", rows[1])
        self.assertIn("| 3 | b |", rows[2])

    def test_markdown_escapes_pipes_in_identifiers(self) -> None:
        report = build_report([run_of(**{"x|y": PASS})])
        self.assertIn("x\\|y", report_to_markdown(report))

    def test_markdown_lists_skipped_only(self) -> None:
        report = build_report([run_of(gone=SKIP)])
        self.assertIn("- gone", report_to_markdown(report))


if __name__ == "__main__":
    unittest.main()
