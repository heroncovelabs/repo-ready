import json
import unittest

from repo_ready.junit_flakiness_d27o10c_020 import (
    FLAKY,
    NEWLY_REGRESSED,
    STABLE_FAIL,
    STABLE_PASS,
    UnsafeJUnitXMLError,
    analyze_runs,
    parse_run,
    to_json,
    to_markdown,
)

ENTITY_DOC = (
    '<?xml version="1.0" encoding="{enc}"?>\n'
    '<!DOCTYPE r [<!ENTITY e "expanded">]>\n'
    "<testsuites><testsuite name=\"s\">"
    '<testcase classname="c" name="t"/>'
    "</testsuite></testsuites>\n"
)


def run_xml(**cases: str) -> str:
    """Build a run; value is 'pass', 'fail', 'skip' or 'pass:<seconds>' etc."""
    body = []
    for name, spec in cases.items():
        parts = spec.split(":")
        status = parts[0]
        time = f' time="{parts[1]}"' if len(parts) > 1 else ""
        test = name.replace("__", ".")
        if status == "fail":
            body.append(
                f'<testcase classname="pkg" name="{test}"{time}>'
                '<failure message="x"/></testcase>'
            )
        elif status == "skip":
            body.append(
                f'<testcase classname="pkg" name="{test}"{time}>'
                "<skipped/></testcase>"
            )
        else:
            body.append(f'<testcase classname="pkg" name="{test}"{time}/>')
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<testsuites><testsuite name="s">'
        + "".join(body)
        + "</testsuite></testsuites>"
    )


def classification_of(report, identifier):
    for _, history in report.tests:
        if history.identifier == identifier:
            return history.classification
    raise AssertionError(f"{identifier} not classified")


class TestEntityRejection(unittest.TestCase):
    def test_utf8_doctype_with_entity_is_rejected(self):
        doc = ENTITY_DOC.format(enc="UTF-8").encode("utf-8")
        with self.assertRaises(UnsafeJUnitXMLError):
            parse_run(doc)

    def test_utf16_with_bom_doctype_is_rejected(self):
        doc = ENTITY_DOC.format(enc="UTF-16").encode("utf-16")
        with self.assertRaises(UnsafeJUnitXMLError):
            parse_run(doc)

    def test_utf16_le_without_bom_doctype_is_rejected(self):
        # Expat detects UTF-16 from the bytes alone; no BOM is present and
        # the raw bytes contain no ASCII "<!DOCTYPE" for a byte search to find.
        doc = ENTITY_DOC.format(enc="UTF-16").encode("utf-16-le")
        self.assertNotIn(b"<!DOCTYPE", doc)
        with self.assertRaises(UnsafeJUnitXMLError):
            parse_run(doc)

    def test_utf16_be_without_bom_doctype_is_rejected(self):
        doc = ENTITY_DOC.format(enc="UTF-16").encode("utf-16-be")
        self.assertNotIn(b"<!DOCTYPE", doc)
        with self.assertRaises(UnsafeJUnitXMLError):
            parse_run(doc)

    def test_text_doctype_with_entity_is_rejected(self):
        with self.assertRaises(UnsafeJUnitXMLError):
            parse_run(ENTITY_DOC.format(enc="UTF-8"))

    def test_text_doctype_declaring_utf16_encoding_is_rejected(self):
        with self.assertRaises(UnsafeJUnitXMLError):
            parse_run(ENTITY_DOC.format(enc="UTF-16"))

    def test_doctype_without_entities_is_still_rejected(self):
        doc = '<!DOCTYPE testsuites><testsuites/>'
        with self.assertRaises(UnsafeJUnitXMLError):
            parse_run(doc)

    def test_undefined_entity_reference_is_rejected_as_malformed(self):
        doc = '<testsuites><testsuite><testcase name="t">&nope;</testcase></testsuite></testsuites>'
        with self.assertRaises(ValueError) as ctx:
            parse_run(doc)
        self.assertNotIsInstance(ctx.exception, UnsafeJUnitXMLError)

    def test_malformed_error_does_not_echo_content(self):
        with self.assertRaises(ValueError) as ctx:
            parse_run("<testsuites><secret-token-123")
        self.assertNotIn("secret-token-123", str(ctx.exception))

    def test_wrong_input_type_raises_type_error(self):
        with self.assertRaises(TypeError):
            parse_run(123)  # type: ignore[arg-type]

    def test_analyze_runs_propagates_rejection(self):
        with self.assertRaises(UnsafeJUnitXMLError):
            analyze_runs([run_xml(a="pass"), ENTITY_DOC.format(enc="UTF-8")])


class TestParseRun(unittest.TestCase):
    def test_empty_document_yields_no_outcomes(self):
        self.assertEqual(parse_run(""), {})
        self.assertEqual(parse_run("  \n"), {})

    def test_suite_with_no_testcases_yields_no_outcomes(self):
        doc = '<testsuites><testsuite name="empty" tests="0"/></testsuites>'
        self.assertEqual(parse_run(doc), {})

    def test_namespaced_testcases_are_read(self):
        doc = (
            '<x:testsuites xmlns:x="urn:junit"><x:testsuite>'
            '<x:testcase classname="a" name="b"/>'
            "</x:testsuite></x:testsuites>"
        )
        self.assertEqual(set(parse_run(doc)), {"a.b"})

    def test_duplicate_identifier_failure_wins(self):
        doc = (
            "<testsuites><testsuite>"
            '<testcase classname="a" name="b"/>'
            '<testcase classname="a" name="b"><failure/></testcase>'
            "</testsuite></testsuites>"
        )
        self.assertEqual(parse_run(doc)["a.b"].status, "failed")

    def test_invalid_time_is_rejected(self):
        doc = '<testsuites><testcase name="t" time="soon"/></testsuites>'
        with self.assertRaises(ValueError):
            parse_run(doc)

    def test_negative_time_is_rejected(self):
        doc = '<testsuites><testcase name="t" time="-1"/></testsuites>'
        with self.assertRaises(ValueError):
            parse_run(doc)


class TestClassificationTransitions(unittest.TestCase):
    def test_always_passing_is_stable_pass(self):
        report = analyze_runs([run_xml(a="pass"), run_xml(a="pass")])
        self.assertEqual(classification_of(report, "pkg.a"), STABLE_PASS)

    def test_always_failing_is_stable_fail(self):
        report = analyze_runs([run_xml(a="fail"), run_xml(a="fail")])
        self.assertEqual(classification_of(report, "pkg.a"), STABLE_FAIL)

    def test_pass_then_fail_is_newly_regressed(self):
        report = analyze_runs([run_xml(a="pass"), run_xml(a="fail")])
        self.assertEqual(classification_of(report, "pkg.a"), NEWLY_REGRESSED)

    def test_pass_then_sustained_failures_is_newly_regressed(self):
        report = analyze_runs(
            [run_xml(a="pass"), run_xml(a="fail"), run_xml(a="fail")]
        )
        self.assertEqual(classification_of(report, "pkg.a"), NEWLY_REGRESSED)

    def test_alternating_is_flaky(self):
        report = analyze_runs(
            [run_xml(a="pass"), run_xml(a="fail"), run_xml(a="pass"), run_xml(a="fail")]
        )
        self.assertEqual(classification_of(report, "pkg.a"), FLAKY)

    def test_fail_then_pass_is_flaky(self):
        report = analyze_runs([run_xml(a="fail"), run_xml(a="pass")])
        self.assertEqual(classification_of(report, "pkg.a"), FLAKY)

    def test_regression_then_recovery_is_flaky(self):
        report = analyze_runs(
            [run_xml(a="pass"), run_xml(a="fail"), run_xml(a="pass")]
        )
        self.assertEqual(classification_of(report, "pkg.a"), FLAKY)

    def test_order_of_runs_matters(self):
        report = analyze_runs([run_xml(a="fail"), run_xml(a="pass")])
        self.assertEqual(classification_of(report, "pkg.a"), FLAKY)
        report = analyze_runs([run_xml(a="pass"), run_xml(a="fail")])
        self.assertEqual(classification_of(report, "pkg.a"), NEWLY_REGRESSED)

    def test_exact_pass_rate_and_flakiness_score(self):
        report = analyze_runs(
            [run_xml(a="pass"), run_xml(a="fail"), run_xml(a="pass"), run_xml(a="pass")]
        )
        (_, history), = report.tests
        self.assertEqual(history.executed, 4)
        self.assertEqual(history.passed, 3)
        self.assertEqual(history.failed, 1)
        self.assertEqual(history.pass_rate, 0.75)
        # Transitions: P->F, F->P (2 of 3 gaps).
        self.assertEqual(history.flakiness_score, 2 / 3)

    def test_test_absent_from_some_runs_is_not_counted_there(self):
        report = analyze_runs([run_xml(a="pass"), run_xml(b="fail"), run_xml(a="pass")])
        ident = {h.identifier: h for _, h in report.tests}
        self.assertEqual(ident["pkg.a"].runs_seen, 2)
        self.assertEqual(ident["pkg.a"].classification, STABLE_PASS)
        self.assertEqual(ident["pkg.b"].runs_seen, 1)
        self.assertEqual(ident["pkg.b"].classification, STABLE_FAIL)

    def test_duration_p95_uses_nearest_rank(self):
        times = [f"{i}" for i in range(1, 21)]  # 1..20 seconds
        runs = [run_xml(a=f"pass:{t}") for t in times]
        report = analyze_runs(runs)
        (_, history), = report.tests
        # ceil(0.95 * 20) = 19th smallest value.
        self.assertEqual(history.duration_p95, 19.0)

    def test_duration_p95_single_value(self):
        report = analyze_runs([run_xml(a="pass:0.5")])
        (_, history), = report.tests
        self.assertEqual(history.duration_p95, 0.5)


class TestSkippedTests(unittest.TestCase):
    def test_skipped_runs_do_not_count_as_passes(self):
        report = analyze_runs([run_xml(a="skip"), run_xml(a="pass")])
        (_, history), = report.tests
        self.assertEqual(history.executed, 1)
        self.assertEqual(history.skipped, 1)
        self.assertEqual(history.pass_rate, 1.0)
        self.assertEqual(history.classification, STABLE_PASS)

    def test_skipped_runs_do_not_break_regression_detection(self):
        report = analyze_runs(
            [run_xml(a="pass"), run_xml(a="skip"), run_xml(a="fail")]
        )
        self.assertEqual(classification_of(report, "pkg.a"), NEWLY_REGRESSED)

    def test_skipped_runs_do_not_create_flakiness(self):
        report = analyze_runs(
            [run_xml(a="fail"), run_xml(a="skip"), run_xml(a="fail")]
        )
        (_, history), = report.tests
        self.assertEqual(history.classification, STABLE_FAIL)
        self.assertEqual(history.flakiness_score, 0.0)

    def test_skipped_durations_are_excluded_from_p95(self):
        report = analyze_runs(
            [run_xml(a="skip:99"), run_xml(a="pass:1"), run_xml(a="skip:50")]
        )
        (_, history), = report.tests
        self.assertEqual(history.duration_p95, 1.0)

    def test_only_skipped_test_is_never_executed_not_classified(self):
        report = analyze_runs([run_xml(a="skip", b="pass"), run_xml(a="skip", b="pass")])
        self.assertEqual(report.never_executed, ("pkg.a",))
        self.assertEqual([h.identifier for _, h in report.tests], ["pkg.b"])

    def test_skipped_in_every_run_is_listed_in_json_and_markdown(self):
        report = analyze_runs([run_xml(a="skip")])
        self.assertEqual(json.loads(to_json(report))["never_executed"], ["pkg.a"])
        self.assertIn("pkg.a", to_markdown(report))


class TestEmptySuites(unittest.TestCase):
    def test_no_runs_gives_empty_report(self):
        report = analyze_runs([])
        self.assertEqual(report.run_count, 0)
        self.assertEqual(report.tests, ())
        self.assertEqual(report.never_executed, ())

    def test_runs_without_testcases_are_counted_but_empty(self):
        empty = '<testsuites><testsuite name="none"/></testsuites>'
        report = analyze_runs([empty, "", empty])
        self.assertEqual(report.run_count, 3)
        self.assertEqual(report.tests, ())
        self.assertEqual(json.loads(to_json(report))["tests"], [])

    def test_empty_markdown_has_placeholder(self):
        md = to_markdown(analyze_runs([]))
        self.assertIn("_No executed tests to classify._", md)
        self.assertNotIn("| Rank |", md)

    def test_empty_run_between_real_runs_does_not_reset_history(self):
        empty = '<testsuites/>'
        report = analyze_runs([run_xml(a="pass"), empty, run_xml(a="fail")])
        self.assertEqual(classification_of(report, "pkg.a"), NEWLY_REGRESSED)


class TestRankingAndOutput(unittest.TestCase):
    def setUp(self):
        self.report = analyze_runs(
            [
                run_xml(stable="pass", flip="pass", reg="pass", bad="fail", z__flip="pass"),
                run_xml(stable="pass", flip="fail", reg="fail", bad="fail", z__flip="fail"),
                run_xml(stable="pass", flip="pass", reg="fail", bad="fail", z__flip="pass"),
                run_xml(stable="pass", flip="fail", reg="fail", bad="fail", z__flip="fail"),
            ]
        )

    def test_ranked_by_flakiness_then_failures_then_name(self):
        order = [h.identifier for _, h in self.report.tests]
        # flip and z.flip: 3/3 transitions; bad: 0 flakiness, 4 failures;
        # reg: 1/3 transitions; stable: 0 flakiness, 0 failures.
        self.assertEqual(
            order,
            ["pkg.flip", "pkg.z.flip", "pkg.reg", "pkg.bad", "pkg.stable"],
        )
        self.assertEqual([r for r, _ in self.report.tests], [1, 2, 3, 4, 5])

    def test_json_is_deterministic_and_sorted(self):
        first = to_json(self.report)
        second = to_json(analyze_runs(
            [run_xml(stable="pass", flip="pass", reg="pass", bad="fail", z__flip="pass"),
             run_xml(stable="pass", flip="fail", reg="fail", bad="fail", z__flip="fail"),
             run_xml(stable="pass", flip="pass", reg="fail", bad="fail", z__flip="pass"),
             run_xml(stable="pass", flip="fail", reg="fail", bad="fail", z__flip="fail")]
        ))
        self.assertEqual(first, second)
        self.assertTrue(first.endswith("\n"))
        data = json.loads(first)
        self.assertEqual(data["run_count"], 4)
        self.assertEqual(data["summary"][FLAKY], 2)
        self.assertEqual(data["summary"][NEWLY_REGRESSED], 1)
        self.assertEqual(data["summary"][STABLE_FAIL], 1)
        self.assertEqual(data["summary"][STABLE_PASS], 1)
        self.assertEqual(data["tests"][0]["identifier"], "pkg.flip")
        self.assertEqual(data["tests"][0]["pass_rate"], 0.5)
        self.assertEqual(first, json.dumps(data, sort_keys=True, indent=2) + "\n")

    def test_markdown_table_rows_follow_rank_order(self):
        md = to_markdown(self.report)
        rows = [line for line in md.splitlines() if line.startswith("| ") and "pkg." in line]
        names = [row.split("|")[2].strip() for row in rows]
        self.assertEqual(
            names, ["pkg.flip", "pkg.z.flip", "pkg.reg", "pkg.bad", "pkg.stable"]
        )
        self.assertIn("| 0.5000 |", md)

    def test_markdown_escapes_pipes_in_identifiers(self):
        report = analyze_runs(
            ['<testsuites><testcase classname="a|b" name="c"/></testsuites>']
        )
        self.assertIn(r"a\|b.c", to_markdown(report))

    def test_outputs_are_stable_across_repeated_calls(self):
        self.assertEqual(to_markdown(self.report), to_markdown(self.report))


if __name__ == "__main__":
    unittest.main()
