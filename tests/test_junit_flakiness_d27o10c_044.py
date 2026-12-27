"""Unit tests for repo_ready.junit_flakiness_d27o10c_044."""

from __future__ import annotations

import json
import unittest

from repo_ready.junit_flakiness_d27o10c_044 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    CaseResult,
    RunReport,
    classify_runs,
    load_run,
    parse_junit_testsuites,
    to_json,
    to_markdown,
)

INTERNAL_DTD = (
    '<?xml version="1.0"?>\n'
    '<!DOCTYPE testsuites [<!ENTITY secret "hunter2">]>\n'
    "<testsuites><testsuite name='s'><testcase name='t' classname='c'>"
    "<system-out>&secret;</system-out></testcase></testsuite></testsuites>"
)
PLAIN = (
    '<testsuites><testsuite name="s">'
    '<testcase classname="pkg" name="ok" time="0.5"/>'
    '<testcase classname="pkg" name="bad" time="1.5"><failure>x</failure></testcase>'
    '<testcase classname="pkg" name="skip" time="0"><skipped/></testcase>'
    "</testsuite></testsuites>"
)


def run(label: str, **outcomes: str) -> RunReport:
    """Build a run where each keyword is a test name and the value its status."""
    return RunReport(
        label=label,
        cases=tuple(CaseResult(f"pkg.{name}", status, 1.0) for name, status in outcomes.items()),
    )


def by_id(report, name: str):
    return next(t for t in report.tests if t.identifier == f"pkg.{name}")


class TestXmlEntityRejection(unittest.TestCase):
    """C1: DOCTYPE/ENTITY payloads are refused by the parser target itself."""

    def assertRejected(self, source) -> None:
        with self.assertRaises(ValueError) as ctx:
            parse_junit_testsuites(source)
        self.assertIn("DOCTYPE", str(ctx.exception))
        self.assertNotIn("hunter2", str(ctx.exception))

    def test_internal_entity_doctype_rejected_as_utf8_bytes(self) -> None:
        self.assertRejected(INTERNAL_DTD.encode("utf-8"))

    def test_internal_entity_doctype_rejected_as_text(self) -> None:
        self.assertRejected(INTERNAL_DTD)

    def test_doctype_utf16_with_byte_order_mark_bytes_rejected(self) -> None:
        self.assertRejected(INTERNAL_DTD.encode("utf-16"))

    def test_doctype_utf16_without_byte_order_mark_bytes_rejected(self) -> None:
        self.assertRejected(INTERNAL_DTD.encode("utf-16-le"))

    def test_doctype_utf16_without_mark_decoded_to_text_rejected(self) -> None:
        # Decoded text carries no encoding hint, yet the parser must still refuse it.
        self.assertRejected(INTERNAL_DTD.encode("utf-16-le").decode("utf-16-le"))

    def test_doctype_without_any_entity_rejected(self) -> None:
        self.assertRejected(b"<!DOCTYPE testsuites><testsuites/>")

    def test_doctype_after_comment_and_processing_instruction_rejected(self) -> None:
        self.assertRejected(b"<?xml version='1.0'?><!-- c --><?pi x?><!DOCTYPE t><testsuites/>")

    def test_external_entity_reference_rejected(self) -> None:
        doc = (
            b'<!DOCTYPE t [<!ENTITY x SYSTEM "file:///etc/passwd">]>'
            b"<testsuites><testcase name='a'>&x;</testcase></testsuites>"
        )
        self.assertRejected(doc)

    def test_undefined_entity_reference_without_doctype_is_malformed(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            parse_junit_testsuites(b"<testsuites><testcase name='a'>&nope;</testcase></testsuites>")
        self.assertIn("malformed", str(ctx.exception))

    def test_valid_utf16_without_doctype_is_accepted(self) -> None:
        cases = parse_junit_testsuites(PLAIN.encode("utf-16"))
        self.assertEqual([c.status for c in cases], [PASSED, FAILED, SKIPPED])

    def test_valid_utf16_without_mark_and_without_doctype_is_accepted(self) -> None:
        cases = parse_junit_testsuites(PLAIN.encode("utf-16-le"))
        self.assertEqual(len(cases), 3)

    def test_non_string_non_bytes_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_junit_testsuites(None)  # type: ignore[arg-type]

    def test_empty_document_rejected(self) -> None:
        for empty in ("", "  \n", b""):
            with self.subTest(empty=empty), self.assertRaises(ValueError):
                parse_junit_testsuites(empty)

    def test_unexpected_root_element_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_junit_testsuites("<html><body/></html>")

    def test_malformed_xml_message_has_no_document_content(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            parse_junit_testsuites("<testsuites token='hunter2'><testcase")
        self.assertNotIn("hunter2", str(ctx.exception))


class TestRunTransitions(unittest.TestCase):
    """C2: classification across ordered runs."""

    def test_stable_pass_when_every_run_passes(self) -> None:
        report = classify_runs([run("r1", a="passed"), run("r2", a="passed")])
        self.assertEqual(by_id(report, "a").classification, STABLE_PASS)

    def test_stable_fail_when_every_run_fails(self) -> None:
        report = classify_runs([run("r1", a="failed"), run("r2", a="failed")])
        self.assertEqual(by_id(report, "a").classification, STABLE_FAIL)

    def test_newly_regressed_when_passes_then_failures(self) -> None:
        report = classify_runs(
            [run("r1", a="passed"), run("r2", a="passed"), run("r3", a="failed")]
        )
        self.assertEqual(by_id(report, "a").classification, NEWLY_REGRESSED)

    def test_newly_regressed_when_failure_persists(self) -> None:
        report = classify_runs([run("r1", a="passed"), run("r2", a="failed"), run("r3", a="failed")])
        self.assertEqual(by_id(report, "a").classification, NEWLY_REGRESSED)

    def test_flaky_when_passes_and_failures_alternate(self) -> None:
        report = classify_runs(
            [run("r1", a="passed"), run("r2", a="failed"), run("r3", a="passed")]
        )
        self.assertEqual(by_id(report, "a").classification, FLAKY)

    def test_flaky_when_recovering_after_failure(self) -> None:
        report = classify_runs([run("r1", a="failed"), run("r2", a="passed")])
        self.assertEqual(by_id(report, "a").classification, FLAKY)

    def test_order_matters_for_regression_detection(self) -> None:
        report = classify_runs([run("r1", a="failed"), run("r2", a="passed"), run("r3", a="passed")])
        self.assertNotEqual(by_id(report, "a").classification, NEWLY_REGRESSED)

    def test_exact_pass_rate_and_flakiness(self) -> None:
        report = classify_runs(
            [run("r1", a="passed"), run("r2", a="failed"), run("r3", a="passed"), run("r4", a="passed")]
        )
        test = by_id(report, "a")
        self.assertEqual((test.passed_runs, test.failed_runs, test.executed_runs), (3, 1, 4))
        self.assertEqual(test.pass_rate, 0.75)
        self.assertEqual(test.flips, 2)
        self.assertAlmostEqual(test.flakiness_score, 2 / 3)

    def test_one_third_pass_rate_is_exact_division(self) -> None:
        report = classify_runs([run("r1", a="passed"), run("r2", a="failed"), run("r3", a="failed")])
        self.assertEqual(by_id(report, "a").pass_rate, 1 / 3)

    def test_duration_p95_nearest_rank(self) -> None:
        runs = [
            RunReport("r%d" % i, (CaseResult("pkg.a", PASSED, float(i)),)) for i in range(1, 21)
        ]
        self.assertEqual(by_id(classify_runs(runs), "a").duration_p95, 19.0)

    def test_duration_p95_with_ten_runs_uses_maximum(self) -> None:
        runs = [RunReport("r%d" % i, (CaseResult("pkg.a", PASSED, float(i)),)) for i in range(1, 11)]
        self.assertEqual(by_id(classify_runs(runs), "a").duration_p95, 10.0)

    def test_test_absent_from_some_runs_counts_only_its_runs(self) -> None:
        report = classify_runs([run("r1", a="passed"), run("r2", b="failed"), run("r3", a="passed")])
        test = by_id(report, "a")
        self.assertEqual((test.executed_runs, test.pass_rate), (2, 1.0))

    def test_duplicate_identifier_in_one_run_is_failed_if_any_failed(self) -> None:
        report = classify_runs(
            [RunReport("r1", (CaseResult("pkg.a", PASSED, 1.0), CaseResult("pkg.a", FAILED, 2.0)))]
        )
        test = by_id(report, "a")
        self.assertEqual((test.classification, test.failed_runs), (STABLE_FAIL, 1))
        self.assertEqual(test.duration_p95, 3.0)

    def test_load_run_parses_xml_and_labels_run(self) -> None:
        report = load_run("ci-7", PLAIN)
        self.assertEqual(report.label, "ci-7")
        self.assertEqual(len(report.cases), 3)

    def test_load_run_rejects_empty_label(self) -> None:
        with self.assertRaises(ValueError):
            load_run("", PLAIN)


class TestSkippedTests(unittest.TestCase):
    """C4: skipped outcomes are neither passes nor failures."""

    def test_skipped_run_is_not_counted_as_pass(self) -> None:
        report = classify_runs([run("r1", a="passed"), run("r2", a="skipped"), run("r3", a="passed")])
        test = by_id(report, "a")
        self.assertEqual((test.executed_runs, test.skipped_runs, test.pass_rate), (2, 1, 1.0))
        self.assertEqual(test.classification, STABLE_PASS)

    def test_skipped_run_between_pass_and_fail_is_still_regression(self) -> None:
        report = classify_runs([run("r1", a="passed"), run("r2", a="skipped"), run("r3", a="failed")])
        self.assertEqual(by_id(report, "a").classification, NEWLY_REGRESSED)

    def test_skipped_run_does_not_hide_failure_pattern(self) -> None:
        report = classify_runs([run("r1", a="failed"), run("r2", a="skipped")])
        self.assertEqual(by_id(report, "a").classification, STABLE_FAIL)

    def test_skipped_only_test_is_listed_not_classified(self) -> None:
        report = classify_runs([run("r1", a="skipped"), run("r2", a="skipped")])
        self.assertEqual(report.tests, ())
        self.assertEqual(report.skipped_only, ("pkg.a",))

    def test_skip_element_parsed_as_skipped(self) -> None:
        cases = parse_junit_testsuites(PLAIN)
        self.assertEqual(cases[2].status, SKIPPED)

    def test_skip_does_not_contribute_pass_or_fail(self) -> None:
        cases = parse_junit_testsuites(PLAIN)
        self.assertEqual(sum(c.status == PASSED for c in cases), 1)
        self.assertEqual(sum(c.status == FAILED for c in cases), 1)


class TestEmptySuites(unittest.TestCase):
    """C4: empty suites are valid and contribute no tests."""

    def test_empty_testsuites_element_yields_no_cases(self) -> None:
        self.assertEqual(parse_junit_testsuites("<testsuites/>"), ())

    def test_testsuite_without_testcases_yields_no_cases(self) -> None:
        self.assertEqual(parse_junit_testsuites("<testsuites><testsuite name='x'/></testsuites>"), ())

    def test_empty_run_among_runs_does_not_change_classification(self) -> None:
        empty = load_run("r2", "<testsuites><testsuite name='x'/></testsuites>")
        report = classify_runs([run("r1", a="passed"), empty, run("r3", a="failed")])
        self.assertEqual(report.runs, ("r1", "r2", "r3"))
        self.assertEqual(by_id(report, "a").executed_runs, 2)
        self.assertEqual(by_id(report, "a").classification, NEWLY_REGRESSED)

    def test_no_runs_produces_empty_report(self) -> None:
        report = classify_runs([])
        self.assertEqual((report.runs, report.tests, report.skipped_only), ((), (), ()))
        self.assertEqual(report.counts(), {STABLE_PASS: 0, STABLE_FAIL: 0, FLAKY: 0, NEWLY_REGRESSED: 0})
        self.assertEqual(json.loads(to_json(report))["tests"], [])
        self.assertIn("# Flaky test triage", to_markdown(report))

    def test_missing_time_attribute_is_zero(self) -> None:
        cases = parse_junit_testsuites("<testsuites><testcase name='a'/></testsuites>")
        self.assertEqual(cases[0].duration, 0.0)

    def test_invalid_time_attribute_rejected(self) -> None:
        for bad in ("abc", "nan", "inf", "-1"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_junit_testsuites(f"<testsuites><testcase name='a' time='{bad}'/></testsuites>")


class TestRendering(unittest.TestCase):
    """C3: deterministic, ranked JSON and Markdown."""

    def sample(self):
        return classify_runs(
            [
                run("r1", steady="passed", flip="passed", reg="passed", broken="failed", skip="skipped"),
                run("r2", steady="passed", flip="failed", reg="passed", broken="failed", skip="skipped"),
                run("r3", steady="passed", flip="passed", reg="failed", broken="failed", skip="skipped"),
            ]
        )

    def test_json_is_byte_identical_across_calls(self) -> None:
        self.assertEqual(to_json(self.sample()), to_json(self.sample()))

    def test_json_keys_are_sorted(self) -> None:
        text = to_json(self.sample())
        payload = json.loads(text)
        self.assertEqual(text, json.dumps(payload, sort_keys=True, indent=2) + "\n")

    def test_json_ranking_by_flakiness_then_failures(self) -> None:
        tests = json.loads(to_json(self.sample()))["tests"]
        self.assertEqual([t["identifier"] for t in tests], ["pkg.flip", "pkg.reg", "pkg.broken", "pkg.steady"])
        self.assertEqual([t["rank"] for t in tests], [1, 2, 3, 4])

    def test_json_summary_counts(self) -> None:
        summary = json.loads(to_json(self.sample()))["summary"]
        self.assertEqual(summary, {STABLE_PASS: 1, STABLE_FAIL: 1, FLAKY: 1, NEWLY_REGRESSED: 1})

    def test_json_lists_skipped_only(self) -> None:
        self.assertEqual(json.loads(to_json(self.sample()))["skipped_only"], ["pkg.skip"])

    def test_markdown_rows_follow_json_ranking(self) -> None:
        lines = [line for line in to_markdown(self.sample()).splitlines() if line.startswith("| ") and "pkg." in line]
        names = [line.split("|")[2].strip() for line in lines]
        self.assertEqual(names, ["pkg.flip", "pkg.reg", "pkg.broken", "pkg.steady"])

    def test_markdown_escapes_pipes_in_identifiers(self) -> None:
        report = classify_runs([RunReport("r1", (CaseResult("a|b", PASSED, 0.0),))])
        self.assertIn(r"a\|b", to_markdown(report))

    def test_markdown_is_deterministic(self) -> None:
        self.assertEqual(to_markdown(self.sample()), to_markdown(self.sample()))


if __name__ == "__main__":
    unittest.main()
