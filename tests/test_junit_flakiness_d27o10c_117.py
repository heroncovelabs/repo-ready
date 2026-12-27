import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d27o10c_117 import (
    FLAKY,
    NEWLY_REGRESSED,
    STABLE_FAIL,
    STABLE_PASS,
    CaseResult,
    aggregate_runs,
    parse_junit_xml,
)

BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
ENTITY_DOC = (
    '<?xml version="1.0"?>\n'
    '<!DOCTYPE testsuites [<!ENTITY e "expanded">]>\n'
    "<testsuites><testsuite><testcase classname=\"a\" name=\"t\">"
    "<system-out>&e;</system-out></testcase></testsuite></testsuites>\n"
)


def case(identifier: str, status: str = "passed", time: float | None = None) -> CaseResult:
    classname, _, name = identifier.rpartition(".")
    return CaseResult(identifier, classname, name, status, time)


def run_xml(*specs: tuple) -> str:
    """Build a JUnit document from (name, 'p'|'f'|'s', time-or-None) tuples."""
    cases = []
    for name, kind, time in specs:
        attrs = f' classname="pkg" name="{name}"'
        if time is not None:
            attrs += f' time="{time}"'
        body = {"f": "<failure>boom</failure>", "s": "<skipped/>"}.get(kind, "")
        cases.append(f"<testcase{attrs}>{body}</testcase>")
    return "<testsuites><testsuite>" + "".join(cases) + "</testsuite></testsuites>"


def history(*kinds: str) -> list[tuple]:
    """A single test 'pkg.t' with the given outcome per run ('p', 'f' or 's')."""
    return [("t", kind, None) for kind in kinds]


def classify(*kinds: str) -> str:
    runs = [parse_junit_xml(run_xml(*[spec])) for spec in history(*kinds)]
    report = aggregate_runs(runs)
    assert len(report.tests) == 1, report
    return report.tests[0].classification


class TestXmlParsing(unittest.TestCase):
    def test_plain_report_yields_cases_in_order(self) -> None:
        cases = parse_junit_xml(run_xml(("a", "p", 0.5), ("b", "f", None), ("c", "s", None)))
        self.assertEqual([c.identifier for c in cases], ["pkg.a", "pkg.b", "pkg.c"])
        self.assertEqual([c.status for c in cases], ["passed", "failed", "skipped"])
        self.assertEqual(cases[0].duration, 0.5)
        self.assertIsNone(cases[1].duration)

    def test_error_child_counts_as_failed(self) -> None:
        xml = '<testsuites><testcase classname="c" name="n"><error>x</error></testcase></testsuites>'
        self.assertEqual(parse_junit_xml(xml)[0].status, "failed")

    def test_namespaced_report_is_parsed(self) -> None:
        xml = '<x:testsuites xmlns:x="urn:junit"><x:testcase name="n"/></x:testsuites>'
        cases = parse_junit_xml(xml)
        self.assertEqual([c.identifier for c in cases], ["n"])

    def test_doctype_with_entity_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_junit_xml(ENTITY_DOC)

    def test_doctype_without_entity_is_rejected(self) -> None:
        # Fail closed: any DOCTYPE is refused, not only ones declaring entities.
        with self.assertRaises(ValueError):
            parse_junit_xml("<!DOCTYPE testsuites><testsuites/>")

    def test_doctype_after_comment_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_junit_xml("<!-- c --><!DOCTYPE testsuites><testsuites/>")

    def test_doctype_rejected_as_utf8_bytes(self) -> None:
        with self.assertRaises(ValueError):
            parse_junit_xml(ENTITY_DOC.encode("utf-8"))

    def test_utf16_doctype_with_byte_order_mark_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_junit_xml(ENTITY_DOC.encode("utf-16"))

    def test_utf16_doctype_without_byte_order_mark_is_rejected(self) -> None:
        # No BOM: a byte-level search for "<!DOCTYPE" would miss this, but expat
        # detects UTF-16 by itself and reaches the DOCTYPE handler.
        self.assertNotIn(b"<!DOCTYPE", ENTITY_DOC.encode("utf-16-le"))
        with self.assertRaises(ValueError):
            parse_junit_xml(ENTITY_DOC.encode("utf-16-le"))
        with self.assertRaises(ValueError):
            parse_junit_xml(ENTITY_DOC.encode("utf-16-be"))

    def test_utf16_doctype_without_byte_order_mark_decoded_as_text_is_rejected(self) -> None:
        text = ENTITY_DOC.encode("utf-16-le").decode("utf-8")
        self.assertNotIn("<!DOCTYPE", text)
        with self.assertRaises(ValueError):
            parse_junit_xml(text)

    def test_utf16_doctype_with_byte_order_mark_as_text_is_rejected(self) -> None:
        text = ENTITY_DOC.encode("utf-16").decode("utf-16")
        with self.assertRaises(ValueError):
            parse_junit_xml(text)

    def test_text_with_leading_bom_is_parsed(self) -> None:
        cases = parse_junit_xml(BOM + run_xml(("a", "p", None)))
        self.assertEqual(len(cases), 1)

    def test_external_entity_reference_is_rejected(self) -> None:
        xml = (
            '<!DOCTYPE r [<!ENTITY x SYSTEM "file:///etc/passwd">]>'
            "<r>&x;</r>"
        )
        with self.assertRaises(ValueError):
            parse_junit_xml(xml)

    def test_undeclared_entity_reference_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_junit_xml("<testsuites><testcase name='a&undefined;'/></testsuites>")

    def test_malformed_xml_is_rejected_without_echoing_content(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            parse_junit_xml("<testsuites><testcase token='hunter2'></testsuites>")
        self.assertNotIn("hunter2", str(ctx.exception))
        self.assertIn("line 1", str(ctx.exception))

    def test_non_string_input_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_junit_xml(None)  # type: ignore[arg-type]

    def test_invalid_time_attribute_is_rejected(self) -> None:
        for bad in ("abc", "-1", "nan", "inf"):
            with self.subTest(time=bad):
                xml = f'<testsuites><testcase name="t" time="{bad}"/></testsuites>'
                with self.assertRaises(ValueError):
                    parse_junit_xml(xml)


class TestRunTransitions(unittest.TestCase):
    def test_always_passing_is_stable_pass(self) -> None:
        self.assertEqual(classify("p", "p", "p"), STABLE_PASS)

    def test_always_failing_is_stable_fail(self) -> None:
        self.assertEqual(classify("f", "f", "f"), STABLE_FAIL)

    def test_single_run_passing_is_stable_pass(self) -> None:
        self.assertEqual(classify("p"), STABLE_PASS)

    def test_pass_then_persistent_failure_is_newly_regressed(self) -> None:
        self.assertEqual(classify("p", "p", "f", "f"), NEWLY_REGRESSED)

    def test_failure_then_recovery_is_flaky(self) -> None:
        self.assertEqual(classify("f", "f", "p"), FLAKY)

    def test_alternating_outcomes_are_flaky(self) -> None:
        self.assertEqual(classify("p", "f", "p", "f"), FLAKY)

    def test_regression_that_recovers_then_fails_again_is_flaky(self) -> None:
        self.assertEqual(classify("p", "f", "p", "f", "f"), FLAKY)

    def test_transitions_and_flakiness_are_counted(self) -> None:
        runs = [parse_junit_xml(run_xml(("t", k, None))) for k in "pfpp"]
        test = aggregate_runs(runs).tests[0]
        self.assertEqual(test.transitions, 2)
        self.assertEqual(test.flakiness, Fraction(2, 3))

    def test_absent_run_does_not_count_for_or_against_a_test(self) -> None:
        runs = [
            parse_junit_xml(run_xml(("t", "p", None))),
            parse_junit_xml(run_xml(("other", "f", None))),
            parse_junit_xml(run_xml(("t", "p", None))),
        ]
        test = next(t for t in aggregate_runs(runs).tests if t.name == "t")
        self.assertEqual(test.executed, 2)
        self.assertEqual(test.classification, STABLE_PASS)

    def test_runs_are_classified_in_given_order(self) -> None:
        # Reversing the run order changes a regression into a recovery.
        self.assertEqual(classify("p", "p", "f"), NEWLY_REGRESSED)
        self.assertEqual(classify("f", "p", "p"), FLAKY)

    def test_duplicate_entries_in_one_run_fail_if_any_fail(self) -> None:
        xml = (
            "<testsuites>"
            '<testcase classname="pkg" name="t"/>'
            '<testcase classname="pkg" name="t"><failure/></testcase>'
            "</testsuites>"
        )
        report = aggregate_runs([parse_junit_xml(xml)])
        self.assertEqual(report.tests[0].failed, 1)
        self.assertEqual(report.tests[0].classification, STABLE_FAIL)


class TestRatesAndDurations(unittest.TestCase):
    def test_pass_rate_is_exact_fraction(self) -> None:
        runs = [parse_junit_xml(run_xml(("t", k, None))) for k in "ppf"]
        test = aggregate_runs(runs).tests[0]
        self.assertEqual((test.passed, test.failed, test.executed), (2, 1, 3))
        self.assertEqual(test.to_dict()["pass_rate"], "2/3")

    def test_duration_p95_uses_nearest_rank(self) -> None:
        # 20 samples 1..20: ceil(0.95 * 20) = 19th smallest value.
        runs = [
            parse_junit_xml(run_xml(("t", "p", float(i)))) for i in range(1, 21)
        ]
        self.assertEqual(aggregate_runs(runs).tests[0].duration_p95, 19.0)

    def test_duration_p95_of_single_sample_is_that_sample(self) -> None:
        runs = [parse_junit_xml(run_xml(("t", "p", 0.25)))]
        self.assertEqual(aggregate_runs(runs).tests[0].duration_p95, 0.25)

    def test_duration_p95_is_none_without_time_attributes(self) -> None:
        runs = [parse_junit_xml(run_xml(("t", "p", None)))]
        self.assertIsNone(aggregate_runs(runs).tests[0].duration_p95)

    def test_failed_run_durations_still_count_for_p95(self) -> None:
        runs = [
            parse_junit_xml(run_xml(("t", "p", 1.0))),
            parse_junit_xml(run_xml(("t", "f", 9.0))),
        ]
        self.assertEqual(aggregate_runs(runs).tests[0].duration_p95, 9.0)


class TestSkippedTests(unittest.TestCase):
    def test_skipped_run_is_excluded_from_pass_rate(self) -> None:
        runs = [parse_junit_xml(run_xml(("t", k, None))) for k in "pfs"]
        test = aggregate_runs(runs).tests[0]
        self.assertEqual(test.executed, 2)
        self.assertEqual(test.to_dict()["pass_rate"], "1/2")

    def test_skipped_runs_are_counted_separately(self) -> None:
        runs = [parse_junit_xml(run_xml(("t", k, None))) for k in "pss"]
        test = aggregate_runs(runs).tests[0]
        self.assertEqual(test.skipped, 2)
        self.assertEqual(test.classification, STABLE_PASS)

    def test_skipped_run_does_not_break_a_transition(self) -> None:
        # p, s, f is one pass-to-fail transition across executed runs.
        self.assertEqual(classify("p", "s", "f"), NEWLY_REGRESSED)

    def test_test_skipped_in_every_run_is_not_executed(self) -> None:
        runs = [parse_junit_xml(run_xml(("t", "s", None))) for _ in range(3)]
        report = aggregate_runs(runs)
        self.assertEqual(report.tests, ())
        self.assertEqual(report.not_executed, ("pkg.t",))

    def test_skipped_only_test_is_not_listed_as_a_trend(self) -> None:
        runs = [parse_junit_xml(run_xml(("skip_me", "s", None), ("t", "p", None)))]
        report = aggregate_runs(runs)
        self.assertEqual([t.name for t in report.tests], ["t"])
        self.assertEqual(report.not_executed, ("pkg.skip_me",))


class TestEmptySuites(unittest.TestCase):
    def test_empty_testsuites_element_yields_no_cases(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), ())

    def test_empty_testsuite_element_yields_no_cases(self) -> None:
        self.assertEqual(parse_junit_xml('<testsuites><testsuite name="x" tests="0"/></testsuites>'), ())

    def test_whitespace_only_input_yields_no_cases(self) -> None:
        self.assertEqual(parse_junit_xml("  \n\t"), ())
        self.assertEqual(parse_junit_xml(b" \n"), ())

    def test_no_runs_produces_empty_report(self) -> None:
        report = aggregate_runs([])
        self.assertEqual(report.run_count, 0)
        self.assertEqual(report.tests, ())
        self.assertEqual(report.not_executed, ())

    def test_runs_without_cases_produce_empty_report(self) -> None:
        report = aggregate_runs([parse_junit_xml("<testsuites/>"), parse_junit_xml("")])
        self.assertEqual(report.run_count, 2)
        self.assertEqual(report.tests, ())

    def test_empty_report_renders_in_both_formats(self) -> None:
        report = aggregate_runs([])
        self.assertEqual(json.loads(report.to_json())["tests"], [])
        self.assertIn("| Rank |", report.to_markdown())
        self.assertNotIn("| 1 |", report.to_markdown())


class TestReports(unittest.TestCase):
    def build(self, order: tuple[str, ...] = ("a", "b", "c")) -> object:
        # a: flaky (p f p f), b: newly regressed (p p f f), c: stable fail with 4 failures.
        patterns = {"a": "pfpf", "b": "ppff", "c": "ffff"}
        runs = []
        for i in range(4):
            specs = [(name, patterns[name][i], None) for name in order]
            runs.append(parse_junit_xml(run_xml(*specs)))
        return aggregate_runs(runs)

    def test_json_is_sorted_and_ends_with_newline(self) -> None:
        text = self.build().to_json()
        self.assertTrue(text.endswith("\n"))
        data = json.loads(text)
        self.assertEqual(list(data), sorted(data))
        self.assertEqual(data["run_count"], 4)
        self.assertEqual(data["summary"][FLAKY], 1)
        self.assertEqual(data["summary"][NEWLY_REGRESSED], 1)
        self.assertEqual(data["summary"][STABLE_FAIL], 1)

    def test_json_is_independent_of_input_order(self) -> None:
        self.assertEqual(
            self.build(("a", "b", "c")).to_json(),
            self.build(("c", "a", "b")).to_json(),
        )

    def test_json_is_byte_identical_across_calls(self) -> None:
        report = self.build()
        self.assertEqual(report.to_json(), report.to_json())

    def test_tests_are_ranked_by_flakiness_then_failures(self) -> None:
        # flakiness: a = 3/3 (every transition), b = 1/3, c = 0.
        tests = [t.name for t in self.build().tests]
        self.assertEqual(tests, ["a", "b", "c"])

    def test_ties_are_broken_by_failure_count_then_identifier(self) -> None:
        runs = [
            parse_junit_xml(run_xml(("x", "f", None), ("y", "f", None), ("z", "p", None))),
            parse_junit_xml(run_xml(("x", "p", None), ("y", "f", None), ("z", "p", None))),
        ]
        report = aggregate_runs(runs)
        # x is flaky (flakiness 1); y and z have flakiness 0, and y has more failures.
        self.assertEqual([t.name for t in report.tests], ["x", "y", "z"])

    def test_markdown_table_follows_ranking(self) -> None:
        lines = [line for line in self.build().to_markdown().splitlines() if line.startswith("| ")]
        body = [line for line in lines if line.split("|")[1].strip().isdigit()]
        self.assertEqual(len(body), 3)
        self.assertIn("| 1 | a |", body[0])
        self.assertIn("| 2 | b |", body[1])
        self.assertIn("| 3 | c |", body[2])
        self.assertIn("newly_regressed", body[1])
        self.assertIn("| 1/2 |", body[0])

    def test_markdown_escapes_pipes_in_names(self) -> None:
        runs = [parse_junit_xml(run_xml(("a|b", "p", None)))]
        self.assertIn("a\\|b", aggregate_runs(runs).to_markdown())

    def test_markdown_lists_not_executed_tests(self) -> None:
        runs = [parse_junit_xml(run_xml(("gone", "s", None)))]
        self.assertIn("Not executed", aggregate_runs(runs).to_markdown())

    def test_markdown_is_identical_across_calls(self) -> None:
        report = self.build()
        self.assertEqual(report.to_markdown(), report.to_markdown())


if __name__ == "__main__":
    unittest.main()
