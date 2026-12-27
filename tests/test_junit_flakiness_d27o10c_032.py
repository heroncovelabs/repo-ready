"""Unit tests for repo_ready.junit_flakiness_d27o10c_032."""

from __future__ import annotations

import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d27o10c_032 import (
    FLAKY,
    NEWLY_REGRESSED,
    STABLE_FAIL,
    STABLE_PASS,
    MalformedJUnitError,
    TestResult,
    UnsafeJUnitError,
    analyze_runs,
    parse_junit_xml,
    to_json,
    to_markdown,
)

DOCTYPE_DOC = (
    '<?xml version="1.0" encoding="UTF-8"?>\n'
    '<!DOCTYPE testsuites [<!ENTITY a "x">]>\n'
    "<testsuites><testsuite name='s'><testcase classname='c' name='t'/>"
    "</testsuite></testsuites>"
)


UTF16_DOCTYPE_DOC = DOCTYPE_DOC.replace('encoding="UTF-8"', 'encoding="UTF-16"')


def suite(*cases: str) -> str:
    return (
        '<?xml version="1.0"?><testsuites><testsuite name="s">'
        + "".join(cases)
        + "</testsuite></testsuites>"
    )


def case(name: str, status: str = "pass", time: str | None = None) -> str:
    attr = f' time="{time}"' if time is not None else ""
    head = f'<testcase classname="pkg.mod" name="{name}"{attr}'
    if status == "pass":
        return head + "/>"
    if status == "fail":
        return head + '><failure message="boom">trace</failure></testcase>'
    if status == "error":
        return head + '><error message="boom"/></testcase>'
    if status == "skip":
        return head + "><skipped/></testcase>"
    raise AssertionError(status)


def run(**outcomes: str) -> tuple[TestResult, ...]:
    """Build one run from ``name=status`` pairs using the in-memory form."""
    results = []
    for name, status in outcomes.items():
        results.append(
            TestResult(identifier=f"pkg.mod.{name}", status=status, duration_s=None)
        )
    return tuple(results)


def by_id(report, identifier: str):
    matches = [row for row in report.tests if row.identifier == identifier]
    assert len(matches) == 1, identifier
    return matches[0]


class TestXmlEntityRejection(unittest.TestCase):
    def test_doctype_with_entity_is_refused_by_parser_target(self) -> None:
        with self.assertRaises(UnsafeJUnitError):
            parse_junit_xml(DOCTYPE_DOC)

    def test_doctype_refused_in_bytes_utf8(self) -> None:
        with self.assertRaises(UnsafeJUnitError):
            parse_junit_xml(DOCTYPE_DOC.encode("utf-8"))

    def test_doctype_refused_in_utf16_with_bom(self) -> None:
        with self.assertRaises(UnsafeJUnitError):
            parse_junit_xml(UTF16_DOCTYPE_DOC.encode("utf-16"))

    def test_doctype_refused_in_utf16_without_bom(self) -> None:
        # Without a BOM the parser detects UTF-16 by itself; a text-level
        # search over UTF-8 decoded bytes would not see the DOCTYPE.
        for codec in ("utf-16-le", "utf-16-be"):
            with self.subTest(codec=codec):
                with self.assertRaises(UnsafeJUnitError):
                    parse_junit_xml(UTF16_DOCTYPE_DOC.encode(codec))

    def test_doctype_refused_in_utf16_without_declaration(self) -> None:
        bare = DOCTYPE_DOC.split("?>", 1)[1].lstrip()
        for codec in ("utf-16", "utf-16-le", "utf-16-be"):
            with self.subTest(codec=codec):
                with self.assertRaises(UnsafeJUnitError):
                    parse_junit_xml(bare.encode(codec))

    def test_doctype_refused_when_text_was_decoded_from_utf16_without_bom(self) -> None:
        raw = UTF16_DOCTYPE_DOC.encode("utf-16-le")
        for decoded in (raw.decode("utf-8", "replace"), raw.decode("latin-1")):
            with self.subTest(decoded=decoded[:8]):
                with self.assertRaises(UnsafeJUnitError):
                    parse_junit_xml(decoded)

    def test_doctype_refused_as_text_with_plain_declaration(self) -> None:
        with self.assertRaises(UnsafeJUnitError):
            parse_junit_xml("<!DOCTYPE testsuites><testsuites/>")

    def test_doctype_refusal_message_does_not_echo_content(self) -> None:
        with self.assertRaisesRegex(UnsafeJUnitError, "DOCTYPE") as ctx:
            parse_junit_xml(DOCTYPE_DOC)
        self.assertNotIn("passwd", str(ctx.exception))
        self.assertNotIn("ENTITY", str(ctx.exception))

    def test_entity_reference_without_doctype_is_malformed(self) -> None:
        with self.assertRaises(MalformedJUnitError):
            parse_junit_xml("<testsuites><testcase name='&xxe;'/></testsuites>")

    def test_doctype_text_inside_cdata_is_not_a_doctype(self) -> None:
        payload = suite(
            "<testcase classname='c' name='t'><system-out>"
            "<![CDATA[<!DOCTYPE html>]]></system-out></testcase>"
        )
        self.assertEqual(len(parse_junit_xml(payload)), 1)

    def test_non_text_payload_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_junit_xml(None)  # type: ignore[arg-type]


class TestParsing(unittest.TestCase):
    def test_outcomes_and_durations_are_parsed_in_document_order(self) -> None:
        results = parse_junit_xml(
            suite(
                case("a", "pass", time="0.5"),
                case("b", "fail", time="1.25"),
                case("c", "error"),
                case("d", "skip", time="9"),
            )
        )
        self.assertEqual(
            [(r.identifier, r.status, r.duration_s) for r in results],
            [
                ("pkg.mod.a", "passed", 0.5),
                ("pkg.mod.b", "failed", 1.25),
                ("pkg.mod.c", "failed", None),
                ("pkg.mod.d", "skipped", 9.0),
            ],
        )

    def test_invalid_time_values_become_none(self) -> None:
        results = parse_junit_xml(
            suite(
                '<testcase name="x" time="nan"/>',
                '<testcase name="y" time="-1"/>',
                '<testcase name="z" time="abc"/>',
            )
        )
        self.assertEqual([r.duration_s for r in results], [None, None, None])

    def test_namespaced_report_is_read(self) -> None:
        payload = (
            '<testsuites xmlns="urn:junit"><testsuite>'
            '<testcase classname="c" name="t"/></testsuite></testsuites>'
        )
        self.assertEqual(
            [r.identifier for r in parse_junit_xml(payload)], ["c.t"]
        )

    def test_malformed_xml_raises_without_content(self) -> None:
        with self.assertRaises(MalformedJUnitError) as ctx:
            parse_junit_xml("<testsuites><testcase name='secret-token'")
        self.assertNotIn("secret-token", str(ctx.exception))


class TestEmptySuites(unittest.TestCase):
    def test_empty_payload_yields_no_results(self) -> None:
        self.assertEqual(parse_junit_xml("   \n"), ())
        self.assertEqual(parse_junit_xml(b""), ())

    def test_suite_without_cases_yields_no_results(self) -> None:
        self.assertEqual(parse_junit_xml(suite()), ())

    def test_no_runs_produce_empty_report(self) -> None:
        report = analyze_runs([])
        self.assertEqual(report.run_count, 0)
        self.assertEqual(report.tests, ())
        self.assertEqual(report.skipped_only, ())
        self.assertEqual(report.counts["stable_pass"], 0)

    def test_empty_runs_count_but_contribute_no_tests(self) -> None:
        report = analyze_runs([(), (), ()])
        self.assertEqual(report.run_count, 3)
        self.assertEqual(report.tests, ())

    def test_empty_json_and_markdown_are_well_formed(self) -> None:
        report = analyze_runs([])
        document = json.loads(to_json(report))
        self.assertEqual(document["tests"], [])
        self.assertIn("| Rank |", to_markdown(report))


class TestTransitions(unittest.TestCase):
    def test_always_passing_is_stable_pass(self) -> None:
        report = analyze_runs([run(t="passed"), run(t="passed"), run(t="passed")])
        row = by_id(report, "pkg.mod.t")
        self.assertEqual(row.classification, STABLE_PASS)
        self.assertEqual(row.pass_rate, Fraction(1))
        self.assertEqual(row.flip_rate, Fraction(0))

    def test_always_failing_is_stable_fail(self) -> None:
        report = analyze_runs([run(t="failed"), run(t="failed")])
        row = by_id(report, "pkg.mod.t")
        self.assertEqual(row.classification, STABLE_FAIL)
        self.assertEqual(row.pass_rate, Fraction(0))
        self.assertEqual(row.failed_runs, 2)

    def test_single_pass_to_fail_transition_is_newly_regressed(self) -> None:
        report = analyze_runs(
            [run(t="passed"), run(t="passed"), run(t="failed"), run(t="failed")]
        )
        row = by_id(report, "pkg.mod.t")
        self.assertEqual(row.classification, NEWLY_REGRESSED)
        self.assertEqual(row.pass_rate, Fraction(1, 2))

    def test_regression_on_latest_run_only_is_newly_regressed(self) -> None:
        report = analyze_runs([run(t="passed"), run(t="passed"), run(t="failed")])
        self.assertEqual(by_id(report, "pkg.mod.t").classification, NEWLY_REGRESSED)

    def test_recovery_after_failure_is_flaky_not_regressed(self) -> None:
        report = analyze_runs([run(t="passed"), run(t="failed"), run(t="passed")])
        row = by_id(report, "pkg.mod.t")
        self.assertEqual(row.classification, FLAKY)
        self.assertEqual(row.pass_rate, Fraction(2, 3))
        self.assertEqual(row.flip_rate, Fraction(1, 1))

    def test_alternating_outcomes_are_flaky_with_exact_flip_rate(self) -> None:
        report = analyze_runs(
            [run(t="passed"), run(t="failed"), run(t="passed"), run(t="failed")]
        )
        row = by_id(report, "pkg.mod.t")
        self.assertEqual(row.classification, FLAKY)
        self.assertEqual(row.pass_rate, Fraction(1, 2))
        self.assertEqual(row.flip_rate, Fraction(1, 1))

    def test_failure_history_before_trailing_streak_is_flaky(self) -> None:
        # Failed earlier, passed in between, failing again now: not a single
        # regression, so it is flaky.
        report = analyze_runs(
            [run(t="failed"), run(t="passed"), run(t="passed"), run(t="failed")]
        )
        self.assertEqual(by_id(report, "pkg.mod.t").classification, FLAKY)

    def test_flip_rate_is_exact_fraction_of_transitions(self) -> None:
        report = analyze_runs(
            [run(t="passed"), run(t="passed"), run(t="failed"), run(t="passed")]
        )
        row = by_id(report, "pkg.mod.t")
        self.assertEqual(row.flip_rate, Fraction(2, 3))

    def test_run_order_matters_for_classification(self) -> None:
        forward = analyze_runs([run(t="passed"), run(t="failed")])
        backward = analyze_runs([run(t="failed"), run(t="passed")])
        self.assertEqual(by_id(forward, "pkg.mod.t").classification, NEWLY_REGRESSED)
        self.assertEqual(by_id(backward, "pkg.mod.t").classification, FLAKY)

    def test_tests_missing_from_some_runs_use_only_executed_runs(self) -> None:
        report = analyze_runs([run(a="passed"), run(a="passed", b="failed"), run(b="failed")])
        self.assertEqual(by_id(report, "pkg.mod.a").executed_runs, 2)
        self.assertEqual(by_id(report, "pkg.mod.b").classification, STABLE_FAIL)

    def test_counts_per_classification(self) -> None:
        report = analyze_runs(
            [
                run(p="passed", f="failed", r="passed", x="passed"),
                run(p="passed", f="failed", r="failed", x="failed"),
                run(p="passed", f="failed", r="failed", x="passed"),
            ]
        )
        self.assertEqual(report.counts[STABLE_PASS], 1)
        self.assertEqual(report.counts[STABLE_FAIL], 1)
        self.assertEqual(report.counts[NEWLY_REGRESSED], 1)
        self.assertEqual(report.counts[FLAKY], 1)


class TestSkippedTests(unittest.TestCase):
    def test_skipped_runs_do_not_count_toward_pass_rate(self) -> None:
        report = analyze_runs(
            [run(t="passed"), run(t="skipped"), run(t="passed"), run(t="skipped")]
        )
        row = by_id(report, "pkg.mod.t")
        self.assertEqual(row.classification, STABLE_PASS)
        self.assertEqual(row.executed_runs, 2)
        self.assertEqual(row.skipped_runs, 2)
        self.assertEqual(row.pass_rate, Fraction(1))

    def test_skipped_run_does_not_break_a_regression(self) -> None:
        report = analyze_runs(
            [run(t="passed"), run(t="skipped"), run(t="failed")]
        )
        self.assertEqual(by_id(report, "pkg.mod.t").classification, NEWLY_REGRESSED)

    def test_skipped_only_test_is_listed_and_not_classified(self) -> None:
        report = analyze_runs([run(t="skipped"), run(t="skipped")])
        self.assertEqual(report.tests, ())
        self.assertEqual(report.skipped_only, ("pkg.mod.t",))

    def test_skipped_durations_are_ignored_for_p95(self) -> None:
        runs = [
            (TestResult("c.t", "passed", 1.0),),
            (TestResult("c.t", "skipped", 500.0),),
        ]
        self.assertEqual(by_id(analyze_runs(runs), "c.t").p95_duration_s, 1.0)

    def test_skipped_xml_case_is_parsed_as_skipped(self) -> None:
        results = parse_junit_xml(suite(case("t", "skip")))
        self.assertEqual(results[0].status, "skipped")


class TestDurationP95(unittest.TestCase):
    def test_nearest_rank_p95(self) -> None:
        runs = [
            (TestResult("c.t", "passed", float(value)),) for value in range(1, 21)
        ]
        # ceil(0.95 * 20) = 19 -> 19th smallest sample.
        self.assertEqual(by_id(analyze_runs(runs), "c.t").p95_duration_s, 19.0)

    def test_single_sample_p95_is_that_sample(self) -> None:
        runs = [(TestResult("c.t", "failed", 2.5),)]
        self.assertEqual(by_id(analyze_runs(runs), "c.t").p95_duration_s, 2.5)

    def test_missing_durations_give_none(self) -> None:
        runs = [(TestResult("c.t", "passed", None),)]
        self.assertIsNone(by_id(analyze_runs(runs), "c.t").p95_duration_s)


class TestRendering(unittest.TestCase):
    def build(self):
        return analyze_runs(
            [
                run(a="passed", b="passed", c="passed", d="skipped"),
                run(a="passed", b="failed", c="failed", d="skipped"),
                run(a="passed", b="failed", c="passed", d="skipped", e="skipped"),
            ]
        )

    def test_json_is_sorted_and_deterministic(self) -> None:
        report = self.build()
        text = to_json(report)
        self.assertEqual(text, to_json(report))
        document = json.loads(text)
        self.assertEqual(list(document), sorted(document))
        self.assertEqual(document["skipped_only"], ["pkg.mod.d", "pkg.mod.e"])

    def test_json_carries_exact_rates(self) -> None:
        document = json.loads(to_json(self.build()))
        rows = {row["identifier"]: row for row in document["tests"]}
        self.assertEqual(rows["pkg.mod.c"]["pass_rate"], "2/3")
        self.assertEqual(rows["pkg.mod.c"]["classification"], FLAKY)
        self.assertEqual(rows["pkg.mod.b"]["classification"], NEWLY_REGRESSED)
        self.assertEqual(rows["pkg.mod.a"]["classification"], STABLE_PASS)

    def test_ranking_is_by_flip_rate_then_failures(self) -> None:
        document = json.loads(to_json(self.build()))
        order = [row["identifier"] for row in document["tests"]]
        self.assertEqual(order, ["pkg.mod.c", "pkg.mod.b", "pkg.mod.a"])

    def test_ranking_breaks_ties_by_identifier(self) -> None:
        report = analyze_runs([run(z="failed", y="failed")])
        self.assertEqual([row.identifier for row in report.tests], ["pkg.mod.y", "pkg.mod.z"])

    def test_markdown_table_is_ranked_and_deterministic(self) -> None:
        report = self.build()
        text = to_markdown(report)
        self.assertEqual(text, to_markdown(report))
        rows = [line for line in text.splitlines() if line.startswith("| ") and "pkg.mod" in line]
        self.assertEqual(len(rows), 3)
        self.assertIn("| 1 | pkg.mod.c | flaky |", rows[0])
        self.assertIn("| 2 | pkg.mod.b | newly_regressed |", rows[1])
        self.assertIn("| 3 | pkg.mod.a | stable_pass |", rows[2])
        self.assertIn("Never executed", text)


if __name__ == "__main__":
    unittest.main()
