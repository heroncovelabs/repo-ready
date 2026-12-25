import json
import textwrap
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d25o2_019 import (
    FLAKY,
    NEWLY_REGRESSED,
    STABLE_FAIL,
    STABLE_PASS,
    CaseResult,
    aggregate_runs,
    parse_junit_results,
    render_json,
    render_markdown,
)


def suite(*cases: tuple[str, str, str, str | None]) -> str:
    """Build a JUnit report from (name, status, time, classname) tuples.

    status is "pass", "fail", or "skip"; time may be None to omit it.
    """
    parts = ["<testsuites><testsuite name='s'>"]
    for name, status, time, classname in cases:
        attrs = f" classname='{classname}' name='{name}'" if classname else f" name='{name}'"
        if time is not None:
            attrs += f" time='{time}'"
        if status == "pass":
            parts.append(f"<testcase{attrs}/>")
        elif status == "fail":
            parts.append(f"<testcase{attrs}><failure message='x'/></testcase>")
        elif status == "skip":
            parts.append(f"<testcase{attrs}><skipped/></testcase>")
        else:
            raise AssertionError(status)
    parts.append("</testsuite></testsuites>")
    return "".join(parts)


def case(name: str, status: str, time: str | None = "1.0") -> tuple:
    return (name, status, time, "pkg")


def triage_map(runs):
    return {test.identifier: test for test in aggregate_runs(runs).tests}


class TestParseJunitResults(unittest.TestCase):
    def test_statuses_identifiers_and_durations_in_order(self) -> None:
        xml = suite(
            ("a", "pass", "0.5", "pkg"),
            ("b", "fail", "1.25", "pkg"),
            ("c", "skip", None, "pkg"),
        )
        self.assertEqual(
            parse_junit_results(xml),
            (
                CaseResult("pkg.a", "passed", 0.5),
                CaseResult("pkg.b", "failed", 1.25),
                CaseResult("pkg.c", "skipped", None),
            ),
        )

    def test_error_element_counts_as_failure(self) -> None:
        xml = "<testsuite><testcase name='e'><error/></testcase></testsuite>"
        self.assertEqual(parse_junit_results(xml)[0].status, "failed")

    def test_unnamed_case_and_no_classname(self) -> None:
        xml = "<testsuite><testcase/><testcase name='only'/></testsuite>"
        self.assertEqual(
            [result.identifier for result in parse_junit_results(xml)],
            ["<unnamed>", "only"],
        )

    def test_namespaced_report(self) -> None:
        xml = (
            "<t:testsuites xmlns:t='urn:x'><t:testsuite>"
            "<t:testcase classname='C' name='n'><t:failure/></t:testcase>"
            "</t:testsuite></t:testsuites>"
        )
        self.assertEqual(parse_junit_results(xml), (CaseResult("C.n", "failed", None),))

    def test_empty_inputs_yield_no_results(self) -> None:
        for text in ("", "  \n\t", "\N{ZERO WIDTH NO-BREAK SPACE}", "<testsuites/>"):
            self.assertEqual(parse_junit_results(text), ())

    def test_empty_suite_has_no_cases(self) -> None:
        xml = "<testsuites><testsuite name='empty' tests='0'></testsuite></testsuites>"
        self.assertEqual(parse_junit_results(xml), ())

    def test_entity_and_doctype_payloads_are_rejected(self) -> None:
        xxe = textwrap.dedent(
            """\
            <?xml version="1.0"?>
            <!DOCTYPE t [<!ENTITY xxe SYSTEM "file:///etc/passwd">]>
            <testsuite><testcase name="&xxe;"/></testsuite>
            """
        )
        laughs = (
            '<!DOCTYPE t [<!ENTITY a "aa"><!ENTITY b "&a;&a;">]>'
            "<testsuite><testcase name='&b;'/></testsuite>"
        )
        standalone_entity = (
            '<!ENTITY x "y"><testsuite><testcase name="a"/></testsuite>'
        )
        lowercase = "<!doctype testsuite><testsuite/>"
        for text in (xxe, laughs, standalone_entity, lowercase):
            with self.assertRaises(ValueError):
                parse_junit_results(text)

    def test_malformed_xml_raises_without_content(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            parse_junit_results("<testsuite><testcase name='hunter2'>")
        self.assertNotIn("hunter2", str(ctx.exception))

    def test_bad_time_attribute_is_rejected(self) -> None:
        for raw in ("abc", "-1", "nan", "inf"):
            xml = f"<testsuite><testcase name='a' time='{raw}'/></testsuite>"
            with self.assertRaises(ValueError):
                parse_junit_results(xml)

    def test_blank_time_attribute_is_unknown(self) -> None:
        xml = "<testsuite><testcase name='a' time=' '/></testsuite>"
        self.assertIsNone(parse_junit_results(xml)[0].duration)

    def test_non_string_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_junit_results(b"<testsuite/>")  # type: ignore[arg-type]


class TestAggregateTransitions(unittest.TestCase):
    def test_stable_pass_and_stable_fail(self) -> None:
        runs = [
            ("r1", suite(case("ok", "pass"), case("bad", "fail"))),
            ("r2", suite(case("ok", "pass"), case("bad", "fail"))),
        ]
        tests = triage_map(runs)
        self.assertEqual(tests["pkg.ok"].classification, STABLE_PASS)
        self.assertEqual(tests["pkg.bad"].classification, STABLE_FAIL)
        self.assertEqual(tests["pkg.ok"].pass_rate, Fraction(1, 1))
        self.assertEqual(tests["pkg.bad"].pass_rate, Fraction(0, 1))
        self.assertEqual(tests["pkg.ok"].flakiness, Fraction(0, 2))

    def test_newly_regressed_pass_then_persistent_failure(self) -> None:
        runs = [
            ("r1", suite(case("t", "pass"))),
            ("r2", suite(case("t", "pass"))),
            ("r3", suite(case("t", "fail"))),
            ("r4", suite(case("t", "fail"))),
        ]
        test = triage_map(runs)["pkg.t"]
        self.assertEqual(test.classification, NEWLY_REGRESSED)
        self.assertEqual((test.passed_runs, test.failed_runs), (2, 2))
        self.assertEqual(test.pass_rate, Fraction(1, 2))

    def test_recovery_after_failure_is_flaky(self) -> None:
        runs = [
            ("r1", suite(case("t", "pass"))),
            ("r2", suite(case("t", "fail"))),
            ("r3", suite(case("t", "pass"))),
        ]
        self.assertEqual(triage_map(runs)["pkg.t"].classification, FLAKY)

    def test_failure_then_pass_is_flaky_not_regressed(self) -> None:
        runs = [
            ("r1", suite(case("t", "fail"))),
            ("r2", suite(case("t", "pass"))),
        ]
        self.assertEqual(triage_map(runs)["pkg.t"].classification, FLAKY)

    def test_intermittent_failures_are_flaky(self) -> None:
        runs = [
            ("r1", suite(case("t", "pass"))),
            ("r2", suite(case("t", "fail"))),
            ("r3", suite(case("t", "pass"))),
            ("r4", suite(case("t", "fail"))),
        ]
        test = triage_map(runs)["pkg.t"]
        self.assertEqual(test.classification, FLAKY)
        self.assertEqual(test.pass_rate, Fraction(1, 2))
        self.assertEqual(test.flakiness, Fraction(1, 2))

    def test_newly_regressed_without_prior_pass_is_stable_fail(self) -> None:
        runs = [("r1", suite(case("t", "fail"))), ("r2", suite(case("t", "fail")))]
        self.assertEqual(triage_map(runs)["pkg.t"].classification, STABLE_FAIL)

    def test_skipped_runs_are_ignored_for_classification(self) -> None:
        runs = [
            ("r1", suite(case("t", "pass"))),
            ("r2", suite(case("t", "skip", None))),
            ("r3", suite(case("t", "fail"))),
        ]
        test = triage_map(runs)["pkg.t"]
        self.assertEqual(test.classification, NEWLY_REGRESSED)
        self.assertEqual(test.executed_runs, 2)
        self.assertEqual(test.skipped_runs, 1)
        self.assertEqual(test.pass_rate, Fraction(1, 2))

    def test_test_skipped_everywhere_is_omitted(self) -> None:
        runs = [("r1", suite(case("t", "skip", None))), ("r2", suite(case("t", "skip", None)))]
        self.assertEqual(aggregate_runs(runs).tests, ())

    def test_test_missing_from_some_runs_uses_executed_runs_only(self) -> None:
        runs = [
            ("r1", suite(case("a", "pass"))),
            ("r2", suite(case("b", "fail"))),
        ]
        tests = triage_map(runs)
        self.assertEqual(tests["pkg.a"].executed_runs, 1)
        self.assertEqual(tests["pkg.a"].classification, STABLE_PASS)
        self.assertEqual(tests["pkg.b"].executed_runs, 1)
        self.assertEqual(tests["pkg.b"].classification, STABLE_FAIL)

    def test_empty_suite_run_contributes_nothing(self) -> None:
        runs = [("r1", "<testsuites/>"), ("r2", suite(case("t", "pass")))]
        test = triage_map(runs)["pkg.t"]
        self.assertEqual(test.executed_runs, 1)
        self.assertEqual(test.classification, STABLE_PASS)

    def test_all_empty_runs_give_empty_triage(self) -> None:
        report = aggregate_runs([("r1", ""), ("r2", "<testsuites/>")])
        self.assertEqual(report.tests, ())
        self.assertEqual(report.run_labels, ("r1", "r2"))

    def test_labels_are_stripped_and_kept_in_order(self) -> None:
        report = aggregate_runs([(" b ", suite()), ("a", suite())])
        self.assertEqual(report.run_labels, ("b", "a"))


class TestAggregateMetrics(unittest.TestCase):
    def test_duration_p95_nearest_rank(self) -> None:
        durations = [str(value) for value in range(1, 21)]
        runs = [
            (f"r{i}", suite(case("t", "pass", value)))
            for i, value in enumerate(durations)
        ]
        # nearest rank: ceil(0.95 * 20) = 19 -> 19th smallest value
        self.assertEqual(triage_map(runs)["pkg.t"].duration_p95, 19.0)

    def test_duration_p95_single_value_and_unknown(self) -> None:
        self.assertEqual(
            triage_map([("r1", suite(case("t", "pass", "2.5")))])["pkg.t"].duration_p95,
            2.5,
        )
        self.assertIsNone(
            triage_map([("r1", suite(case("t", "pass", None)))])["pkg.t"].duration_p95
        )

    def test_duration_p95_ignores_skipped_runs(self) -> None:
        runs = [
            ("r1", suite(case("t", "pass", "4.0"))),
            ("r2", suite(case("t", "skip", "99.0"))),
        ]
        self.assertEqual(triage_map(runs)["pkg.t"].duration_p95, 4.0)

    def test_ranking_by_flakiness_then_failures_then_identifier(self) -> None:
        runs = [
            ("r1", suite(case("zeta", "pass"), case("alpha", "pass"), case("mid", "fail"))),
            ("r2", suite(case("zeta", "fail"), case("alpha", "pass"), case("mid", "fail"))),
            ("r3", suite(case("zeta", "pass"), case("alpha", "pass"), case("mid", "fail"))),
            ("r4", suite(case("zeta", "fail"), case("alpha", "pass"), case("mid", "fail"))),
        ]
        order = [test.identifier for test in aggregate_runs(runs).tests]
        # zeta: flaky, flakiness 1/2; mid: stable fail (flakiness 0, 4 failures);
        # alpha: stable pass (flakiness 0, 0 failures).
        self.assertEqual(order, ["pkg.zeta", "pkg.mid", "pkg.alpha"])

    def test_ranking_breaks_ties_by_failed_count_then_name(self) -> None:
        runs = [
            ("r1", suite(case("b", "fail"), case("a", "fail"), case("c", "pass"))),
            ("r2", suite(case("b", "fail"), case("a", "fail"), case("c", "pass"))),
        ]
        order = [test.identifier for test in aggregate_runs(runs).tests]
        self.assertEqual(order, ["pkg.a", "pkg.b", "pkg.c"])

    def test_counts(self) -> None:
        runs = [
            ("r1", suite(case("p", "pass"), case("f", "fail"), case("x", "pass"))),
            ("r2", suite(case("p", "pass"), case("f", "fail"), case("x", "fail"))),
            ("r3", suite(case("p", "pass"), case("f", "fail"), case("x", "pass"))),
        ]
        report = aggregate_runs(runs)
        self.assertEqual(report.count(STABLE_PASS), 1)
        self.assertEqual(report.count(STABLE_FAIL), 1)
        self.assertEqual(report.count(FLAKY), 1)
        self.assertEqual(report.count(NEWLY_REGRESSED), 0)


class TestAggregateValidation(unittest.TestCase):
    def test_empty_run_list_rejected(self) -> None:
        with self.assertRaises(ValueError):
            aggregate_runs([])

    def test_blank_label_rejected(self) -> None:
        with self.assertRaises(ValueError):
            aggregate_runs([("  ", suite())])

    def test_wrong_shapes_rejected(self) -> None:
        with self.assertRaises(TypeError):
            aggregate_runs("not runs")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            aggregate_runs([("r1", suite(), "extra")])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            aggregate_runs([["r1", suite()]])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            aggregate_runs([("r1", None)])  # type: ignore[tuple-item]

    def test_entity_payload_in_any_run_rejected(self) -> None:
        runs = [
            ("r1", suite(case("t", "pass"))),
            ("r2", '<!DOCTYPE t [<!ENTITY e "x">]><testsuite/>'),
        ]
        with self.assertRaises(ValueError):
            aggregate_runs(runs)


class TestRendering(unittest.TestCase):
    def setUp(self) -> None:
        self.runs = [
            ("r1", suite(case("stable", "pass", "1.0"), case("flip", "pass", "2.0"))),
            ("r2", suite(case("stable", "pass", "1.0"), case("flip", "fail", "3.0"))),
        ]

    def test_json_is_sorted_and_exact(self) -> None:
        text = render_json(aggregate_runs(self.runs))
        data = json.loads(text)
        self.assertEqual(data["runs"], ["r1", "r2"])
        self.assertEqual(data["counts"][STABLE_PASS], 1)
        self.assertEqual(data["counts"][NEWLY_REGRESSED], 1)
        flip = data["tests"][0]
        self.assertEqual(flip["identifier"], "pkg.flip")
        self.assertEqual(flip["pass_rate"], "1/2")
        self.assertEqual(flip["flakiness"], "1/2")
        self.assertEqual(flip["duration_p95"], 3.0)
        self.assertEqual(text, render_json(aggregate_runs(self.runs)))
        self.assertEqual(text, json.dumps(data, sort_keys=True, indent=2) + "\n")

    def test_markdown_table_rows_in_rank_order(self) -> None:
        text = render_markdown(aggregate_runs(self.runs))
        lines = text.splitlines()
        self.assertEqual(lines[0], "# Flaky test triage")
        self.assertEqual(lines[2], "Runs: r1, r2")
        self.assertIn("| 1 | pkg.flip | newly_regressed | 1 | 1 | 0 | 1/2 | 1/2 | 3.000000 |", lines)
        self.assertIn("| 2 | pkg.stable | stable_pass | 0 | 2 | 0 | 1/1 | 0/1 | 1.000000 |", lines)

    def test_markdown_empty_triage(self) -> None:
        text = render_markdown(aggregate_runs([("only", "")]))
        self.assertIn("Runs: only", text)
        self.assertNotIn("| 1 |", text)


if __name__ == "__main__":
    unittest.main()
