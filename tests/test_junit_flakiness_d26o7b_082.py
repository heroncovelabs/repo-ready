import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d26o7b_082 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    JUnitCase,
    aggregate_runs,
    analyze_junit_xml_runs,
    parse_junit_run,
    to_json,
    to_markdown,
)


def suite(*cases: str) -> str:
    return '<?xml version="1.0"?><testsuites><testsuite name="s">' + "".join(cases) + "</testsuite></testsuites>"


def ok(name: str, t: str = "0.1") -> str:
    return f'<testcase classname="pkg.T" name="{name}" time="{t}"/>'


def bad(name: str, t: str = "0.1") -> str:
    return f'<testcase classname="pkg.T" name="{name}" time="{t}"><failure message="x"/></testcase>'


def skip(name: str, t: str = "0.0") -> str:
    return f'<testcase classname="pkg.T" name="{name}" time="{t}"><skipped/></testcase>'


def run_of(**statuses: str) -> tuple[JUnitCase, ...]:
    """Build a run from name=status pairs ('p', 'f', 's')."""
    mapping = {"p": PASSED, "f": FAILED, "s": SKIPPED}
    return tuple(JUnitCase(f"pkg.{name}", mapping[st], 1.0) for name, st in statuses.items())


def classify(seq: str) -> str:
    """Classify a single test from a sequence like 'PPF' (s = skipped)."""
    mapping = {"P": PASSED, "F": FAILED, "S": SKIPPED}
    runs = [run_of(t=mapping[c][0]) for c in seq]
    report = aggregate_runs(runs)
    return report.tests[0].classification


class ParseJUnitTests(unittest.TestCase):
    def test_parses_testsuites_with_pass_fail_skip_and_durations(self):
        xml = suite(ok("a", "0.5"), bad("b", "1.5"), skip("c", "2"))
        cases = parse_junit_run(xml)
        self.assertEqual(
            cases,
            (
                JUnitCase("pkg.T.a", PASSED, 0.5),
                JUnitCase("pkg.T.b", FAILED, 1.5),
                JUnitCase("pkg.T.c", SKIPPED, 2.0),
            ),
        )

    def test_error_element_counts_as_failure(self):
        xml = '<testsuite><testcase name="e"><error type="E"/></testcase></testsuite>'
        self.assertEqual(parse_junit_run(xml), (JUnitCase("e", FAILED, 0.0),))

    def test_missing_time_is_zero_and_invalid_time_is_rejected(self):
        xml = '<testsuite><testcase name="n"/></testsuite>'
        self.assertEqual(parse_junit_run(xml), (JUnitCase("n", PASSED, 0.0),))
        with self.assertRaises(ValueError):
            parse_junit_run('<testsuite><testcase name="n" time="abc"/></testsuite>')
        with self.assertRaises(ValueError):
            parse_junit_run('<testsuite><testcase name="n" time="-1"/></testsuite>')

    def test_duplicate_identifier_within_run_is_merged(self):
        xml = suite(ok("a", "1"), bad("a", "2"))
        self.assertEqual(parse_junit_run(xml), (JUnitCase("pkg.T.a", FAILED, 3.0),))

    def test_rejects_doctype_fail_closed(self):
        xml = '<?xml version="1.0"?><!DOCTYPE testsuites [<!ENTITY x "y">]><testsuites/>'
        with self.assertRaisesRegex(ValueError, "DOCTYPE"):
            parse_junit_run(xml)

    def test_rejects_external_entity_payload(self):
        xml = (
            '<!DOCTYPE r [<!ENTITY xxe SYSTEM "file:///etc/passwd">]>'
            "<testsuite><testcase name=\"&xxe;\"/></testsuite>"
        )
        with self.assertRaises(ValueError):
            parse_junit_run(xml)

    def test_rejects_internal_entity_bomb(self):
        # Billion-laughs style: the entity is declared in an internal subset.
        xml = (
            '<!DOCTYPE l [<!ENTITY a "aaaa"><!ENTITY b "&a;&a;">]>'
            "<testsuite><testcase name=\"&b;\"/></testsuite>"
        )
        with self.assertRaises(ValueError):
            parse_junit_run(xml)

    def test_doctype_after_bom_and_whitespace_is_rejected(self):
        xml = "\N{ZERO WIDTH NO-BREAK SPACE}  <!DOCTYPE t><testsuite/>"
        with self.assertRaises(ValueError):
            parse_junit_run(xml)

    def test_doctype_text_inside_cdata_is_not_a_declaration(self):
        xml = "<testsuite><testcase name=\"c\"><system-out><![CDATA[<!DOCTYPE html>]]></system-out></testcase></testsuite>"
        self.assertEqual(parse_junit_run(xml), (JUnitCase("c", PASSED, 0.0),))

    def test_malformed_xml_rejected_without_echoing_content(self):
        with self.assertRaises(ValueError) as ctx:
            parse_junit_run("<testsuite><testcase token=hunter2></testsuite>")
        self.assertNotIn("hunter2", str(ctx.exception))

    def test_non_string_rejected(self):
        with self.assertRaises(TypeError):
            parse_junit_run(b"<testsuite/>")  # type: ignore[arg-type]


class EmptyInputTests(unittest.TestCase):
    def test_empty_and_whitespace_input_yields_no_cases(self):
        self.assertEqual(parse_junit_run(""), ())
        self.assertEqual(parse_junit_run("   \n"), ())

    def test_empty_suites_yield_no_cases(self):
        self.assertEqual(parse_junit_run("<testsuites/>"), ())
        self.assertEqual(parse_junit_run('<testsuites><testsuite name="x" tests="0"/></testsuites>'), ())

    def test_aggregate_of_no_runs_is_empty(self):
        report = aggregate_runs([])
        self.assertEqual(report.runs, 0)
        self.assertEqual(report.tests, ())
        self.assertEqual(report.unexecuted, ())

    def test_runs_with_empty_suites_count_as_runs_but_no_tests(self):
        report = aggregate_runs([(), ()])
        self.assertEqual(report.runs, 2)
        self.assertEqual(report.tests, ())


class TransitionTests(unittest.TestCase):
    def test_all_pass_is_stable_pass(self):
        self.assertEqual(classify("PPPP"), STABLE_PASS)

    def test_all_fail_is_stable_fail(self):
        self.assertEqual(classify("FFF"), STABLE_FAIL)

    def test_single_run_pass_and_fail(self):
        self.assertEqual(classify("P"), STABLE_PASS)
        self.assertEqual(classify("F"), STABLE_FAIL)

    def test_pass_then_fail_is_newly_regressed(self):
        self.assertEqual(classify("PF"), NEWLY_REGRESSED)

    def test_pass_then_sustained_failure_is_newly_regressed(self):
        self.assertEqual(classify("PPFFF"), NEWLY_REGRESSED)

    def test_fail_then_pass_is_flaky(self):
        self.assertEqual(classify("FP"), FLAKY)

    def test_alternating_is_flaky(self):
        self.assertEqual(classify("PFPF"), FLAKY)

    def test_recovery_after_regression_is_flaky(self):
        self.assertEqual(classify("PFP"), FLAKY)

    def test_regression_after_flaky_history_is_flaky(self):
        self.assertEqual(classify("PFPFF"), FLAKY)

    def test_skipped_runs_do_not_break_pass_fail_sequence(self):
        # P, skipped, F -> still a pass-then-fail regression.
        self.assertEqual(classify("PSF"), NEWLY_REGRESSED)
        self.assertEqual(classify("PSP"), STABLE_PASS)

    def test_exact_pass_rate_and_flakiness(self):
        report = aggregate_runs([run_of(t="p"), run_of(t="f"), run_of(t="p")])
        t = report.tests[0]
        self.assertEqual(t.pass_rate, Fraction(2, 3))
        self.assertEqual(t.flakiness, Fraction(1, 1))  # 2 transitions over 2 gaps
        report2 = aggregate_runs([run_of(t="p"), run_of(t="p"), run_of(t="f"), run_of(t="p")])
        self.assertEqual(report2.tests[0].flakiness, Fraction(2, 3))
        self.assertEqual(report2.tests[0].pass_rate, Fraction(3, 4))

    def test_pass_rate_excludes_skipped_runs(self):
        report = aggregate_runs([run_of(t="p"), run_of(t="s"), run_of(t="s"), run_of(t="f")])
        t = report.tests[0]
        self.assertEqual(t.pass_rate, Fraction(1, 2))
        self.assertEqual(t.skipped, 2)
        self.assertEqual(t.runs, 2)

    def test_single_run_flakiness_is_zero(self):
        self.assertEqual(aggregate_runs([run_of(t="p")]).tests[0].flakiness, Fraction(0))

    def test_end_to_end_from_xml_runs(self):
        runs = [
            suite(ok("a"), bad("b"), ok("c")),
            suite(ok("a"), ok("b"), ok("c")),
            suite(ok("a"), bad("b"), bad("c")),
        ]
        report = analyze_junit_xml_runs(runs)
        by_name = {t.identifier: t for t in report.tests}
        self.assertEqual(by_name["pkg.T.a"].classification, STABLE_PASS)
        self.assertEqual(by_name["pkg.T.b"].classification, FLAKY)
        self.assertEqual(by_name["pkg.T.c"].classification, NEWLY_REGRESSED)


class SkippedTests(unittest.TestCase):
    def test_test_skipped_in_every_run_is_unexecuted_not_classified(self):
        report = aggregate_runs([run_of(x="s"), run_of(x="s")])
        self.assertEqual(report.tests, ())
        self.assertEqual(report.unexecuted, ("pkg.x",))

    def test_skipped_only_test_listed_in_markdown(self):
        md = to_markdown(aggregate_runs([run_of(x="s")]))
        self.assertIn("Never executed", md)
        self.assertIn("pkg.x", md)

    def test_skipped_counted_in_skipped_column(self):
        report = aggregate_runs([run_of(x="p"), run_of(x="s")])
        t = report.tests[0]
        self.assertEqual((t.passed, t.failed, t.skipped), (1, 0, 1))
        self.assertEqual(t.classification, STABLE_PASS)

    def test_skip_then_failure_only_is_stable_fail(self):
        report = aggregate_runs([run_of(x="s"), run_of(x="f")])
        self.assertEqual(report.tests[0].classification, STABLE_FAIL)

    def test_skipped_duration_contributes_to_p95(self):
        runs = [
            (JUnitCase("pkg.x", PASSED, 1.0),),
            (JUnitCase("pkg.x", SKIPPED, 100.0),),
        ]
        self.assertEqual(aggregate_runs(runs).tests[0].duration_p95, 100.0)


class DurationTests(unittest.TestCase):
    def test_p95_nearest_rank(self):
        runs = [(JUnitCase("pkg.x", PASSED, float(i)),) for i in range(1, 21)]
        # n=20 -> rank ceil(19) = 19 -> value 19.0
        self.assertEqual(aggregate_runs(runs).tests[0].duration_p95, 19.0)

    def test_p95_single_value(self):
        self.assertEqual(aggregate_runs([run_of(x="p")]).tests[0].duration_p95, 1.0)


class DeterministicOutputTests(unittest.TestCase):
    def setUp(self):
        self.runs = [
            suite(ok("a"), bad("b"), skip("c"), bad("d")),
            suite(ok("a"), ok("b"), skip("c"), bad("d")),
            suite(ok("a"), bad("b"), skip("c"), bad("d")),
        ]

    def test_json_is_sorted_and_stable(self):
        report = analyze_junit_xml_runs(self.runs)
        first = to_json(report)
        self.assertEqual(first, to_json(analyze_junit_xml_runs(self.runs)))
        data = json.loads(first)
        self.assertEqual(data["runs"], 3)
        self.assertEqual(
            [t["identifier"] for t in data["tests"]],
            ["pkg.T.b", "pkg.T.d", "pkg.T.a"],
        )
        self.assertEqual(data["tests"][0]["pass_rate_fraction"], "1/3")
        self.assertEqual(list(data["tests"][0].keys()), sorted(data["tests"][0].keys()))

    def test_markdown_ranked_by_flakiness_then_failures(self):
        md = to_markdown(analyze_junit_xml_runs(self.runs))
        rows = [line for line in md.splitlines() if line.startswith("| ") and "pkg.T" in line]
        self.assertEqual(len(rows), 3)
        self.assertIn("pkg.T.b", rows[0])
        self.assertIn("pkg.T.d", rows[1])
        self.assertIn("pkg.T.a", rows[2])

    def test_markdown_tie_break_by_failure_count_then_name(self):
        runs = [run_of(x="f", y="f", z="p"), run_of(x="f", y="p", z="p")]
        report = aggregate_runs(runs)
        self.assertEqual([t.identifier for t in report.ranked()][:2], ["pkg.y", "pkg.x"])

    def test_markdown_escapes_pipes(self):
        report = aggregate_runs([(JUnitCase("a|b", PASSED, 0.0),)])
        self.assertIn("a\\|b", to_markdown(report))


if __name__ == "__main__":
    unittest.main()
