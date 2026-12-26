import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d25o6b_043 import (
    FLAKY,
    NEWLY_REGRESSED,
    STABLE_FAIL,
    STABLE_PASS,
    CaseResult,
    classify_runs,
    parse_junit_xml,
    to_json,
    to_markdown,
)


def suite(*cases: str) -> str:
    """Wrap testcase fragments in a <testsuites> document."""
    return "<testsuites><testsuite name='s'>" + "".join(cases) + "</testsuite></testsuites>"


def ok(name: str, time: str = "1.0") -> str:
    return f"<testcase classname='m' name='{name}' time='{time}'/>"


def bad(name: str, time: str = "1.0") -> str:
    return f"<testcase classname='m' name='{name}' time='{time}'><failure message='x'/></testcase>"


def skip(name: str) -> str:
    return f"<testcase classname='m' name='{name}' time='0'><skipped/></testcase>"


def run_for(outcomes: str, name: str = "t") -> str:
    """Build a run where the single test `name` has outcomes like 'PPF' ('P'/'F'/'S')."""
    cases = {"P": ok, "F": bad, "S": skip}
    return suite(*(cases[c](name) for c in outcomes))


def classification_of(outcomes: str) -> str:
    report = classify_runs([run_for(outcomes)])
    return report.tests[0].classification


class ParseJUnitTests(unittest.TestCase):
    def test_parses_statuses_and_durations(self):
        cases = parse_junit_xml(
            "<testsuites><testsuite>"
            "<testcase classname='a' name='p' time='0.5'/>"
            "<testcase classname='a' name='f' time='1.5'><error/></testcase>"
            "<testcase classname='a' name='s' time='0'><skipped/></testcase>"
            "</testsuite></testsuites>"
        )
        self.assertEqual(
            cases,
            [
                CaseResult("a.p", "pass", 0.5),
                CaseResult("a.f", "fail", 1.5),
                CaseResult("a.s", "skip", 0.0),
            ],
        )

    def test_rejects_doctype_before_parsing(self):
        payload = (
            "<?xml version='1.0'?><!DOCTYPE testsuites [<!ENTITY e 'boom'>]>"
            "<testsuites><testcase name='&e;'/></testsuites>"
        )
        with self.assertRaises(ValueError):
            parse_junit_xml(payload)

    def test_rejects_entity_declaration_without_doctype_wording(self):
        # An ENTITY marker anywhere in the document is refused fail-closed.
        payload = "<testsuites><!--<!ENTITY x 'y'>--></testsuites>"
        with self.assertRaises(ValueError):
            parse_junit_xml(payload)

    def test_rejects_external_entity_doctype(self):
        payload = (
            "<!DOCTYPE testsuites SYSTEM 'file:///etc/passwd'>"
            "<testsuites/>"
        )
        with self.assertRaises(ValueError):
            parse_junit_xml(payload)

    def test_entity_error_does_not_echo_document(self):
        secret = "SECRET-TOKEN-123"
        payload = f"<!DOCTYPE t [<!ENTITY e '{secret}'>]><testsuites/>"
        with self.assertRaises(ValueError) as ctx:
            parse_junit_xml(payload)
        self.assertNotIn(secret, str(ctx.exception))

    def test_rejects_non_string_input(self):
        with self.assertRaises(TypeError):
            parse_junit_xml(b"<testsuites/>")

    def test_rejects_malformed_and_wrong_root(self):
        with self.assertRaises(ValueError):
            parse_junit_xml("<testsuites><testcase></testsuites>")
        with self.assertRaises(ValueError):
            parse_junit_xml("<report><testcase name='x'/></report>")

    def test_rejects_invalid_time_attribute(self):
        for bad_time in ("abc", "-1", "nan", "inf"):
            with self.subTest(time=bad_time):
                with self.assertRaises(ValueError):
                    parse_junit_xml(suite(ok("t", time=bad_time)))


class TransitionTests(unittest.TestCase):
    def test_stable_pass(self):
        self.assertEqual(classification_of("PPP"), STABLE_PASS)

    def test_stable_fail(self):
        self.assertEqual(classification_of("FFF"), STABLE_FAIL)

    def test_pass_then_persistent_failure_is_newly_regressed(self):
        self.assertEqual(classification_of("PPFF"), NEWLY_REGRESSED)

    def test_single_pass_then_fail_is_newly_regressed(self):
        self.assertEqual(classification_of("PF"), NEWLY_REGRESSED)

    def test_failure_then_pass_is_flaky_not_regression(self):
        self.assertEqual(classification_of("FP"), FLAKY)

    def test_alternating_is_flaky(self):
        self.assertEqual(classification_of("PFPF"), FLAKY)

    def test_recovered_regression_is_flaky(self):
        self.assertEqual(classification_of("PFP"), FLAKY)

    def test_flaky_rate_and_transition_counts_exact(self):
        report = classify_runs([run_for(s) for s in ("P", "F", "P", "P")])
        test = report.tests[0]
        self.assertEqual(test.runs, 4)
        self.assertEqual(test.passes, 3)
        self.assertEqual(test.failures, 1)
        self.assertEqual(test.pass_rate, Fraction(3, 4))
        # 2 status changes over 3 consecutive pairs
        self.assertEqual(test.flakiness, Fraction(2, 3))

    def test_missing_test_in_a_run_is_not_counted_as_outcome(self):
        runs = [suite(ok("a")), suite(ok("b")), suite(bad("a"))]
        report = classify_runs(runs)
        by_id = {t.identifier: t for t in report.tests}
        self.assertEqual(by_id["m.a"].classification, NEWLY_REGRESSED)
        self.assertEqual(by_id["m.a"].runs, 2)
        self.assertEqual(by_id["m.b"].classification, STABLE_PASS)

    def test_single_execution_has_zero_flakiness(self):
        test = classify_runs([run_for("F")]).tests[0]
        self.assertEqual(test.flakiness, Fraction(0))
        self.assertEqual(test.classification, STABLE_FAIL)


class SkippedTests(unittest.TestCase):
    def test_skips_excluded_from_rate_and_runs(self):
        report = classify_runs([run_for(s) for s in ("PS", "SF", "PS")])
        test = report.tests[0]
        self.assertEqual(test.runs, 3)
        self.assertEqual(test.passes, 2)
        self.assertEqual(test.failures, 1)
        self.assertEqual(test.pass_rate, Fraction(2, 3))

    def test_skip_between_pass_and_fail_does_not_break_regression(self):
        self.assertEqual(classification_of("PSF"), NEWLY_REGRESSED)

    def test_skip_only_test_is_not_classified(self):
        report = classify_runs([run_for("SS")])
        self.assertEqual(report.tests, ())
        self.assertEqual(report.not_executed_tests, ("m.t",))

    def test_skip_only_test_absent_from_markdown_table_but_listed(self):
        md = to_markdown(classify_runs([run_for("SS")]))
        self.assertIn("Not executed", md)
        self.assertIn("m.t", md)
        self.assertNotIn("| 1 | m.t |", md)


class EmptySuiteTests(unittest.TestCase):
    def test_empty_testsuites_yields_no_cases(self):
        self.assertEqual(parse_junit_xml("<testsuites></testsuites>"), [])

    def test_empty_testsuite_root_yields_no_cases(self):
        self.assertEqual(parse_junit_xml("<testsuite name='x'/>"), [])

    def test_empty_runs_produce_empty_report(self):
        report = classify_runs(["<testsuites/>", "<testsuites/>"])
        self.assertEqual(report.run_count, 2)
        self.assertEqual(report.tests, ())
        self.assertEqual(report.not_executed_tests, ())
        data = json.loads(to_json(report))
        self.assertEqual(data["tests"], [])

    def test_no_runs_at_all(self):
        report = classify_runs([])
        self.assertEqual(report.run_count, 0)
        self.assertEqual(report.tests, ())


class DurationTests(unittest.TestCase):
    def test_p95_nearest_rank(self):
        durations = [str(i) for i in range(1, 21)]  # 1..20
        runs = [suite(ok("t", time=d)) for d in durations]
        test = classify_runs(runs).tests[0]
        # ceil(0.95 * 20) = 19 -> 19th smallest value
        self.assertEqual(test.duration_p95, 19.0)

    def test_p95_single_sample(self):
        test = classify_runs([suite(ok("t", time="2.5"))]).tests[0]
        self.assertEqual(test.duration_p95, 2.5)

    def test_p95_none_without_time_attributes(self):
        test = classify_runs(["<testsuites><testcase classname='m' name='t'/></testsuites>"]).tests[0]
        self.assertIsNone(test.duration_p95)

    def test_skipped_durations_excluded_from_p95(self):
        runs = [suite(ok("t", time="1")), suite(skip("t"))]
        test = classify_runs(runs).tests[0]
        self.assertEqual(test.duration_p95, 1.0)


class RankingAndOutputTests(unittest.TestCase):
    def setUp(self):
        self.runs = [
            suite(ok("stable"), bad("hard"), ok("flip"), ok("reg")),
            suite(ok("stable"), bad("hard"), bad("flip"), ok("reg")),
            suite(ok("stable"), bad("hard"), ok("flip"), bad("reg")),
            suite(ok("stable"), bad("hard"), bad("flip"), bad("reg")),
        ]

    def test_ranking_by_flakiness_then_failures(self):
        report = classify_runs(self.runs)
        order = [t.identifier for t in report.tests]
        # flip: 3/3 transitions = 1; reg: 1/3 transitions; hard: 0 flakiness, 4 failures;
        # stable: 0 flakiness, 0 failures
        self.assertEqual(order, ["m.flip", "m.reg", "m.hard", "m.stable"])

    def test_json_is_sorted_and_deterministic(self):
        first = to_json(classify_runs(self.runs))
        second = to_json(classify_runs(list(self.runs)))
        self.assertEqual(first, second)
        data = json.loads(first)
        self.assertEqual(data["run_count"], 4)
        self.assertEqual(list(data.keys()), sorted(data.keys()))
        flip = data["tests"][0]
        self.assertEqual(flip["pass_rate"], "1/2")
        self.assertEqual(flip["flakiness"], "1/1")
        self.assertEqual(flip["classification"], FLAKY)

    def test_markdown_table_order_and_content(self):
        md = to_markdown(classify_runs(self.runs))
        lines = [l for l in md.splitlines() if l.startswith("| ") and "m." in l]
        self.assertEqual(len(lines), 4)
        self.assertIn("| 1 | m.flip |", lines[0])
        self.assertIn("| 2 | m.reg |", lines[1])
        self.assertIn("50.00%", lines[0])
        self.assertIn("newly_regressed", lines[1])

    def test_markdown_escapes_pipes_in_names(self):
        md = to_markdown(classify_runs([suite(ok("a|b"))]))
        self.assertIn("m.a\\|b", md)


if __name__ == "__main__":
    unittest.main()
