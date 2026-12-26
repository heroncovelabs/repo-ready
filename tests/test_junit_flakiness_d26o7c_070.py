import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d26o7c_070 import (
    FLAKY,
    NEWLY_REGRESSED,
    STABLE_FAIL,
    STABLE_PASS,
    analyze_runs,
)


def run(*cases: str) -> str:
    """Build one JUnit run from ``name:status[:time]`` specs.

    status is p (passed), f (failed) or s (skipped).
    """
    parts = []
    for spec in cases:
        bits = spec.split(":")
        name, status = bits[0], bits[1]
        attrs = f'classname="C" name="{name}"'
        if len(bits) > 2:
            attrs += f' time="{bits[2]}"'
        if status == "p":
            parts.append(f"<testcase {attrs}/>")
        elif status == "f":
            parts.append(f"<testcase {attrs}><failure/></testcase>")
        else:
            parts.append(f"<testcase {attrs}><skipped/></testcase>")
    return "<testsuite>" + "".join(parts) + "</testsuite>"


class TestClassification(unittest.TestCase):
    def test_stable_pass_and_stable_fail(self) -> None:
        report = analyze_runs([run("a:p", "b:f"), run("a:p", "b:f")])
        by_id = {t.identifier: t for t in report.tests}
        self.assertEqual(by_id["C.a"].classification, STABLE_PASS)
        self.assertEqual(by_id["C.b"].classification, STABLE_FAIL)
        self.assertEqual(by_id["C.a"].pass_rate, Fraction(1, 1))
        self.assertEqual(by_id["C.b"].pass_rate, Fraction(0, 1))
        self.assertEqual(by_id["C.a"].flakiness, Fraction(0, 1))

    def test_newly_regressed_single_pass_to_fail_transition(self) -> None:
        runs = [run("a:p"), run("a:p"), run("a:f"), run("a:f")]
        test = analyze_runs(runs).tests[0]
        self.assertEqual(test.classification, NEWLY_REGRESSED)
        self.assertEqual((test.executed, test.passed, test.failed), (4, 2, 2))
        self.assertEqual(test.pass_rate, Fraction(1, 2))
        self.assertEqual(test.flakiness, Fraction(1, 3))

    def test_fail_then_pass_is_flaky_not_regressed(self) -> None:
        test = analyze_runs([run("a:f"), run("a:p")]).tests[0]
        self.assertEqual(test.classification, FLAKY)
        self.assertEqual(test.flakiness, Fraction(1, 1))

    def test_alternating_runs_are_flaky_with_exact_rates(self) -> None:
        runs = [run("a:p"), run("a:f"), run("a:p"), run("a:p")]
        test = analyze_runs(runs).tests[0]
        self.assertEqual(test.classification, FLAKY)
        self.assertEqual(test.pass_rate, Fraction(3, 4))
        self.assertEqual(test.flakiness, Fraction(2, 3))

    def test_two_regressions_are_flaky(self) -> None:
        runs = [run("a:p"), run("a:f"), run("a:p"), run("a:f")]
        self.assertEqual(analyze_runs(runs).tests[0].classification, FLAKY)

    def test_single_run_has_zero_flakiness(self) -> None:
        test = analyze_runs([run("a:f")]).tests[0]
        self.assertEqual(test.classification, STABLE_FAIL)
        self.assertEqual(test.flakiness, Fraction(0, 1))
        self.assertEqual(test.runs, 1)


class TestSkippedAndMissing(unittest.TestCase):
    def test_skipped_runs_are_not_executed(self) -> None:
        runs = [run("a:p"), run("a:s"), run("a:f")]
        test = analyze_runs(runs).tests[0]
        self.assertEqual((test.runs, test.executed, test.skipped), (3, 2, 1))
        self.assertEqual(test.classification, NEWLY_REGRESSED)
        self.assertEqual(test.pass_rate, Fraction(1, 2))

    def test_skip_does_not_break_transition_count(self) -> None:
        runs = [run("a:p"), run("a:s"), run("a:p")]
        test = analyze_runs(runs).tests[0]
        self.assertEqual(test.classification, STABLE_PASS)
        self.assertEqual(test.flakiness, Fraction(0, 1))

    def test_only_skipped_test_is_omitted(self) -> None:
        report = analyze_runs([run("a:s", "b:p"), run("a:s", "b:p")])
        self.assertEqual([t.identifier for t in report.tests], ["C.b"])

    def test_test_missing_from_some_runs_counts_only_seen_runs(self) -> None:
        report = analyze_runs([run("a:f"), run("b:p"), run("a:f")])
        by_id = {t.identifier: t for t in report.tests}
        self.assertEqual(by_id["C.a"].runs, 3)
        self.assertEqual(by_id["C.a"].executed, 2)
        self.assertEqual(by_id["C.a"].classification, STABLE_FAIL)
        self.assertEqual(by_id["C.b"].executed, 1)


class TestDurations(unittest.TestCase):
    def test_nearest_rank_p95(self) -> None:
        runs = [run(f"a:p:{i}") for i in range(1, 21)]
        test = analyze_runs(runs).tests[0]
        self.assertEqual(test.identifier, "C.a")
        self.assertEqual(test.duration_p95, 19.0)

    def test_p95_uses_all_executed_durations(self) -> None:
        runs = [run("a:p:1.0"), run("a:f:4.0"), run("a:p:2.5"), run("a:s:99")]
        test = analyze_runs(runs).tests[0]
        self.assertEqual(test.duration_p95, 4.0)

    def test_missing_or_bad_time_counts_as_zero(self) -> None:
        xml = '<testsuite><testcase classname="C" name="a"/><testcase classname="C" name="a" time="x"/></testsuite>'
        self.assertEqual(analyze_runs([xml]).tests[0].duration_p95, 0.0)


class TestRanking(unittest.TestCase):
    def test_ranked_by_flakiness_then_failures_then_name(self) -> None:
        runs = [
            run("steady:f", "flip:p", "bad:f", "zed:f"),
            run("steady:f", "flip:f", "bad:f", "zed:p"),
        ]
        report = analyze_runs(runs)
        order = [t.identifier for t in report.tests]
        self.assertEqual(order, ["C.flip", "C.zed", "C.bad", "C.steady"])

    def test_by_classification_filters(self) -> None:
        report = analyze_runs([run("a:p", "b:f"), run("a:f", "b:f")])
        self.assertEqual(
            [t.identifier for t in report.by_classification(NEWLY_REGRESSED)],
            ["C.a"],
        )
        with self.assertRaises(ValueError):
            report.by_classification("bogus")


class TestRendering(unittest.TestCase):
    def setUp(self) -> None:
        self.report = analyze_runs(
            [run("a:p:0.5", "b:f:2"), run("a:f:0.5", "b:f:2")]
        )

    def test_json_is_sorted_and_exact(self) -> None:
        text = self.report.to_json()
        self.assertEqual(text, self.report.to_json())
        data = json.loads(text)
        self.assertEqual(data["run_count"], 2)
        first = data["tests"][0]
        self.assertEqual(first["identifier"], "C.a")
        self.assertEqual(first["classification"], NEWLY_REGRESSED)
        self.assertEqual(first["pass_rate"], "1/2")
        self.assertEqual(first["flakiness"], "1/1")
        self.assertEqual(first["duration_p95"], 0.5)
        self.assertEqual(list(first), sorted(first))

    def test_markdown_table_rows_in_rank_order(self) -> None:
        lines = self.report.to_markdown().splitlines()
        self.assertEqual(lines[0], "# Flaky test triage (2 runs)")
        self.assertTrue(lines[4].startswith("| 1 | C.a | newly_regressed | 2 | 1 | 1 |"))
        self.assertTrue(lines[5].startswith("| 2 | C.b | stable_fail | 2 | 0 | 2 |"))


class TestEmptyAndInvalid(unittest.TestCase):
    def test_empty_suites_produce_no_tests(self) -> None:
        report = analyze_runs(["<testsuites/>", "   ", "<testsuite/>"])
        self.assertEqual(report.run_count, 3)
        self.assertEqual(report.tests, ())
        self.assertIn('"tests": []', report.to_json())

    def test_no_runs_raises(self) -> None:
        with self.assertRaises(ValueError):
            analyze_runs([])

    def test_non_sequence_and_non_string_runs_raise_type_error(self) -> None:
        with self.assertRaises(TypeError):
            analyze_runs("<testsuite/>")
        with self.assertRaises(TypeError):
            analyze_runs([b"<testsuite/>"])
        with self.assertRaises(TypeError):
            analyze_runs(None)  # type: ignore[arg-type]

    def test_doctype_entity_payload_fails_closed(self) -> None:
        bad = (
            '<!DOCTYPE t [<!ENTITY x "y">]>'
            '<testsuite><testcase name="&x;"/></testsuite>'
        )
        with self.assertRaisesRegex(ValueError, "DOCTYPE"):
            analyze_runs([run("a:p"), bad])

    def test_malformed_run_raises(self) -> None:
        with self.assertRaises(ValueError):
            analyze_runs(["<testsuite>"])


if __name__ == "__main__":
    unittest.main()
