import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_m23_d01 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    CaseResult,
    JUnitParseError,
    analyze_junit_runs,
    classify_runs,
    parse_junit_xml,
    render_json,
    render_markdown,
)


def junit(*cases: str) -> str:
    return "<testsuites><testsuite name='s'>" + "".join(cases) + "</testsuite></testsuites>"


def passed(name: str, time: str = "0.1") -> str:
    return f"<testcase classname='pkg.mod' name='{name}' time='{time}'/>"


def failed(name: str, time: str = "0.1") -> str:
    return f"<testcase classname='pkg.mod' name='{name}' time='{time}'><failure message='x'/></testcase>"


def skipped(name: str) -> str:
    return f"<testcase classname='pkg.mod' name='{name}' time='0'><skipped/></testcase>"


class TestParsing(unittest.TestCase):
    def test_outcomes_and_durations(self) -> None:
        document = junit(
            passed("ok", "1.5"),
            failed("bad"),
            "<testcase classname='pkg.mod' name='err'><error/></testcase>",
            skipped("skip"),
        )
        results = parse_junit_xml(document)
        self.assertEqual(results["pkg.mod::ok"], CaseResult(PASSED, 1.5))
        self.assertEqual(results["pkg.mod::bad"].outcome, FAILED)
        self.assertEqual(results["pkg.mod::err"], CaseResult(FAILED, 0.0))
        self.assertEqual(results["pkg.mod::skip"].outcome, SKIPPED)

    def test_single_testsuite_root_and_bytes(self) -> None:
        document = b"<?xml version='1.0' encoding='utf-8'?><testsuite><testcase name='t'/></testsuite>"
        self.assertEqual(parse_junit_xml(document), {"t": CaseResult(PASSED, 0.0)})

    def test_duplicate_case_keeps_worst_outcome(self) -> None:
        results = parse_junit_xml(junit(passed("dup"), failed("dup"), passed("dup")))
        self.assertEqual(results["pkg.mod::dup"].outcome, FAILED)

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), {})
        self.assertEqual(parse_junit_xml("<testsuites><testsuite name='e'/></testsuites>"), {})

    def test_rejects_entity_payloads(self) -> None:
        payloads = [
            "<?xml version='1.0'?><!DOCTYPE lolz [<!ENTITY lol 'lol'>]>"
            "<testsuites><testsuite name='&lol;'/></testsuites>",
            "<!DOCTYPE testsuites SYSTEM 'file:///etc/passwd'><testsuites/>",
            "<!doctype testsuites><testsuites/>",
            b"<!DOCTYPE t [<!ENTITY x SYSTEM 'file:///etc/hostname'>]><testsuites>&x;</testsuites>",
        ]
        for payload in payloads:
            with self.subTest(payload=payload), self.assertRaises(JUnitParseError):
                parse_junit_xml(payload)

    def test_rejects_malformed_documents(self) -> None:
        for payload in ["<testsuites>", "<report/>", junit("<testcase/>"), junit(passed("t", "fast"))]:
            with self.subTest(payload=payload), self.assertRaises(JUnitParseError):
                parse_junit_xml(payload)


class TestClassification(unittest.TestCase):
    def classify(self, *runs: str):
        return {stats.test_id: stats for stats in analyze_junit_runs(list(runs)).tests}

    def test_multi_run_transitions(self) -> None:
        stats = self.classify(
            junit(passed("steady"), failed("broken"), passed("regress"), failed("flip"), failed("fixed")),
            junit(passed("steady"), failed("broken"), passed("regress"), passed("flip"), failed("fixed")),
            junit(passed("steady"), failed("broken"), failed("regress"), failed("flip"), passed("fixed")),
        )
        self.assertEqual(stats["pkg.mod::steady"].classification, STABLE_PASS)
        self.assertEqual(stats["pkg.mod::broken"].classification, STABLE_FAIL)
        self.assertEqual(stats["pkg.mod::regress"].classification, NEWLY_REGRESSED)
        self.assertEqual(stats["pkg.mod::flip"].classification, FLAKY)
        self.assertEqual(stats["pkg.mod::fixed"].classification, FLAKY)
        self.assertEqual(stats["pkg.mod::flip"].flips, 2)
        self.assertEqual(stats["pkg.mod::regress"].pass_rate, Fraction(2, 3))
        self.assertEqual(stats["pkg.mod::broken"].pass_rate, Fraction(0))

    def test_regression_over_several_failing_runs(self) -> None:
        stats = self.classify(junit(passed("t")), junit(failed("t")), junit(failed("t")))
        self.assertEqual(stats["pkg.mod::t"].classification, NEWLY_REGRESSED)
        self.assertEqual(stats["pkg.mod::t"].pass_rate, Fraction(1, 3))

    def test_skips_are_excluded_from_executed_outcomes(self) -> None:
        report = analyze_junit_runs(
            [
                junit(passed("t", "1"), skipped("never")),
                junit(skipped("t"), skipped("never")),
                junit(passed("t", "3"), skipped("never")),
            ]
        )
        (stats,) = report.tests
        self.assertEqual(stats.classification, STABLE_PASS)
        self.assertEqual(stats.outcomes, (PASSED, SKIPPED, PASSED))
        self.assertEqual((stats.passes, stats.failures, stats.skips, stats.flips), (2, 0, 1, 0))
        self.assertEqual(stats.pass_rate, Fraction(1))
        self.assertEqual(stats.duration_p95_s, 3.0)
        self.assertEqual(report.skipped_only, ("pkg.mod::never",))

    def test_duration_p95_nearest_rank(self) -> None:
        runs = [{"t": CaseResult(PASSED, float(seconds))} for seconds in range(20, 0, -1)]
        self.assertEqual(classify_runs(runs).tests[0].duration_p95_s, 19.0)
        runs.append({"t": CaseResult(PASSED, 100.0)})
        self.assertEqual(classify_runs(runs).tests[0].duration_p95_s, 20.0)

    def test_tests_missing_from_a_run_use_remaining_runs(self) -> None:
        stats = self.classify(junit(passed("t")), junit(), junit(passed("t")))
        self.assertEqual(stats["pkg.mod::t"].outcomes, (PASSED, PASSED))

    def test_empty_runs(self) -> None:
        report = analyze_junit_runs(["<testsuites/>", "<testsuites><testsuite/></testsuites>"])
        self.assertEqual((report.run_count, report.tests, report.skipped_only), (2, (), ()))
        self.assertEqual(classify_runs([]).run_count, 0)


class TestRendering(unittest.TestCase):
    def setUp(self) -> None:
        self.runs = [
            junit(passed("a"), failed("b"), failed("c"), passed("d"), skipped("e")),
            junit(passed("a"), failed("b"), passed("c"), failed("d"), skipped("e")),
            junit(passed("a"), failed("b"), failed("c"), failed("d"), skipped("e")),
        ]

    def test_ranking_by_flips_then_failures(self) -> None:
        report = analyze_junit_runs(self.runs)
        self.assertEqual(
            [stats.test_id for stats in report.tests],
            ["pkg.mod::c", "pkg.mod::d", "pkg.mod::b", "pkg.mod::a"],
        )

    def test_json_is_sorted_and_deterministic(self) -> None:
        output = render_json(analyze_junit_runs(self.runs))
        self.assertEqual(output, render_json(analyze_junit_runs(list(self.runs))))
        data = json.loads(output)
        self.assertEqual(list(data), sorted(data))
        self.assertEqual(data["summary"], {"flaky": 1, "newly_regressed": 1, "stable_fail": 1, "stable_pass": 1})
        self.assertEqual(data["skipped_only"], ["pkg.mod::e"])
        top = data["tests"][0]
        self.assertEqual(list(top), sorted(top))
        self.assertEqual(top["pass_rate_fraction"], "1/3")
        self.assertEqual(top["classification"], FLAKY)

    def test_markdown_table(self) -> None:
        output = render_markdown(analyze_junit_runs(self.runs))
        lines = output.splitlines()
        self.assertEqual(lines[0], "# Flaky test triage (3 runs)")
        self.assertIn("| 1 | `pkg.mod::c` | flaky | 2 | 2 | 1/3 | 0.100 |", lines)
        self.assertIn("| 4 | `pkg.mod::a` | stable_pass | 0 | 0 | 3/3 | 0.100 |", lines)
        self.assertIn("- `pkg.mod::e`", lines)

    def test_markdown_empty_report_and_escaping(self) -> None:
        self.assertIn("No executed tests.", render_markdown(classify_runs([])))
        output = render_markdown(classify_runs([{"a|b": CaseResult(FAILED, 0.0)}]))
        self.assertIn("`a\\|b`", output)


if __name__ == "__main__":
    unittest.main()
