import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d27o9a_119 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    UnsafeJUnitXMLError,
    analyze_runs,
    parse_junit_xml,
    render_json,
    render_markdown,
)

OUTCOME_XML = {
    "P": '<testcase classname="pkg.T" name="{name}" time="{time}"/>',
    "F": '<testcase classname="pkg.T" name="{name}" time="{time}"><failure message="x"/></testcase>',
    "E": '<testcase classname="pkg.T" name="{name}" time="{time}"><error message="x"/></testcase>',
    "S": '<testcase classname="pkg.T" name="{name}" time="{time}"><skipped/></testcase>',
}


def junit(cases: dict[str, str], time: str = "1.0") -> str:
    body = "".join(OUTCOME_XML[code].format(name=name, time=time) for name, code in cases.items())
    return f'<testsuites><testsuite name="s">{body}</testsuite></testsuites>'


def runs_for(histories: dict[str, str]) -> list[str]:
    """Build one report per run from per-test outcome strings such as "PPF"."""
    run_count = max(len(history) for history in histories.values())
    return [
        junit({name: history[i] for name, history in histories.items() if i < len(history)})
        for i in range(run_count)
    ]


def by_id(report):
    return {summary.test_id: summary for summary in report.tests}


class TestParse(unittest.TestCase):
    def test_outcomes_and_ids(self) -> None:
        xml = junit({"a": "P", "b": "F", "c": "E", "d": "S"}, time="0.5")
        outcomes = {o.test_id: o for o in parse_junit_xml(xml)}
        self.assertEqual(outcomes["pkg.T::a"].outcome, PASSED)
        self.assertEqual(outcomes["pkg.T::b"].outcome, FAILED)
        self.assertEqual(outcomes["pkg.T::c"].outcome, FAILED)
        self.assertEqual(outcomes["pkg.T::d"].outcome, SKIPPED)
        self.assertEqual(outcomes["pkg.T::a"].duration, 0.5)

    def test_single_testsuite_root_and_missing_classname(self) -> None:
        outcomes = parse_junit_xml(b'<testsuite><testcase name="t" time="bad"/></testsuite>')
        self.assertEqual([(o.test_id, o.outcome, o.duration) for o in outcomes], [("t", PASSED, 0.0)])

    def test_duplicate_case_keeps_worst_outcome(self) -> None:
        xml = (
            "<testsuite>"
            '<testcase name="t" time="1"/>'
            '<testcase name="t" time="2"><failure/></testcase>'
            "</testsuite>"
        )
        (outcome,) = parse_junit_xml(xml)
        self.assertEqual((outcome.outcome, outcome.duration), (FAILED, 3.0))

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), [])
        self.assertEqual(parse_junit_xml('<testsuites><testsuite name="s"/></testsuites>'), [])

    def test_rejects_entity_payloads(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE lolz [<!ENTITY lol "lol">]>'
            "<testsuites>&lol;</testsuites>",
            '<!doctype testsuites SYSTEM "file:///etc/passwd"><testsuites/>',
            '<!ENTITY x "y"><testsuites/>',
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaises(UnsafeJUnitXMLError):
                    parse_junit_xml(payload)
                with self.assertRaises(UnsafeJUnitXMLError):
                    analyze_runs([junit({"a": "P"}), payload])

    def test_rejects_malformed_and_foreign_roots(self) -> None:
        with self.assertRaises(ValueError):
            parse_junit_xml("<testsuites>")
        with self.assertRaises(ValueError):
            parse_junit_xml("<html/>")


class TestClassification(unittest.TestCase):
    def test_multi_run_transitions(self) -> None:
        report = analyze_runs(
            runs_for({"pass": "PPPP", "fail": "FFFF", "regress": "PPFF", "flip": "PFPF", "fixed": "FFPP"})
        )
        tests = by_id(report)
        self.assertEqual(report.run_count, 4)
        self.assertEqual(tests["pkg.T::pass"].status, STABLE_PASS)
        self.assertEqual(tests["pkg.T::fail"].status, STABLE_FAIL)
        self.assertEqual(tests["pkg.T::regress"].status, NEWLY_REGRESSED)
        self.assertEqual(tests["pkg.T::flip"].status, FLAKY)
        self.assertEqual(tests["pkg.T::fixed"].status, FLAKY)
        self.assertEqual(tests["pkg.T::flip"].transitions, 3)
        self.assertEqual(tests["pkg.T::regress"].pass_rate, Fraction(1, 2))

    def test_regression_after_flake_is_flaky(self) -> None:
        tests = by_id(analyze_runs(runs_for({"t": "PFPFF"})))
        self.assertEqual(tests["pkg.T::t"].status, FLAKY)
        self.assertEqual(tests["pkg.T::t"].pass_rate, Fraction(2, 5))

    def test_skipped_runs_are_ignored(self) -> None:
        tests = by_id(analyze_runs(runs_for({"t": "PSF", "u": "PSP", "only": "SSS"})))
        self.assertEqual(tests["pkg.T::t"].status, NEWLY_REGRESSED)
        self.assertEqual(tests["pkg.T::t"].skipped, 1)
        self.assertEqual(tests["pkg.T::u"].status, STABLE_PASS)
        self.assertEqual(tests["pkg.T::u"].pass_rate, Fraction(1))
        self.assertNotIn("pkg.T::only", tests)
        report = analyze_runs(runs_for({"only": "SS"}))
        self.assertEqual((report.tests, report.skipped_only), ((), ("pkg.T::only",)))

    def test_duration_p95_nearest_rank(self) -> None:
        runs = [
            f'<testsuite><testcase name="t" time="{seconds}"/></testsuite>' for seconds in range(1, 21)
        ]
        self.assertEqual(analyze_runs(runs).tests[0].duration_p95, 19.0)
        self.assertEqual(analyze_runs(runs[:3]).tests[0].duration_p95, 3.0)

    def test_empty_inputs(self) -> None:
        for runs in ([], ["<testsuites/>", '<testsuite name="s"></testsuite>']):
            with self.subTest(runs=runs):
                report = analyze_runs(runs)
                self.assertEqual((report.tests, report.skipped_only), ((), ()))


class TestRendering(unittest.TestCase):
    def setUp(self) -> None:
        self.runs = runs_for({"b": "FFF", "a": "FFF", "flip": "PFP", "ok": "PPP", "reg": "PPF"})

    def test_ranking_by_flakiness_then_failures(self) -> None:
        order = [s.test_id for s in analyze_runs(self.runs).tests]
        self.assertEqual(
            order, ["pkg.T::flip", "pkg.T::reg", "pkg.T::a", "pkg.T::b", "pkg.T::ok"]
        )

    def test_json_is_deterministic_and_sorted(self) -> None:
        first = render_json(analyze_runs(self.runs))
        second = render_json(analyze_runs(self.runs))
        self.assertEqual(first, second)
        data = json.loads(first)
        self.assertEqual(list(data), sorted(data))
        self.assertEqual(data["tests"][0]["test_id"], "pkg.T::flip")
        self.assertEqual(data["tests"][0]["pass_rate"], "2/3")
        self.assertEqual(data["tests"][0]["status"], FLAKY)

    def test_markdown_table(self) -> None:
        markdown = render_markdown(analyze_runs(self.runs))
        rows = [line for line in markdown.splitlines() if line.startswith("| ")]
        self.assertTrue(rows[0].startswith("| Rank | Test | Status"))
        self.assertEqual(
            rows[2], "| 1 | pkg.T::flip | flaky | 66.67% | 2 | 1 | 0 | 2 | 1.000 |"
        )
        self.assertEqual(len(rows), 7)

    def test_markdown_empty_and_skipped_only(self) -> None:
        markdown = render_markdown(analyze_runs(runs_for({"x|y": "S"})))
        self.assertIn("_no executed tests_", markdown)
        self.assertIn("- pkg.T::x\\|y", markdown)


if __name__ == "__main__":
    unittest.main()
