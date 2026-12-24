import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d24a6_188 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    CaseResult,
    JUnitXMLError,
    aggregate_runs,
    parse_junit_xml,
    render_json,
    render_markdown,
)


def junit(*cases: str) -> str:
    body = "\n".join(cases)
    return f'<?xml version="1.0"?>\n<testsuites><testsuite name="unit">{body}</testsuite></testsuites>'


def passing(name: str, time: str = "0.1") -> str:
    return f'<testcase classname="pkg" name="{name}" time="{time}"/>'


def failing(name: str, time: str = "0.1") -> str:
    return f'<testcase classname="pkg" name="{name}" time="{time}"><failure message="x"/></testcase>'


def skipped(name: str) -> str:
    return f'<testcase classname="pkg" name="{name}"><skipped/></testcase>'


class ParseTest(unittest.TestCase):
    def test_parses_outcomes_and_durations(self) -> None:
        xml = junit(
            passing("a", "0.5"),
            failing("b"),
            '<testcase name="c"><error type="E"/></testcase>',
            skipped("d"),
        )
        self.assertEqual(
            parse_junit_xml(xml),
            [
                CaseResult("c", FAILED, 0.0),
                CaseResult("pkg::a", PASSED, 0.5),
                CaseResult("pkg::b", FAILED, 0.1),
                CaseResult("pkg::d", SKIPPED, 0.0),
            ],
        )

    def test_single_testsuite_root(self) -> None:
        xml = f'<testsuite name="s">{passing("a")}</testsuite>'
        self.assertEqual(parse_junit_xml(xml), [CaseResult("pkg::a", PASSED, 0.1)])

    def test_retried_case_keeps_worst_outcome(self) -> None:
        xml = junit(passing("a", "0.2"), failing("a", "0.4"))
        self.assertEqual(parse_junit_xml(xml), [CaseResult("pkg::a", FAILED, 0.4)])

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), [])
        self.assertEqual(parse_junit_xml(junit()), [])

    def test_rejects_entity_payloads(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE t [<!ENTITY x "boom">]><testsuites>&x;</testsuites>',
            '<!doctype testsuites SYSTEM "file:///etc/passwd"><testsuites/>',
            '<testsuites><!ENTITY x "y"></testsuites>',
        ]
        for payload in payloads:
            with self.subTest(payload=payload), self.assertRaises(JUnitXMLError):
                parse_junit_xml(payload)

    def test_rejects_malformed_input(self) -> None:
        for payload in ["<testsuites>", "<html/>", junit('<testcase name="a" time="nan"/>')]:
            with self.subTest(payload=payload), self.assertRaises(JUnitXMLError):
                parse_junit_xml(payload)


class AggregateTest(unittest.TestCase):
    def setUp(self) -> None:
        runs = [
            junit(passing("stable", "1"), failing("broken"), passing("flaky"), passing("regress"), skipped("off")),
            junit(passing("stable", "2"), failing("broken"), failing("flaky"), passing("regress"), skipped("off")),
            junit(passing("stable", "3"), failing("broken"), passing("flaky"), failing("regress"), skipped("off")),
            junit(passing("stable", "4"), failing("broken"), skipped("flaky"), failing("regress")),
        ]
        self.report = aggregate_runs(runs)
        self.by_id = {t.test_id: t for t in self.report.tests}

    def test_multi_run_transitions(self) -> None:
        self.assertEqual(self.by_id["pkg::stable"].classification, STABLE_PASS)
        self.assertEqual(self.by_id["pkg::broken"].classification, STABLE_FAIL)
        self.assertEqual(self.by_id["pkg::flaky"].classification, FLAKY)
        self.assertEqual(self.by_id["pkg::regress"].classification, NEWLY_REGRESSED)
        self.assertEqual(self.by_id["pkg::flaky"].flips, 2)
        self.assertEqual(self.by_id["pkg::regress"].flips, 1)

    def test_recovered_test_is_flaky_not_regressed(self) -> None:
        report = aggregate_runs([junit(failing("a")), junit(passing("a"))])
        self.assertEqual(report.tests[0].classification, FLAKY)

    def test_exact_pass_rates_and_p95(self) -> None:
        self.assertEqual(self.by_id["pkg::regress"].pass_rate, Fraction(1, 2))
        self.assertEqual(self.by_id["pkg::stable"].pass_rate, Fraction(1))
        self.assertEqual(self.by_id["pkg::stable"].duration_p95, 4.0)
        many = aggregate_runs([junit(passing("a", str(i))) for i in range(1, 21)])
        self.assertEqual(many.tests[0].duration_p95, 19.0)

    def test_skipped_runs_excluded_from_rates(self) -> None:
        flaky = self.by_id["pkg::flaky"]
        self.assertEqual((flaky.executed, flaky.skips, flaky.runs_seen), (3, 1, 4))
        self.assertEqual(flaky.pass_rate, Fraction(2, 3))
        self.assertEqual(self.report.skipped_tests, ("pkg::off",))
        self.assertNotIn("pkg::off", self.by_id)

    def test_ranked_by_flips_then_failures(self) -> None:
        self.assertEqual(
            [t.test_id for t in self.report.tests],
            ["pkg::flaky", "pkg::regress", "pkg::broken", "pkg::stable"],
        )

    def test_empty_runs(self) -> None:
        report = aggregate_runs(["<testsuites/>", junit()])
        self.assertEqual((report.run_count, report.tests, report.skipped_tests), (2, (), ()))
        self.assertIn("_no executed tests_", render_markdown(report))


class RenderTest(unittest.TestCase):
    def test_json_is_deterministic_and_sorted(self) -> None:
        runs = [junit(passing("b"), failing("a")), junit(failing("b"), failing("a"))]
        first = render_json(aggregate_runs(runs))
        self.assertEqual(first, render_json(aggregate_runs(list(runs))))
        data = json.loads(first)
        self.assertEqual(first, json.dumps(data, indent=2, sort_keys=True) + "\n")
        self.assertEqual([t["test_id"] for t in data["tests"]], ["pkg::b", "pkg::a"])
        self.assertEqual(data["tests"][0]["pass_rate_exact"], "1/2")
        self.assertEqual(data["tests"][0]["classification"], NEWLY_REGRESSED)

    def test_markdown_table(self) -> None:
        report = aggregate_runs([junit(passing("a|b"), skipped("s")), junit(failing("a|b"))])
        markdown = render_markdown(report)
        self.assertIn("| 1 | `pkg::a\\|b` | newly_regressed | 1/2 (50.0%) | 1 | 1 | 0.100 |", markdown)
        self.assertIn("- `pkg::s`", markdown)


if __name__ == "__main__":
    unittest.main()
