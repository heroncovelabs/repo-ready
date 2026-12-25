import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d25o2_007 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    SKIPPED_ONLY,
    STABLE_FAIL,
    STABLE_PASS,
    CaseOutcome,
    JUnitParseError,
    aggregate_runs,
    parse_junit_xml,
    render_json,
    render_markdown,
)


def report(**cases: str) -> str:
    """Build a JUnit report; each keyword maps a test name to p/f/e/s."""
    children = {"p": "", "f": "<failure message='boom'/>", "e": "<error/>", "s": "<skipped/>"}
    body = "".join(
        f'<testcase classname="pkg.mod" name="{name}" time="1.5">{children[kind]}</testcase>'
        for name, kind in cases.items()
    )
    return f'<?xml version="1.0"?><testsuites><testsuite name="s">{body}</testsuite></testsuites>'


def stats_by_id(*reports: str) -> dict:
    return {item.test_id: item for item in aggregate_runs([parse_junit_xml(r) for r in reports])}


class TestParse(unittest.TestCase):
    def test_outcomes_and_ids(self) -> None:
        results = parse_junit_xml(report(a="p", b="f", c="e", d="s"))
        self.assertEqual(
            [(r.test_id, r.outcome) for r in results],
            [
                ("pkg.mod::a", PASSED),
                ("pkg.mod::b", FAILED),
                ("pkg.mod::c", FAILED),
                ("pkg.mod::d", SKIPPED),
            ],
        )
        self.assertEqual(results[0].duration, 1.5)

    def test_bare_testsuite_root_and_bytes(self) -> None:
        xml = b'<testsuite><testcase name="only"/></testsuite>'
        self.assertEqual(parse_junit_xml(xml), [CaseOutcome("only", PASSED, 0.0)])

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), [])
        self.assertEqual(parse_junit_xml('<testsuite name="s" tests="0"></testsuite>'), [])

    def test_duplicate_cases_merge_failure_wins(self) -> None:
        xml = (
            '<testsuite><testcase name="t" time="1"/>'
            '<testcase name="t" time="2"><failure/></testcase></testsuite>'
        )
        self.assertEqual(parse_junit_xml(xml), [CaseOutcome("t", FAILED, 3.0)])

    def test_rejects_entity_declaration(self) -> None:
        xml = (
            '<?xml version="1.0"?><!DOCTYPE x [<!ENTITY lol "lol">]>'
            '<testsuites><testsuite name="&lol;"/></testsuites>'
        )
        with self.assertRaises(JUnitParseError):
            parse_junit_xml(xml)

    def test_rejects_doctype_case_insensitive(self) -> None:
        with self.assertRaises(JUnitParseError):
            parse_junit_xml(b'<!doctype testsuites SYSTEM "file:///etc/passwd"><testsuites/>')

    def test_rejects_malformed_and_foreign_xml(self) -> None:
        bad_time = '<testsuite><testcase name="t" time="x"/></testsuite>'
        for xml in ("<testsuites>", "<html/>", bad_time):
            with self.subTest(xml=xml), self.assertRaises(JUnitParseError):
                parse_junit_xml(xml)


class TestClassification(unittest.TestCase):
    def test_multi_run_transitions(self) -> None:
        stats = stats_by_id(
            report(steady="p", broken="f", regressed="p", flaky="p", fixed="f"),
            report(steady="p", broken="f", regressed="p", flaky="f", fixed="p"),
            report(steady="p", broken="f", regressed="f", flaky="p", fixed="p"),
        )
        self.assertEqual(stats["pkg.mod::steady"].status, STABLE_PASS)
        self.assertEqual(stats["pkg.mod::broken"].status, STABLE_FAIL)
        self.assertEqual(stats["pkg.mod::regressed"].status, NEWLY_REGRESSED)
        self.assertEqual(stats["pkg.mod::flaky"].status, FLAKY)
        self.assertEqual(stats["pkg.mod::fixed"].status, FLAKY)
        self.assertEqual(stats["pkg.mod::flaky"].flips, 2)
        self.assertEqual(stats["pkg.mod::flaky"].pass_rate, Fraction(2, 3))
        self.assertEqual(stats["pkg.mod::regressed"].outcomes, (PASSED, PASSED, FAILED))

    def test_skipped_runs_are_ignored_for_classification(self) -> None:
        stats = stats_by_id(
            report(t="p", never="s"),
            report(t="s", never="s"),
            report(t="f", never="s"),
        )
        regressed = stats["pkg.mod::t"]
        self.assertEqual(regressed.status, NEWLY_REGRESSED)
        self.assertEqual((regressed.passed, regressed.failed, regressed.skipped), (1, 1, 1))
        self.assertEqual(regressed.pass_rate, Fraction(1, 2))
        never = stats["pkg.mod::never"]
        self.assertEqual(never.status, SKIPPED_ONLY)
        self.assertIsNone(never.pass_rate)
        self.assertEqual(never.duration_p95, 0.0)

    def test_duration_p95_nearest_rank(self) -> None:
        runs = [[CaseOutcome("t", PASSED, float(i))] for i in range(1, 21)]
        self.assertEqual(aggregate_runs(runs)[0].duration_p95, 19.0)
        self.assertEqual(aggregate_runs([[CaseOutcome("t", PASSED, 2.5)]])[0].duration_p95, 2.5)

    def test_empty_runs(self) -> None:
        self.assertEqual(aggregate_runs([]), [])
        self.assertEqual(aggregate_runs([parse_junit_xml("<testsuites/>")]), [])


class TestRendering(unittest.TestCase):
    def setUp(self) -> None:
        self.stats = aggregate_runs(
            [
                parse_junit_xml(report(z_ok="p", b_flaky="p", a_flaky="f", broken="f")),
                parse_junit_xml(report(z_ok="p", b_flaky="f", a_flaky="p", broken="f")),
                parse_junit_xml(report(z_ok="p", b_flaky="p", a_flaky="p", broken="f")),
            ]
        )

    def test_ranking_by_flips_then_failures_then_id(self) -> None:
        self.assertEqual(
            [item.test_id for item in self.stats],
            ["pkg.mod::b_flaky", "pkg.mod::a_flaky", "pkg.mod::broken", "pkg.mod::z_ok"],
        )

    def test_json_is_deterministic_and_sorted(self) -> None:
        text = render_json(self.stats)
        self.assertEqual(text, render_json(list(reversed(self.stats))))
        payload = json.loads(text)
        self.assertEqual(payload["summary"][FLAKY], 2)
        self.assertEqual(payload["summary"][STABLE_FAIL], 1)
        first = payload["tests"][0]
        self.assertEqual(first["rank"], 1)
        self.assertEqual(first["test_id"], "pkg.mod::b_flaky")
        self.assertEqual(first["pass_rate"], "2/3")
        self.assertEqual(first["outcomes"], [PASSED, FAILED, PASSED])
        self.assertEqual(list(first), sorted(first))

    def test_markdown_table(self) -> None:
        lines = render_markdown(self.stats).splitlines()
        self.assertTrue(lines[0].startswith("| Rank | Test | Status | Pass rate |"))
        self.assertEqual(
            lines[2], "| 1 | `pkg.mod::b_flaky` | flaky | 2/3 | 2 | 1 | 0 | 2 | 1.500 |"
        )
        self.assertEqual(len(lines), 6)

    def test_markdown_empty(self) -> None:
        self.assertIn("_No tests found._", render_markdown([]))
        self.assertEqual(json.loads(render_json([]))["tests"], [])


if __name__ == "__main__":
    unittest.main()
