import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d25o6b_082 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    JUnitParseError,
    CaseOutcome,
    analyze_junit_runs,
    classify_runs,
    parse_junit_xml,
    render_json,
    render_markdown,
)


def case(name: str, status: str = PASSED, time: float = 0.1, classname: str = "pkg.Mod") -> str:
    body = {
        PASSED: "",
        FAILED: "<failure message='boom'>trace</failure>",
        "error": "<error message='crash'/>",
        SKIPPED: "<skipped/>",
    }[status]
    return f'<testcase classname="{classname}" name="{name}" time="{time}">{body}</testcase>'


def junit(*cases: str) -> str:
    return f'<?xml version="1.0"?><testsuites><testsuite name="s">{"".join(cases)}</testsuite></testsuites>'


def by_id(reports):
    return {report.test_id: report for report in reports}


class TestParse(unittest.TestCase):
    def test_statuses_and_durations(self) -> None:
        outcomes = parse_junit_xml(
            junit(
                case("ok", time=1.5),
                case("bad", FAILED),
                case("crash", "error"),
                case("skip", SKIPPED),
                case("bare", classname=""),
            )
        )
        self.assertEqual(outcomes["pkg.Mod::ok"], CaseOutcome(PASSED, 1.5))
        self.assertEqual(outcomes["pkg.Mod::bad"].status, FAILED)
        self.assertEqual(outcomes["pkg.Mod::crash"].status, FAILED)
        self.assertEqual(outcomes["pkg.Mod::skip"].status, SKIPPED)
        self.assertIn("bare", outcomes)

    def test_single_testsuite_root_and_bytes(self) -> None:
        document = f'<testsuite name="s">{case("ok")}</testsuite>'.encode()
        self.assertEqual(list(parse_junit_xml(document)), ["pkg.Mod::ok"])

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), {})
        self.assertEqual(parse_junit_xml('<testsuite name="s" tests="0"></testsuite>'), {})

    def test_duplicate_case_keeps_worst_status(self) -> None:
        outcomes = parse_junit_xml(junit(case("t", FAILED), case("t", PASSED)))
        self.assertEqual(outcomes["pkg.Mod::t"].status, FAILED)

    def test_rejects_entity_payloads(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE lolz [<!ENTITY lol "lol">]>'
            "<testsuites><testsuite>&lol;</testsuite></testsuites>",
            '<!DOCTYPE testsuites SYSTEM "file:///etc/passwd"><testsuites/>',
            '<!ENTITY x "y"><testsuites/>',
            b'<!doctype testsuites><testsuites/>',
        ]
        for payload in payloads:
            with self.subTest(payload=payload), self.assertRaises(JUnitParseError):
                parse_junit_xml(payload)

    def test_rejects_malformed_documents(self) -> None:
        for payload in (
            "<testsuites>",
            "<report/>",
            junit('<testcase classname="c" time="1"/>'),
            junit(case("t", time="abc")),
            junit(case("t", time=-1)),
            b"\xff\xfe<testsuites/>",
        ):
            with self.subTest(payload=payload), self.assertRaises(JUnitParseError):
                parse_junit_xml(payload)


class TestClassify(unittest.TestCase):
    def test_multi_run_transitions(self) -> None:
        runs = [
            junit(case("steady"), case("broken", FAILED), case("regress"), case("flip"), case("fixed", FAILED)),
            junit(case("steady"), case("broken", FAILED), case("regress"), case("flip", FAILED), case("fixed")),
            junit(case("steady"), case("broken", FAILED), case("regress", FAILED), case("flip"), case("fixed")),
        ]
        reports = by_id(analyze_junit_runs(runs))
        self.assertEqual(reports["pkg.Mod::steady"].classification, STABLE_PASS)
        self.assertEqual(reports["pkg.Mod::broken"].classification, STABLE_FAIL)
        self.assertEqual(reports["pkg.Mod::regress"].classification, NEWLY_REGRESSED)
        self.assertEqual(reports["pkg.Mod::flip"].classification, FLAKY)
        self.assertEqual(reports["pkg.Mod::fixed"].classification, FLAKY)
        self.assertEqual(reports["pkg.Mod::flip"].flips, 2)
        self.assertEqual(reports["pkg.Mod::flip"].pass_rate, Fraction(2, 3))
        self.assertEqual(reports["pkg.Mod::regress"].pass_rate, Fraction(2, 3))

    def test_regression_across_several_failing_runs(self) -> None:
        runs = [junit(case("t")), junit(case("t")), junit(case("t", FAILED)), junit(case("t", FAILED))]
        report = analyze_junit_runs(runs)[0]
        self.assertEqual(report.classification, NEWLY_REGRESSED)
        self.assertEqual(report.pass_rate, Fraction(1, 2))

    def test_skipped_runs_are_not_executions(self) -> None:
        runs = [
            junit(case("t"), case("ghost", SKIPPED)),
            junit(case("t", SKIPPED), case("ghost", SKIPPED)),
            junit(case("t", FAILED)),
        ]
        reports = by_id(analyze_junit_runs(runs))
        self.assertNotIn("pkg.Mod::ghost", reports)
        report = reports["pkg.Mod::t"]
        self.assertEqual(report.classification, NEWLY_REGRESSED)
        self.assertEqual((report.passed, report.failed, report.skipped), (1, 1, 1))
        self.assertEqual(report.pass_rate, Fraction(1, 2))

    def test_empty_runs(self) -> None:
        self.assertEqual(classify_runs([]), [])
        self.assertEqual(analyze_junit_runs(["<testsuites/>", "<testsuites/>"]), [])

    def test_duration_p95_nearest_rank(self) -> None:
        runs = [junit(case("t", time=float(seconds))) for seconds in range(20, 0, -1)]
        self.assertEqual(analyze_junit_runs(runs)[0].duration_p95, 19.0)
        single = analyze_junit_runs([junit(case("t", time=2.5))])[0]
        self.assertEqual(single.duration_p95, 2.5)

    def test_ranking_by_flip_rate_then_failures(self) -> None:
        runs = [
            junit(case("a"), case("b", FAILED), case("c"), case("d"), case("e")),
            junit(case("a"), case("b", FAILED), case("c", FAILED), case("d", FAILED), case("e")),
            junit(case("a"), case("b", FAILED), case("c"), case("d", FAILED), case("e")),
        ]
        ranked = [report.test_id.split("::")[1] for report in analyze_junit_runs(runs)]
        self.assertEqual(ranked, ["c", "d", "b", "a", "e"])


class TestRender(unittest.TestCase):
    RUNS = [
        junit(case("flip|pipe"), case("ok", time=0.25)),
        junit(case("flip|pipe", FAILED), case("ok", time=0.5)),
        junit(case("flip|pipe"), case("ok", time=0.75)),
    ]

    def test_json_is_deterministic_and_sorted(self) -> None:
        reports = analyze_junit_runs(self.RUNS)
        rendered = render_json(reports)
        self.assertEqual(rendered, render_json(list(reversed(reports))))
        payload = json.loads(rendered)
        self.assertEqual(payload["summary"], {FLAKY: 1, NEWLY_REGRESSED: 0, STABLE_FAIL: 0, STABLE_PASS: 1})
        first = payload["tests"][0]
        self.assertEqual(first["test_id"], "pkg.Mod::flip|pipe")
        self.assertEqual(first["pass_rate_exact"], "2/3")
        self.assertEqual(first["pass_rate"], 0.6667)
        self.assertEqual(list(first), sorted(first))
        self.assertEqual(payload["tests"][1]["duration_p95"], 0.75)

    def test_markdown_table(self) -> None:
        markdown = render_markdown(analyze_junit_runs(self.RUNS))
        rows = [line for line in markdown.splitlines() if line.startswith("| ")]
        self.assertTrue(rows[0].startswith("| Rank | Test |"))
        self.assertEqual(rows[2], "| 1 | `pkg.Mod::flip\\|pipe` | flaky | 2/3 (66.7%) | 1 | 2 | 0.100 |")
        self.assertEqual(rows[3], "| 2 | `pkg.Mod::ok` | stable_pass | 3/3 (100.0%) | 0 | 0 | 0.750 |")

    def test_markdown_empty(self) -> None:
        self.assertIn("No executed tests found", render_markdown([]))


if __name__ == "__main__":
    unittest.main()
