import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d26o7c_043 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    JUnitParseError,
    build_report,
    parse_junit_xml,
    percentile_nearest_rank,
    render_json,
    render_markdown,
)

PASS = "pass"
FAIL = "fail"
SKIP = "skip"


def junit(cases: dict[str, tuple[str, float]]) -> str:
    """Build a JUnit document from ``{name: (status, seconds)}``."""
    body = {
        PASS: "",
        FAIL: "<failure message='boom'/>",
        SKIP: "<skipped/>",
    }
    rows = "".join(
        f'<testcase classname="pkg.mod" name="{name}" time="{seconds}">{body[status]}</testcase>'
        for name, (status, seconds) in cases.items()
    )
    return f'<?xml version="1.0"?><testsuites><testsuite name="s">{rows}</testsuite></testsuites>'


def report_for(*runs: dict[str, tuple[str, float]]):
    return build_report([parse_junit_xml(junit(run)) for run in runs])


def by_id(report):
    return {t.test_id: t for t in report.tests}


class TestParsing(unittest.TestCase):
    def test_outcomes_and_durations(self) -> None:
        xml = """<testsuite name="s">
          <testcase classname="a.B" name="ok" time="0.5"/>
          <testcase classname="a.B" name="bad" time="1.25"><failure/></testcase>
          <testcase classname="a.B" name="err"><error type="X"/></testcase>
          <testcase name="skip"><skipped message="later"/></testcase>
        </testsuite>"""
        results = parse_junit_xml(xml)
        self.assertEqual(results["a.B::ok"].outcome, PASSED)
        self.assertEqual(results["a.B::ok"].duration, 0.5)
        self.assertEqual(results["a.B::bad"].outcome, FAILED)
        self.assertEqual(results["a.B::err"].outcome, FAILED)
        self.assertEqual(results["a.B::err"].duration, 0.0)
        self.assertEqual(results["skip"].outcome, SKIPPED)

    def test_bytes_input(self) -> None:
        results = parse_junit_xml(junit({"t": (PASS, 1)}).encode("utf-8"))
        self.assertEqual(list(results), ["pkg.mod::t"])

    def test_duplicate_case_keeps_worst_outcome(self) -> None:
        xml = """<testsuite>
          <testcase name="t" time="1"/>
          <testcase name="t" time="2"><failure/></testcase>
        </testsuite>"""
        result = parse_junit_xml(xml)["t"]
        self.assertEqual(result.outcome, FAILED)
        self.assertEqual(result.duration, 3.0)

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), {})
        self.assertEqual(parse_junit_xml('<testsuite name="s" tests="0"></testsuite>'), {})

    def test_rejects_entity_payloads(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE t [<!ENTITY a "aaaa">]><testsuites>&a;</testsuites>',
            '<!DOCTYPE t SYSTEM "file:///etc/passwd"><testsuites/>',
            '<!doctype t><testsuites/>',
            b'<!DOCTYPE t [<!ENTITY x SYSTEM "http://example.invalid/">]><testsuites/>',
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaises(JUnitParseError):
                    parse_junit_xml(payload)

    def test_rejects_malformed_and_foreign_documents(self) -> None:
        payloads = [
            "<testsuites>",
            "<html/>",
            '<testsuite><testcase time="1"/></testsuite>',
            '<testsuite><testcase name="t" time="-1"/></testsuite>',
            '<testsuite><testcase name="t" time="nan"/></testsuite>',
            b"\xff\xfe<testsuites/>",
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaises(JUnitParseError):
                    parse_junit_xml(payload)


class TestClassification(unittest.TestCase):
    def test_multi_run_transitions(self) -> None:
        report = report_for(
            {"steady": (PASS, 1), "broken": (FAIL, 1), "regress": (PASS, 1), "flip": (PASS, 1)},
            {"steady": (PASS, 1), "broken": (FAIL, 1), "regress": (PASS, 1), "flip": (FAIL, 1)},
            {"steady": (PASS, 1), "broken": (FAIL, 1), "regress": (FAIL, 1), "flip": (PASS, 1)},
            {"steady": (PASS, 1), "broken": (FAIL, 1), "regress": (FAIL, 1), "flip": (FAIL, 1)},
        )
        tests = by_id(report)
        self.assertEqual(tests["pkg.mod::steady"].classification, STABLE_PASS)
        self.assertEqual(tests["pkg.mod::broken"].classification, STABLE_FAIL)
        self.assertEqual(tests["pkg.mod::regress"].classification, NEWLY_REGRESSED)
        self.assertEqual(tests["pkg.mod::flip"].classification, FLAKY)
        self.assertEqual(tests["pkg.mod::flip"].flips, 3)
        self.assertEqual(tests["pkg.mod::regress"].flips, 1)
        self.assertEqual(tests["pkg.mod::flip"].pass_rate, Fraction(1, 2))
        self.assertEqual(tests["pkg.mod::broken"].pass_rate, Fraction(0))
        self.assertEqual(tests["pkg.mod::steady"].pass_rate, Fraction(1))

    def test_fail_then_recover_is_flaky(self) -> None:
        report = report_for({"t": (FAIL, 1)}, {"t": (PASS, 1)})
        self.assertEqual(report.tests[0].classification, FLAKY)

    def test_skipped_and_missing_runs_do_not_count(self) -> None:
        report = report_for(
            {"t": (PASS, 1), "never": (SKIP, 0)},
            {"t": (SKIP, 0), "never": (SKIP, 0)},
            {},
            {"t": (FAIL, 2)},
        )
        (summary,) = report.tests
        self.assertEqual(summary.classification, NEWLY_REGRESSED)
        self.assertEqual(summary.history, (PASSED, SKIPPED, None, FAILED))
        self.assertEqual((summary.passed, summary.failed, summary.skipped), (1, 1, 1))
        self.assertEqual(summary.pass_rate, Fraction(1, 2))
        self.assertEqual(report.never_executed, ("pkg.mod::never",))

    def test_exact_pass_rate(self) -> None:
        report = report_for({"t": (PASS, 1)}, {"t": (FAIL, 1)}, {"t": (PASS, 1)})
        self.assertEqual(report.tests[0].pass_rate, Fraction(2, 3))

    def test_duration_p95_nearest_rank(self) -> None:
        runs = [{"t": (PASS, seconds)} for seconds in range(1, 21)]
        self.assertEqual(report_for(*runs).tests[0].duration_p95, 19.0)
        self.assertEqual(percentile_nearest_rank([3.0], 95), 3.0)
        self.assertEqual(percentile_nearest_rank([5.0, 1.0, 9.0], 95), 9.0)
        with self.assertRaises(ValueError):
            percentile_nearest_rank([], 95)

    def test_empty_runs(self) -> None:
        report = build_report([parse_junit_xml("<testsuites/>"), {}])
        self.assertEqual(report.run_count, 2)
        self.assertEqual(report.tests, ())
        self.assertEqual(report.never_executed, ())
        self.assertIn("_No executed tests._", render_markdown(report))
        self.assertEqual(json.loads(render_json(build_report([])))["tests"], [])


class TestRendering(unittest.TestCase):
    def setUp(self) -> None:
        self.runs = [
            {"a": (PASS, 1), "b": (FAIL, 2), "c": (PASS, 1), "d": (PASS, 1)},
            {"a": (PASS, 1), "b": (FAIL, 2), "c": (FAIL, 1), "d": (FAIL, 1)},
            {"a": (PASS, 1), "b": (FAIL, 2), "c": (PASS, 1), "d": (FAIL, 1)},
        ]

    def test_ranking_by_flakiness_then_failures(self) -> None:
        report = report_for(*self.runs)
        self.assertEqual(
            [t.test_id for t in report.tests],
            ["pkg.mod::c", "pkg.mod::d", "pkg.mod::b", "pkg.mod::a"],
        )

    def test_failure_count_breaks_flakiness_ties(self) -> None:
        report = report_for(
            {"x": (PASS, 1), "y": (FAIL, 1)},
            {"x": (FAIL, 1), "y": (PASS, 1)},
            {"x": (PASS, 1), "y": (FAIL, 1)},
        )
        self.assertEqual([t.test_id for t in report.tests], ["pkg.mod::y", "pkg.mod::x"])

    def test_json_is_deterministic_and_sorted(self) -> None:
        first = render_json(report_for(*self.runs))
        second = render_json(report_for(*self.runs))
        self.assertEqual(first, second)
        payload = json.loads(first)
        self.assertEqual(list(payload), sorted(payload))
        top = payload["tests"][0]
        self.assertEqual(top["test_id"], "pkg.mod::c")
        self.assertEqual(top["rank"], 1)
        self.assertEqual(top["classification"], FLAKY)
        self.assertEqual(top["pass_rate"], "2/3")
        self.assertEqual(top["history"], "PFP")
        self.assertEqual(top["duration_p95"], 1.0)

    def test_markdown_table(self) -> None:
        markdown = render_markdown(report_for(*self.runs, {"e": (SKIP, 0)}))
        lines = markdown.splitlines()
        self.assertEqual(lines[0], "## Flaky test triage (4 runs)")
        self.assertIn("| Rank | Test | Classification |", markdown)
        self.assertIn(
            "| 1 | `pkg.mod::c` | flaky | 66.67% (2/3) | 1 | 2 | 1.000 | `PFP-` |", lines
        )
        self.assertIn("### Never executed", markdown)
        self.assertIn("- `pkg.mod::e`", lines)
        self.assertEqual(markdown, render_markdown(report_for(*self.runs, {"e": (SKIP, 0)})))


if __name__ == "__main__":
    unittest.main()
