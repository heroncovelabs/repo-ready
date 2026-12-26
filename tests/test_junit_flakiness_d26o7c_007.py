import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d26o7c_007 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    JUnitParseError,
    UnsafeXMLError,
    analyze_reports,
    parse_junit_xml,
    render_json,
    render_markdown,
)


def _report(**cases: str) -> str:
    """Build a JUnit report; each case value is pass, fail, error or skip."""
    bodies = {
        "pass": "",
        "fail": "<failure message='boom'/>",
        "error": "<error message='crash'/>",
        "skip": "<skipped/>",
    }
    testcases = "".join(
        f"<testcase classname='pkg' name='{name}' time='1.0'>{bodies[kind]}</testcase>"
        for name, kind in cases.items()
    )
    return f"<testsuites><testsuite name='s'>{testcases}</testsuite></testsuites>"


def _by_id(records):
    return {record.identifier: record for record in records}


class ParseTests(unittest.TestCase):
    def test_parses_statuses_and_durations(self) -> None:
        xml = (
            "<?xml version='1.0'?><testsuite name='s'>"
            "<testcase classname='a.B' name='ok' time='0.25'/>"
            "<testcase classname='a.B' name='bad'><failure/></testcase>"
            "<testcase classname='a.B' name='err'><error/></testcase>"
            "<testcase name='skip'><skipped/></testcase>"
            "</testsuite>"
        )
        outcomes = parse_junit_xml(xml.encode())
        self.assertEqual(outcomes["a.B.ok"].status, PASSED)
        self.assertEqual(outcomes["a.B.ok"].duration, 0.25)
        self.assertEqual(outcomes["a.B.bad"].status, FAILED)
        self.assertEqual(outcomes["a.B.err"].status, FAILED)
        self.assertEqual(outcomes["skip"].status, SKIPPED)

    def test_duplicate_case_in_one_run_keeps_worst_outcome(self) -> None:
        xml = (
            "<testsuite name='s'>"
            "<testcase name='t'><failure/></testcase><testcase name='t'/>"
            "</testsuite>"
        )
        self.assertEqual(parse_junit_xml(xml)["t"].status, FAILED)

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), {})
        self.assertEqual(parse_junit_xml("<testsuite name='s' tests='0'/>"), {})
        self.assertEqual(analyze_reports(["<testsuites/>", "<testsuites/>"]), [])

    def test_rejects_entity_payloads(self) -> None:
        payloads = [
            "<!DOCTYPE t [<!ENTITY x 'boom'>]><testsuites>&x;</testsuites>",
            "<?xml version='1.0'?>\n<!doctype testsuites><testsuites/>",
            "<!DOCTYPE t SYSTEM 'file:///etc/passwd'><testsuites/>",
            "<testsuites><!ENTITY x 'y'></testsuites>",
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaises(UnsafeXMLError):
                    parse_junit_xml(payload)
        with self.assertRaises(UnsafeXMLError):
            analyze_reports([_report(t="pass"), payloads[0]])

    def test_rejects_malformed_documents(self) -> None:
        for payload in [
            "<testsuites>",
            "<html/>",
            "<testsuite><testcase/></testsuite>",
            "<testsuite><testcase name='t' time='abc'/></testsuite>",
            "<testsuite><testcase name='t' time='-1'/></testsuite>",
            b"\xff\xfe<testsuites/>",
        ]:
            with self.subTest(payload=payload):
                with self.assertRaises(JUnitParseError):
                    parse_junit_xml(payload)


class ClassifyTests(unittest.TestCase):
    def test_multi_run_transitions(self) -> None:
        runs = [
            _report(stable="pass", broken="fail", regress="pass", flip="pass", heal="fail"),
            _report(stable="pass", broken="fail", regress="pass", flip="fail", heal="pass"),
            _report(stable="pass", broken="fail", regress="fail", flip="pass", heal="pass"),
            _report(stable="pass", broken="fail", regress="fail", flip="fail", heal="pass"),
        ]
        records = _by_id(analyze_reports(runs))
        self.assertEqual(records["pkg.stable"].classification, STABLE_PASS)
        self.assertEqual(records["pkg.broken"].classification, STABLE_FAIL)
        self.assertEqual(records["pkg.regress"].classification, NEWLY_REGRESSED)
        self.assertEqual(records["pkg.flip"].classification, FLAKY)
        self.assertEqual(records["pkg.heal"].classification, FLAKY)

        self.assertEqual(records["pkg.stable"].pass_rate, Fraction(1))
        self.assertEqual(records["pkg.broken"].pass_rate, Fraction(0))
        self.assertEqual(records["pkg.regress"].pass_rate, Fraction(1, 2))
        self.assertEqual(records["pkg.heal"].pass_rate, Fraction(3, 4))
        self.assertEqual(records["pkg.flip"].transitions, 3)
        self.assertEqual(records["pkg.flip"].flakiness, Fraction(1))
        self.assertEqual(records["pkg.regress"].transitions, 1)

    def test_skipped_runs_do_not_count_as_executions(self) -> None:
        runs = [
            _report(t="pass", never="skip"),
            _report(t="skip", never="skip"),
            _report(t="fail", never="skip"),
        ]
        records = _by_id(analyze_reports(runs))
        t = records["pkg.t"]
        self.assertEqual(t.classification, NEWLY_REGRESSED)
        self.assertEqual((t.passes, t.failures, t.skips), (1, 1, 1))
        self.assertEqual(t.pass_rate, Fraction(1, 2))
        never = records["pkg.never"]
        self.assertIsNone(never.classification)
        self.assertIsNone(never.pass_rate)
        self.assertEqual(never.skips, 3)
        self.assertEqual(never.duration_p95, 0.0)

    def test_test_missing_from_some_runs(self) -> None:
        runs = [_report(a="pass"), _report(b="fail"), _report(a="pass")]
        records = _by_id(analyze_reports(runs))
        self.assertEqual(records["pkg.a"].classification, STABLE_PASS)
        self.assertEqual(records["pkg.b"].classification, STABLE_FAIL)

    def test_duration_p95_nearest_rank(self) -> None:
        runs = [
            f"<testsuite><testcase name='t' time='{seconds}'/></testsuite>"
            for seconds in range(1, 21)
        ]
        runs.append("<testsuite><testcase name='t' time='999'><skipped/></testcase></testsuite>")
        (record,) = analyze_reports(runs)
        self.assertEqual(record.duration_p95, 19.0)
        (single,) = analyze_reports([runs[4]])
        self.assertEqual(single.duration_p95, 5.0)

    def test_ranking_by_flakiness_then_failures_then_name(self) -> None:
        runs = [
            _report(z="pass", a="pass", f="fail", g="fail", s="pass"),
            _report(z="fail", a="fail", f="fail", g="pass", s="pass"),
            _report(z="pass", a="pass", f="fail", g="fail", s="pass"),
        ]
        order = [record.identifier for record in analyze_reports(runs)]
        self.assertEqual(order, ["pkg.g", "pkg.a", "pkg.z", "pkg.f", "pkg.s"])


class RenderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.runs = [
            _report(b="pass", a="fail", c="skip"),
            _report(b="fail", a="fail", c="skip"),
            _report(b="pass", a="fail", c="skip"),
        ]

    def test_json_is_deterministic_and_sorted(self) -> None:
        records = analyze_reports(self.runs)
        rendered = render_json(records)
        self.assertEqual(rendered, render_json(analyze_reports(list(self.runs))))
        payload = json.loads(rendered)
        self.assertEqual(
            payload["summary"],
            {FLAKY: 1, NEWLY_REGRESSED: 0, SKIPPED: 1, STABLE_FAIL: 1, STABLE_PASS: 0},
        )
        self.assertEqual(
            [test["identifier"] for test in payload["tests"]], ["pkg.b", "pkg.a", "pkg.c"]
        )
        self.assertEqual(payload["tests"][0]["pass_rate"], "2/3")
        self.assertEqual(payload["tests"][0]["flakiness"], "1/1")
        self.assertIsNone(payload["tests"][2]["pass_rate"])
        self.assertEqual(rendered, json.dumps(payload, indent=2, sort_keys=True) + "\n")

    def test_markdown_table(self) -> None:
        markdown = render_markdown(analyze_reports(self.runs))
        lines = markdown.splitlines()
        self.assertEqual(
            lines[0],
            "| Rank | Test | Classification | Pass rate | Failures | Flakiness | p95 (s) |",
        )
        self.assertEqual(lines[2], "| 1 | pkg.b | flaky | 2/3 | 1 | 1/1 | 1.000 |")
        self.assertEqual(lines[3], "| 2 | pkg.a | stable_fail | 0/1 | 3 | 0/1 | 1.000 |")
        self.assertEqual(lines[4], "| 3 | pkg.c | skipped | n/a | 0 | 0/1 | 0.000 |")

    def test_markdown_escapes_pipes(self) -> None:
        xml = "<testsuite><testcase name='a|b'/></testsuite>"
        markdown = render_markdown(analyze_reports([xml]))
        self.assertIn("| a\\|b |", markdown)

    def test_empty_render(self) -> None:
        self.assertEqual(len(render_markdown([]).splitlines()), 2)
        self.assertEqual(json.loads(render_json([]))["tests"], [])


if __name__ == "__main__":
    unittest.main()
