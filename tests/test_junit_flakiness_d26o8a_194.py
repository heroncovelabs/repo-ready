import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d26o8a_194 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    JUnitParseError,
    JUnitSecurityError,
    CaseOutcome,
    analyze_runs,
    parse_junit_xml,
    render_json,
    render_markdown,
)


def _run(**outcomes: str) -> list[CaseOutcome]:
    return [CaseOutcome(test_id, outcome, 1.0) for test_id, outcome in outcomes.items()]


class ParseJUnitXmlTest(unittest.TestCase):
    def test_parses_outcomes_ids_and_durations(self) -> None:
        xml = """<?xml version="1.0" encoding="utf-8"?>
<testsuites>
  <testsuite name="suite">
    <testcase classname="pkg.mod" name="test_ok" time="0.25"/>
    <testcase classname="pkg.mod" name="test_fail" time="1.5"><failure message="boom"/></testcase>
    <testcase classname="pkg.mod" name="test_err"><error message="oops"/></testcase>
    <testcase name="test_skip" time="0"><skipped/></testcase>
  </testsuite>
</testsuites>"""
        self.assertEqual(
            parse_junit_xml(xml),
            [
                CaseOutcome("pkg.mod::test_ok", PASSED, 0.25),
                CaseOutcome("pkg.mod::test_fail", FAILED, 1.5),
                CaseOutcome("pkg.mod::test_err", FAILED, 0.0),
                CaseOutcome("test_skip", SKIPPED, 0.0),
            ],
        )

    def test_single_testsuite_root_and_bytes_input(self) -> None:
        xml = b'<testsuite><testcase classname="a" name="b" time="2"/></testsuite>'
        self.assertEqual(parse_junit_xml(xml), [CaseOutcome("a::b", PASSED, 2.0)])

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), [])
        self.assertEqual(parse_junit_xml('<testsuites><testsuite tests="0"/></testsuites>'), [])

    def test_rejects_entity_payload(self) -> None:
        xml = (
            '<?xml version="1.0"?>'
            '<!DOCTYPE lolz [<!ENTITY lol "lol"><!ENTITY lol2 "&lol;&lol;">]>'
            '<testsuites><testsuite name="&lol2;"/></testsuites>'
        )
        with self.assertRaises(JUnitSecurityError):
            parse_junit_xml(xml)

    def test_rejects_external_entity_in_bytes_with_other_encoding(self) -> None:
        xml = (
            '<?xml version="1.0" encoding="utf-16"?>'
            '<!DOCTYPE r [<!ENTITY x SYSTEM "file:///etc/passwd">]>'
            "<testsuites>&x;</testsuites>"
        ).encode("utf-16")
        with self.assertRaises(JUnitSecurityError):
            parse_junit_xml(xml)

    def test_rejects_malformed_input(self) -> None:
        for xml in ("<testsuites>", "<report/>", '<testsuite><testcase name="t" time="x"/></testsuite>'):
            with self.subTest(xml=xml), self.assertRaises(JUnitParseError):
                parse_junit_xml(xml)


class AnalyzeRunsTest(unittest.TestCase):
    def test_multi_run_transitions(self) -> None:
        runs = [
            _run(steady="passed", broken="failed", regress="passed", flap="passed", recover="failed"),
            _run(steady="passed", broken="failed", regress="passed", flap="failed", recover="passed"),
            _run(steady="passed", broken="failed", regress="failed", flap="passed", recover="passed"),
            _run(steady="passed", broken="failed", regress="failed", flap="failed", recover="passed"),
        ]
        verdicts = {v.test_id: v for v in analyze_runs(runs).verdicts}
        self.assertEqual(verdicts["steady"].status, STABLE_PASS)
        self.assertEqual(verdicts["broken"].status, STABLE_FAIL)
        self.assertEqual(verdicts["regress"].status, NEWLY_REGRESSED)
        self.assertEqual(verdicts["flap"].status, FLAKY)
        self.assertEqual(verdicts["recover"].status, FLAKY)
        self.assertEqual(verdicts["flap"].flips, 3)
        self.assertEqual(verdicts["flap"].flip_rate, Fraction(1))
        self.assertEqual(verdicts["regress"].pass_rate, Fraction(1, 2))
        self.assertEqual(verdicts["recover"].pass_rate, Fraction(3, 4))

    def test_skipped_outcomes_are_ignored_for_classification(self) -> None:
        runs = [
            _run(t="passed", s="skipped"),
            _run(t="skipped", s="skipped"),
            _run(t="passed"),
        ]
        report = analyze_runs(runs)
        (verdict,) = report.verdicts
        self.assertEqual((verdict.test_id, verdict.status), ("t", STABLE_PASS))
        self.assertEqual((verdict.passes, verdict.skips), (2, 1))
        self.assertEqual(verdict.pass_rate, Fraction(1))
        self.assertEqual(report.skipped_only, ("s",))

    def test_duration_p95_nearest_rank(self) -> None:
        runs = [[CaseOutcome("t", PASSED, float(i))] for i in range(1, 21)]
        runs.append([CaseOutcome("t", SKIPPED, 999.0)])
        (verdict,) = analyze_runs(runs).verdicts
        self.assertEqual(verdict.duration_p95_s, 19.0)

    def test_empty_runs(self) -> None:
        report = analyze_runs([[], []])
        self.assertEqual((report.run_count, report.verdicts, report.skipped_only), (2, (), ()))
        self.assertIn("_no executed tests_", render_markdown(report))
        self.assertEqual(json.loads(render_json(report)), {"run_count": 2, "skipped_only": [], "tests": []})

    def test_ranking_by_flakiness_then_failures_then_id(self) -> None:
        runs = [
            _run(b="failed", a="failed", flap="passed", stable="passed"),
            _run(b="failed", a="failed", flap="failed", stable="passed"),
            _run(b="failed", a="passed", flap="passed", stable="passed"),
        ]
        order = [v.test_id for v in analyze_runs(runs).verdicts]
        self.assertEqual(order, ["flap", "a", "b", "stable"])


class RenderTest(unittest.TestCase):
    def setUp(self) -> None:
        runs = [
            _run(**{"m::ok": "passed", "m::fl|ky": "passed", "m::skip": "skipped"}),
            _run(**{"m::fl|ky": "failed", "m::ok": "passed"}),
        ]
        self.report = analyze_runs(runs)
        reversed_runs = [list(reversed(run)) for run in runs]
        self.reordered = analyze_runs(reversed_runs)

    def test_json_is_deterministic_and_sorted(self) -> None:
        text = render_json(self.report)
        self.assertEqual(text, render_json(self.reordered))
        payload = json.loads(text)
        self.assertEqual(list(payload), sorted(payload))
        self.assertEqual([t["test_id"] for t in payload["tests"]], ["m::fl|ky", "m::ok"])
        first = payload["tests"][0]
        self.assertEqual(first["status"], NEWLY_REGRESSED)
        self.assertEqual((first["rank"], first["pass_rate"], first["pass_rate_exact"]), (1, 0.5, "1/2"))
        self.assertEqual(payload["skipped_only"], ["m::skip"])

    def test_markdown_table(self) -> None:
        text = render_markdown(self.report)
        self.assertEqual(text, render_markdown(self.reordered))
        lines = text.splitlines()
        self.assertEqual(lines[0], "## Flaky test triage (2 runs)")
        self.assertEqual(
            lines[4], "| 1 | `m::fl\\|ky` | newly_regressed | 1/2 (50.00%) | 1 | 1 | 0 | 1.000 |"
        )
        self.assertEqual(lines[5], "| 2 | `m::ok` | stable_pass | 1/1 (100.00%) | 0 | 0 | 0 | 1.000 |")
        self.assertIn("- `m::skip`", lines)


if __name__ == "__main__":
    unittest.main()
