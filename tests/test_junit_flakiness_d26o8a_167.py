import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d26o8a_167 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    JUnitXMLError,
    analyze_reports,
    parse_junit_xml,
    render_json,
    render_markdown,
)


def _report(**cases: str) -> str:
    """Build a JUnit report; each keyword maps a test name to P/F/E/S."""
    bodies = {
        "P": "",
        "F": "<failure message='boom'/>",
        "E": "<error/>",
        "S": "<skipped/>",
    }
    items = "".join(
        f"<testcase classname='pkg.T' name='{name}' time='1.0'>{bodies[code]}</testcase>"
        for name, code in cases.items()
    )
    return f"<testsuites><testsuite name='s'>{items}</testsuite></testsuites>"


class ParseTests(unittest.TestCase):
    def test_parses_statuses_and_durations(self) -> None:
        xml = (
            "<?xml version='1.0'?><testsuite name='s'>"
            "<testcase classname='a.B' name='ok' time='0.5'/>"
            "<testcase classname='a.B' name='bad' time='2'><failure/></testcase>"
            "<testcase classname='a.B' name='err'><error/></testcase>"
            "<testcase name='skip'><skipped/></testcase>"
            "</testsuite>"
        )
        results = parse_junit_xml(xml)
        self.assertEqual(
            [(r.test_id, r.status, r.duration_s) for r in results],
            [
                ("a.B.ok", PASSED, 0.5),
                ("a.B.bad", FAILED, 2.0),
                ("a.B.err", FAILED, 0.0),
                ("skip", SKIPPED, 0.0),
            ],
        )

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), [])
        self.assertEqual(parse_junit_xml(b"<testsuite tests='0'></testsuite>"), [])

    def test_rejects_entities_and_doctype(self) -> None:
        payloads = [
            "<?xml version='1.0'?><!DOCTYPE t [<!ENTITY x 'y'>]><testsuites>&x;</testsuites>",
            "<!DOCTYPE testsuites SYSTEM 'file:///etc/passwd'><testsuites/>",
            "<testsuites><!-- <!entity --></testsuites>",
            b"<!doctype testsuites><testsuites/>",
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaises(JUnitXMLError):
                    parse_junit_xml(payload)

    def test_rejects_malformed_input(self) -> None:
        for payload in ["<testsuites>", "<html/>", "<testsuite><testcase name='a' time='x'/></testsuite>"]:
            with self.subTest(payload=payload):
                with self.assertRaises(JUnitXMLError):
                    parse_junit_xml(payload)


class ClassificationTests(unittest.TestCase):
    def setUp(self) -> None:
        runs = [
            _report(steady="P", broken="F", regress="P", flaky="P", skip="S", late="S"),
            _report(steady="P", broken="E", regress="P", flaky="F", skip="S", late="P"),
            _report(steady="P", broken="F", regress="F", flaky="P", skip="S"),
            _report(steady="P", broken="F", regress="F", flaky="F", late="F"),
        ]
        self.report = analyze_reports(runs)
        self.by_id = {t.test_id: t for t in self.report.tests}

    def test_multi_run_transitions(self) -> None:
        self.assertEqual(self.by_id["pkg.T.steady"].classification, STABLE_PASS)
        self.assertEqual(self.by_id["pkg.T.broken"].classification, STABLE_FAIL)
        self.assertEqual(self.by_id["pkg.T.regress"].classification, NEWLY_REGRESSED)
        self.assertEqual(self.by_id["pkg.T.flaky"].classification, FLAKY)
        self.assertEqual(self.by_id["pkg.T.flaky"].flips, 3)
        self.assertEqual(self.by_id["pkg.T.regress"].pass_rate, Fraction(1, 2))

    def test_recovered_test_is_flaky(self) -> None:
        report = analyze_reports([_report(a="F"), _report(a="P")])
        self.assertEqual(report.tests[0].classification, FLAKY)

    def test_skipped_and_absent_runs_are_excluded(self) -> None:
        late = self.by_id["pkg.T.late"]
        self.assertEqual(late.history, "SP-F")
        self.assertEqual((late.passed, late.failed, late.skipped), (1, 1, 1))
        self.assertEqual(late.pass_rate, Fraction(1, 2))
        self.assertEqual(late.classification, NEWLY_REGRESSED)
        self.assertEqual(self.report.skipped_only, ("pkg.T.skip",))
        self.assertNotIn("pkg.T.skip", self.by_id)

    def test_ranking_by_flips_then_failures(self) -> None:
        self.assertEqual(
            [t.test_id for t in self.report.tests],
            [
                "pkg.T.flaky",
                "pkg.T.regress",
                "pkg.T.late",
                "pkg.T.broken",
                "pkg.T.steady",
            ],
        )

    def test_duration_p95_nearest_rank(self) -> None:
        runs = [
            f"<testsuite><testcase name='t' time='{i}'/></testsuite>" for i in range(1, 21)
        ]
        report = analyze_reports(runs)
        self.assertEqual(report.tests[0].duration_p95_s, 19.0)

    def test_no_runs(self) -> None:
        report = analyze_reports([])
        self.assertEqual((report.run_count, report.tests, report.skipped_only), (0, (), ()))
        self.assertIn("_no executed tests_", render_markdown(report))


class RenderTests(unittest.TestCase):
    def test_json_is_deterministic_and_sorted(self) -> None:
        runs = [_report(b="P", a="F"), _report(a="P", b="F")]
        first = render_json(analyze_reports(runs))
        self.assertEqual(first, render_json(analyze_reports(runs)))
        payload = json.loads(first)
        self.assertEqual([t["test_id"] for t in payload["tests"]], ["pkg.T.a", "pkg.T.b"])
        self.assertEqual(payload["tests"][0]["pass_rate_exact"], "1/2")
        self.assertEqual(payload["tests"][0]["classification"], FLAKY)
        self.assertEqual(payload["tests"][1]["classification"], NEWLY_REGRESSED)
        self.assertEqual(list(payload["tests"][0]), sorted(payload["tests"][0]))

    def test_markdown_table(self) -> None:
        report = analyze_reports([_report(a="P", z="S"), _report(a="F", z="S")])
        markdown = render_markdown(report)
        self.assertIn(
            "| 1 | `pkg.T.a` | newly_regressed | 1/2 (50.0%) | 1 | 1 | 1.000 | `PF` |",
            markdown,
        )
        self.assertIn("- `pkg.T.z`", markdown)


if __name__ == "__main__":
    unittest.main()
