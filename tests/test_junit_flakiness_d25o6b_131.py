import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d25o6b_131 import (
    FAILED,
    FLAKY,
    NEVER_RUN,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    CaseResult,
    analyze_junit_runs,
    classify_runs,
    parse_junit_xml,
    render_json,
    render_markdown,
)


def _report(cases: dict[str, str], time: str = "1.0") -> str:
    """Build a JUnit report from ``{name: status}`` with class ``pkg.T``."""
    bodies = {PASSED: "", FAILED: "<failure message='boom'/>", SKIPPED: "<skipped/>"}
    testcases = "".join(
        f'<testcase classname="pkg.T" name="{name}" time="{time}">{bodies[status]}</testcase>'
        for name, status in cases.items()
    )
    return f'<?xml version="1.0"?><testsuites><testsuite name="s">{testcases}</testsuite></testsuites>'


def _by_id(reports):
    return {report.test_id: report for report in reports}


class TestParseJunitXml(unittest.TestCase):
    def test_statuses_and_durations(self) -> None:
        xml = (
            "<testsuite name='s'>"
            "<testcase classname='a.B' name='ok' time='0.5'/>"
            "<testcase classname='a.B' name='bad' time='1.25'><error/></testcase>"
            "<testcase classname='a.B' name='skip'><skipped/></testcase>"
            "</testsuite>"
        )
        self.assertEqual(
            parse_junit_xml(xml),
            (
                CaseResult("a.B.ok", PASSED, 0.5),
                CaseResult("a.B.bad", FAILED, 1.25),
                CaseResult("a.B.skip", SKIPPED, None),
            ),
        )

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), ())
        self.assertEqual(
            parse_junit_xml("<testsuites><testsuite name='e' tests='0'/></testsuites>"), ()
        )
        self.assertEqual(classify_runs([(), ()]), ())

    def test_rejects_doctype_and_entities(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE testsuites [<!ENTITY x "y">]>'
            "<testsuites><testsuite name='&x;'/></testsuites>",
            '<!DOCTYPE testsuites SYSTEM "file:///etc/passwd"><testsuites/>',
            '<!-- c --><!doctype testsuites><testsuites/>',
            '<testsuites><!ENTITY x "y"></testsuites>',
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaisesRegex(ValueError, "DOCTYPE or ENTITY"):
                    parse_junit_xml(payload)

    def test_rejects_malformed_and_invalid_input(self) -> None:
        for payload in ["", "<testsuites>", "<html/>"]:
            with self.subTest(payload=payload):
                with self.assertRaises(ValueError):
                    parse_junit_xml(payload)
        with self.assertRaisesRegex(ValueError, "invalid time"):
            parse_junit_xml("<testsuite><testcase name='t' time='-1'/></testsuite>")
        with self.assertRaises(TypeError):
            parse_junit_xml(b"<testsuites/>")  # type: ignore[arg-type]


class TestClassifyRuns(unittest.TestCase):
    def test_multi_run_transitions(self) -> None:
        runs = [
            _report({"steady": PASSED, "broken": FAILED, "regress": PASSED, "flip": PASSED, "fixed": FAILED}),
            _report({"steady": PASSED, "broken": FAILED, "regress": PASSED, "flip": FAILED, "fixed": FAILED}),
            _report({"steady": PASSED, "broken": FAILED, "regress": FAILED, "flip": PASSED, "fixed": PASSED}),
            _report({"steady": PASSED, "broken": FAILED, "regress": FAILED, "flip": FAILED, "fixed": PASSED}),
        ]
        reports = _by_id(analyze_junit_runs(runs))

        self.assertEqual(reports["pkg.T.steady"].classification, STABLE_PASS)
        self.assertEqual(reports["pkg.T.steady"].pass_rate, Fraction(1))
        self.assertEqual(reports["pkg.T.broken"].classification, STABLE_FAIL)
        self.assertEqual(reports["pkg.T.broken"].pass_rate, Fraction(0))
        self.assertEqual(reports["pkg.T.regress"].classification, NEWLY_REGRESSED)
        self.assertEqual(reports["pkg.T.regress"].transitions, 1)
        flip = reports["pkg.T.flip"]
        self.assertEqual(flip.classification, FLAKY)
        self.assertEqual((flip.passes, flip.failures, flip.transitions), (2, 2, 3))
        self.assertEqual(flip.flakiness, Fraction(1))
        self.assertEqual(reports["pkg.T.fixed"].classification, FLAKY)

    def test_skipped_and_absent_runs_are_ignored(self) -> None:
        runs = [
            _report({"a": PASSED, "b": SKIPPED, "c": PASSED}),
            _report({"a": SKIPPED, "b": SKIPPED}),
            _report({"a": FAILED, "b": SKIPPED, "c": PASSED}),
        ]
        reports = _by_id(analyze_junit_runs(runs))

        a = reports["pkg.T.a"]
        self.assertEqual(a.classification, NEWLY_REGRESSED)
        self.assertEqual(a.history, (PASSED, SKIPPED, FAILED))
        self.assertEqual((a.skips, a.pass_rate), (1, Fraction(1, 2)))
        b = reports["pkg.T.b"]
        self.assertEqual(b.classification, NEVER_RUN)
        self.assertIsNone(b.pass_rate)
        self.assertIsNone(b.duration_p95)
        c = reports["pkg.T.c"]
        self.assertEqual(c.classification, STABLE_PASS)
        self.assertEqual(c.history, (PASSED, None, PASSED))

    def test_exact_pass_rate_and_nearest_rank_p95(self) -> None:
        runs = [
            [CaseResult("t", PASSED if i % 3 else FAILED, float(i + 1))]
            for i in range(20)
        ]
        (report,) = classify_runs(runs)
        self.assertEqual(report.pass_rate, Fraction(13, 20))
        self.assertEqual(report.duration_p95, 19.0)

    def test_duplicate_ids_in_one_run_take_worst_status(self) -> None:
        run = [CaseResult("t", PASSED, 1.0), CaseResult("t", FAILED, 2.0)]
        (report,) = classify_runs([run])
        self.assertEqual(report.history, (FAILED,))
        self.assertEqual(report.duration_p95, 3.0)

    def test_ranked_by_flakiness_then_failures(self) -> None:
        runs = [
            [CaseResult("z_flaky", PASSED, None), CaseResult("broken", FAILED, None),
             CaseResult("a_flaky", FAILED, None), CaseResult("ok", PASSED, None)],
            [CaseResult("z_flaky", FAILED, None), CaseResult("broken", FAILED, None),
             CaseResult("a_flaky", PASSED, None), CaseResult("ok", PASSED, None)],
            [CaseResult("z_flaky", PASSED, None), CaseResult("broken", FAILED, None),
             CaseResult("a_flaky", FAILED, None), CaseResult("ok", PASSED, None)],
        ]
        order = [report.test_id for report in classify_runs(runs)]
        self.assertEqual(order, ["a_flaky", "z_flaky", "broken", "ok"])


class TestRendering(unittest.TestCase):
    def setUp(self) -> None:
        self.runs = [
            _report({"x|y": PASSED, "b": PASSED}, time="0.25"),
            _report({"x|y": FAILED, "b": PASSED}, time="0.5"),
            _report({"x|y": PASSED, "b": PASSED}, time="0.75"),
        ]

    def test_json_is_deterministic_and_sorted(self) -> None:
        first = render_json(analyze_junit_runs(self.runs))
        second = render_json(analyze_junit_runs(list(self.runs)))
        self.assertEqual(first, second)
        payload = json.loads(first)
        self.assertEqual([t["test_id"] for t in payload["tests"]], ["pkg.T.x|y", "pkg.T.b"])
        flaky = payload["tests"][0]
        self.assertEqual(list(flaky), sorted(flaky))
        self.assertEqual(flaky["classification"], FLAKY)
        self.assertEqual(flaky["history"], "PFP")
        self.assertEqual(flaky["pass_rate"], "2/3")
        self.assertEqual(flaky["duration_p95"], 0.75)

    def test_markdown_table(self) -> None:
        lines = render_markdown(analyze_junit_runs(self.runs)).splitlines()
        self.assertTrue(lines[0].startswith("| Rank | Test | Classification"))
        self.assertEqual(
            lines[2],
            "| 1 | pkg.T.x\\|y | flaky | `PFP` | 2/3 (66.67%) | 1 | 1/1 | 0.750 |",
        )
        self.assertEqual(
            lines[3],
            "| 2 | pkg.T.b | stable_pass | `PPP` | 1/1 (100.00%) | 0 | 0/1 | 0.750 |",
        )
        self.assertEqual(len(lines), 4)


if __name__ == "__main__":
    unittest.main()
