import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d26o7c_155 import (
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


def _report(cases: dict[str, tuple[str, float]]) -> str:
    """Build a JUnit XML document from ``name -> (status, seconds)``."""
    body = []
    for name, (status, seconds) in cases.items():
        child = {
            PASSED: "",
            FAILED: "<failure message='boom'/>",
            SKIPPED: "<skipped/>",
        }[status]
        body.append(
            f'<testcase classname="pkg.T" name="{name}" time="{seconds}">{child}</testcase>'
        )
    return f'<testsuites><testsuite name="s">{"".join(body)}</testsuite></testsuites>'


def _by_id(report):
    return {test.identifier: test for test in report.tests}


class ParseJunitXmlTests(unittest.TestCase):
    def test_parses_outcomes_and_durations(self) -> None:
        xml = (
            '<?xml version="1.0"?>'
            '<testsuites><testsuite name="a">'
            '<testcase classname="c" name="ok" time="0.5"/>'
            '<testcase classname="c" name="bad" time="1.25"><failure/></testcase>'
            '<testcase classname="c" name="err"><error/></testcase>'
            '<testcase classname="c" name="skip"><skipped/></testcase>'
            "</testsuite></testsuites>"
        )
        self.assertEqual(
            parse_junit_xml(xml),
            (
                CaseResult("c.ok", PASSED, 0.5),
                CaseResult("c.bad", FAILED, 1.25),
                CaseResult("c.err", FAILED, 0.0),
                CaseResult("c.skip", SKIPPED, 0.0),
            ),
        )

    def test_single_testsuite_root(self) -> None:
        xml = '<testsuite><testcase name="t" time="2"/></testsuite>'
        self.assertEqual(parse_junit_xml(xml), (CaseResult("t", PASSED, 2.0),))

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), ())
        self.assertEqual(parse_junit_xml('<testsuite tests="0"></testsuite>'), ())

    def test_rejects_doctype_and_entities(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE t [<!ENTITY x "y">]>'
            "<testsuites>&x;</testsuites>",
            '<!DOCTYPE t SYSTEM "file:///etc/passwd"><testsuites/>',
            "<!-- c --><!doctype t><testsuites/>",
            '<testsuites><!ENTITY x "y"></testsuites>',
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaisesRegex(ValueError, "DOCTYPE or ENTITY"):
                    parse_junit_xml(payload)

    def test_undeclared_entity_is_malformed(self) -> None:
        with self.assertRaisesRegex(ValueError, "malformed"):
            parse_junit_xml("<testsuites>&x;</testsuites>")

    def test_rejects_malformed_and_wrong_root(self) -> None:
        for payload in ["", "<testsuites>", "<html/>"]:
            with self.subTest(payload=payload):
                with self.assertRaises(ValueError):
                    parse_junit_xml(payload)

    def test_rejects_invalid_time(self) -> None:
        for raw in ["abc", "-1", "nan"]:
            with self.subTest(raw=raw):
                with self.assertRaises(ValueError):
                    parse_junit_xml(f'<testsuite><testcase name="t" time="{raw}"/></testsuite>')

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            parse_junit_xml(b"<testsuites/>")  # type: ignore[arg-type]


class ClassifyRunsTests(unittest.TestCase):
    def test_multi_run_transitions(self) -> None:
        runs = [
            _report({"stable": (PASSED, 1), "broken": (FAILED, 1),
                     "regress": (PASSED, 1), "flaky": (PASSED, 1)}),
            _report({"stable": (PASSED, 1), "broken": (FAILED, 1),
                     "regress": (PASSED, 1), "flaky": (FAILED, 1)}),
            _report({"stable": (PASSED, 1), "broken": (FAILED, 1),
                     "regress": (FAILED, 1), "flaky": (PASSED, 1)}),
            _report({"stable": (PASSED, 1), "broken": (FAILED, 1),
                     "regress": (FAILED, 1), "flaky": (FAILED, 1)}),
        ]
        tests = _by_id(analyze_junit_runs(runs))
        self.assertEqual(tests["pkg.T.stable"].classification, STABLE_PASS)
        self.assertEqual(tests["pkg.T.broken"].classification, STABLE_FAIL)
        self.assertEqual(tests["pkg.T.regress"].classification, NEWLY_REGRESSED)
        self.assertEqual(tests["pkg.T.flaky"].classification, FLAKY)
        self.assertEqual(tests["pkg.T.flaky"].flips, 3)
        self.assertEqual(tests["pkg.T.flaky"].history, "PFPF")
        self.assertEqual(tests["pkg.T.regress"].pass_rate, Fraction(1, 2))
        self.assertEqual(tests["pkg.T.stable"].pass_rate, Fraction(1))
        self.assertEqual(tests["pkg.T.broken"].pass_rate, Fraction(0))

    def test_recovery_after_failures_is_flaky(self) -> None:
        runs = [_report({"t": (FAILED, 1)}), _report({"t": (PASSED, 1)})]
        self.assertEqual(analyze_junit_runs(runs).tests[0].classification, FLAKY)

    def test_failing_from_first_run_is_not_regression(self) -> None:
        runs = [_report({"t": (FAILED, 1)}), _report({"t": (FAILED, 1)})]
        self.assertEqual(analyze_junit_runs(runs).tests[0].classification, STABLE_FAIL)

    def test_exact_pass_rate(self) -> None:
        runs = [_report({"t": (s, 1)}) for s in (PASSED, FAILED, PASSED)]
        test = analyze_junit_runs(runs).tests[0]
        self.assertEqual(test.pass_rate, Fraction(2, 3))
        self.assertEqual(json.loads(render_json(analyze_junit_runs(runs)))["tests"][0][
            "pass_rate_fraction"], "2/3")

    def test_skipped_and_absent_runs_are_excluded(self) -> None:
        runs = [
            _report({"t": (PASSED, 1), "never": (SKIPPED, 0)}),
            _report({"t": (SKIPPED, 0), "never": (SKIPPED, 0)}),
            _report({}),
            _report({"t": (FAILED, 3)}),
        ]
        tests = _by_id(analyze_junit_runs(runs))
        t = tests["pkg.T.t"]
        self.assertEqual((t.passed, t.failed, t.skipped), (1, 1, 1))
        self.assertEqual(t.classification, NEWLY_REGRESSED)
        self.assertEqual(t.pass_rate, Fraction(1, 2))
        self.assertEqual(t.duration_p95, 3.0)
        self.assertEqual(t.history, "PS-F")
        never = tests["pkg.T.never"]
        self.assertEqual(never.classification, NEVER_RUN)
        self.assertIsNone(never.pass_rate)
        self.assertIsNone(never.duration_p95)

    def test_duration_p95_nearest_rank(self) -> None:
        runs = [_report({"t": (PASSED, float(n))}) for n in range(1, 21)]
        self.assertEqual(analyze_junit_runs(runs).tests[0].duration_p95, 19.0)
        runs = [_report({"t": (PASSED, n)}) for n in (5, 1, 3)]
        self.assertEqual(analyze_junit_runs(runs).tests[0].duration_p95, 5.0)

    def test_duplicate_case_in_run_keeps_worst_outcome(self) -> None:
        run = [CaseResult("t", PASSED, 1.0), CaseResult("t", FAILED, 2.0)]
        test = classify_runs([run]).tests[0]
        self.assertEqual((test.passed, test.failed, test.duration_p95), (0, 1, 2.0))

    def test_empty_runs(self) -> None:
        report = analyze_junit_runs(["<testsuites/>", "<testsuite/>"])
        self.assertEqual(report.run_count, 2)
        self.assertEqual(report.tests, ())
        self.assertEqual(classify_runs([]).tests, ())

    def test_ranking_by_flips_then_failures_then_name(self) -> None:
        runs = [
            _report({"a": (PASSED, 1), "b": (FAILED, 1), "c": (FAILED, 1), "d": (PASSED, 1)}),
            _report({"a": (PASSED, 1), "b": (FAILED, 1), "c": (PASSED, 1), "d": (FAILED, 1)}),
            _report({"a": (PASSED, 1), "b": (FAILED, 1), "c": (FAILED, 1), "d": (PASSED, 1)}),
        ]
        order = [t.identifier for t in analyze_junit_runs(runs).tests]
        self.assertEqual(order, ["pkg.T.c", "pkg.T.d", "pkg.T.b", "pkg.T.a"])


class RenderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.runs = [
            _report({"z|pipe": (PASSED, 0.1), "y": (PASSED, 0.2)}),
            _report({"z|pipe": (FAILED, 0.3), "y": (PASSED, 0.4)}),
        ]

    def test_json_is_deterministic_and_sorted(self) -> None:
        first = render_json(analyze_junit_runs(self.runs))
        second = render_json(analyze_junit_runs(list(self.runs)))
        self.assertEqual(first, second)
        data = json.loads(first)
        self.assertEqual(first, json.dumps(data, indent=2, sort_keys=True) + "\n")
        self.assertEqual(data["run_count"], 2)
        self.assertEqual(data["summary"][NEWLY_REGRESSED], 1)
        self.assertEqual(data["summary"][STABLE_PASS], 1)
        top = data["tests"][0]
        self.assertEqual(top["identifier"], "pkg.T.z|pipe")
        self.assertEqual(top["rank"], 1)
        self.assertEqual(top["pass_rate"], 0.5)
        self.assertEqual(top["duration_p95_s"], 0.3)

    def test_markdown_table(self) -> None:
        markdown = render_markdown(analyze_junit_runs(self.runs))
        lines = markdown.splitlines()
        self.assertEqual(lines[0], "# Flaky test triage (2 runs)")
        self.assertTrue(lines[2].startswith("| Rank | Test |"))
        self.assertEqual(
            lines[4],
            "| 1 | pkg.T.z\\|pipe | newly_regressed | 50.00% | 1 | 1 | 0 | 1 | 0.300 | `PF` |",
        )
        self.assertTrue(lines[5].startswith("| 2 | pkg.T.y | stable_pass | 100.00% |"))

    def test_markdown_empty_report(self) -> None:
        markdown = render_markdown(analyze_junit_runs(["<testsuites/>"]))
        self.assertIn("_no tests_", markdown)


if __name__ == "__main__":
    unittest.main()
