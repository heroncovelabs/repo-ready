import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d25o3_119 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    analyze_reports,
    parse_junit_run,
    render_json,
    render_markdown,
)


def _report(*cases: tuple[str, str, float]) -> str:
    """Build a JUnit XML document from (name, status, seconds) triples."""
    body = []
    for name, status, seconds in cases:
        child = {
            PASSED: "",
            FAILED: "<failure message='boom'/>",
            SKIPPED: "<skipped/>",
        }[status]
        body.append(
            f'<testcase classname="pkg.T" name="{name}" time="{seconds}">{child}</testcase>'
        )
    return f'<testsuites><testsuite name="s">{"".join(body)}</testsuite></testsuites>'


class ParseTest(unittest.TestCase):
    def test_parses_statuses_and_durations(self) -> None:
        xml = (
            "<testsuite>"
            '<testcase classname="a" name="ok" time="0.5"/>'
            '<testcase classname="a" name="err" time="x"><error/></testcase>'
            '<testcase name="skip"><skipped/></testcase>'
            "</testsuite>"
        )
        results = parse_junit_run(xml)
        self.assertEqual(
            [(r.identifier, r.status, r.duration) for r in results],
            [("a.ok", PASSED, 0.5), ("a.err", FAILED, 0.0), ("skip", SKIPPED, 0.0)],
        )

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_run("<testsuites/>"), ())
        self.assertEqual(parse_junit_run('<testsuite tests="0"></testsuite>'), ())
        report = analyze_reports(["<testsuites/>", "<testsuite/>"])
        self.assertEqual(report.run_count, 2)
        self.assertEqual(report.tests, ())
        self.assertEqual(json.loads(render_json(report))["tests"], [])
        self.assertEqual(len(render_markdown(report).splitlines()), 2)

    def test_rejects_doctype_and_entity_payloads(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE t [<!ENTITY x "y">]><testsuite>&x;</testsuite>',
            '<!doctype testsuite SYSTEM "file:///etc/passwd"><testsuite/>',
            '<testsuite><!ENTITY lol "lol"></testsuite>',
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaisesRegex(ValueError, "DOCTYPE or ENTITY"):
                    parse_junit_run(payload)
        with self.assertRaises(ValueError):
            analyze_reports([_report(("a", PASSED, 1)), payloads[0]])

    def test_rejects_malformed_and_non_string(self) -> None:
        with self.assertRaisesRegex(ValueError, "malformed"):
            parse_junit_run("<testsuite>")
        with self.assertRaises(TypeError):
            parse_junit_run(b"<testsuite/>")  # type: ignore[arg-type]


class ClassifyTest(unittest.TestCase):
    def setUp(self) -> None:
        self.report = analyze_reports(
            [
                _report(("steady", PASSED, 1), ("broken", FAILED, 2),
                        ("flip", PASSED, 1), ("regress", PASSED, 3),
                        ("ghost", SKIPPED, 0)),
                _report(("steady", PASSED, 2), ("broken", FAILED, 2),
                        ("flip", FAILED, 1), ("regress", PASSED, 4),
                        ("ghost", SKIPPED, 0)),
                _report(("steady", SKIPPED, 0), ("broken", FAILED, 2),
                        ("flip", PASSED, 1), ("regress", FAILED, 5)),
                _report(("steady", PASSED, 10), ("broken", FAILED, 2),
                        ("flip", FAILED, 1), ("regress", FAILED, 6)),
            ]
        )
        self.by_id = {h.identifier: h for h in self.report.tests}

    def test_multi_run_transitions(self) -> None:
        self.assertEqual(self.by_id["pkg.T.steady"].classification, STABLE_PASS)
        self.assertEqual(self.by_id["pkg.T.broken"].classification, STABLE_FAIL)
        self.assertEqual(self.by_id["pkg.T.flip"].classification, FLAKY)
        self.assertEqual(self.by_id["pkg.T.regress"].classification, NEWLY_REGRESSED)
        self.assertEqual(self.by_id["pkg.T.flip"].flips, 3)
        self.assertEqual(self.by_id["pkg.T.regress"].flips, 1)

    def test_recovery_after_failure_is_flaky(self) -> None:
        report = analyze_reports([_report(("t", FAILED, 1)), _report(("t", PASSED, 1))])
        self.assertEqual(report.tests[0].classification, FLAKY)

    def test_skipped_runs_are_excluded(self) -> None:
        steady = self.by_id["pkg.T.steady"]
        self.assertEqual(steady.outcomes, (PASSED, PASSED, SKIPPED, PASSED))
        self.assertEqual((steady.passes, steady.skipped), (3, 1))
        self.assertEqual(steady.pass_rate, Fraction(1))
        self.assertEqual(steady.duration_p95, 10.0)
        self.assertEqual(self.report.skipped_only, ("pkg.T.ghost",))
        self.assertNotIn("pkg.T.ghost", self.by_id)

    def test_exact_pass_rates_and_p95(self) -> None:
        self.assertEqual(self.by_id["pkg.T.flip"].pass_rate, Fraction(1, 2))
        self.assertEqual(self.by_id["pkg.T.broken"].pass_rate, Fraction(0))
        self.assertEqual(self.by_id["pkg.T.regress"].duration_p95, 6.0)
        runs = [_report(("t", PASSED, seconds)) for seconds in range(1, 21)]
        self.assertEqual(analyze_reports(runs).tests[0].duration_p95, 19.0)

    def test_ranking_by_flakiness_then_failures(self) -> None:
        self.assertEqual(
            [h.identifier for h in self.report.tests],
            ["pkg.T.flip", "pkg.T.regress", "pkg.T.broken", "pkg.T.steady"],
        )


class RenderTest(unittest.TestCase):
    def test_json_is_deterministic_and_sorted(self) -> None:
        runs = [
            _report(("b", PASSED, 1), ("a", FAILED, 1)),
            _report(("a", PASSED, 1), ("b", PASSED, 1)),
        ]
        first = render_json(analyze_reports(runs))
        self.assertEqual(first, render_json(analyze_reports(runs)))
        payload = json.loads(first)
        self.assertEqual(list(payload), sorted(payload))
        top = payload["tests"][0]
        self.assertEqual(list(top), sorted(top))
        self.assertEqual(top["identifier"], "pkg.T.a")
        self.assertEqual(top["pass_rate"], "1/2")
        self.assertEqual(top["rank"], 1)

    def test_markdown_table(self) -> None:
        report = analyze_reports(
            [_report(("x|y", PASSED, 0.25), ("z", SKIPPED, 0)),
             _report(("x|y", FAILED, 0.5))]
        )
        lines = render_markdown(report).splitlines()
        self.assertEqual(lines[0].split(" | ")[1], "Test")
        self.assertEqual(
            lines[2],
            "| 1 | pkg.T.x\\|y | newly_regressed | 1/2 (50.00%) | 1 | 1 | 0.500 |",
        )
        self.assertEqual(lines[-1], "Skipped in every run: pkg.T.z")


if __name__ == "__main__":
    unittest.main()
