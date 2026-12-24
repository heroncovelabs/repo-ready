import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d24a6_200 import (
    FAILED,
    FLAKY,
    NEVER_EXECUTED,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    CaseResult,
    analyze_junit_runs,
    parse_junit_run,
    render_json,
    render_markdown,
)


def _report(*cases: tuple[str, str, str]) -> str:
    """Build a JUnit report from ``(name, status, time)`` tuples."""
    body = {
        PASSED: "",
        FAILED: "<failure message='boom'/>",
        SKIPPED: "<skipped/>",
    }
    testcases = "".join(
        f"<testcase classname='pkg' name='{name}' time='{time}'>{body[status]}</testcase>"
        for name, status, time in cases
    )
    return f"<testsuites><testsuite name='s'>{testcases}</testsuite></testsuites>"


class ParseJunitRunTests(unittest.TestCase):
    def test_parses_statuses_and_durations(self) -> None:
        xml = (
            "<?xml version='1.0'?><testsuite name='s'>"
            "<testcase classname='a.B' name='ok' time='0.5'/>"
            "<testcase classname='a.B' name='bad' time='x'><error/></testcase>"
            "<testcase name='skip'><skipped/></testcase>"
            "</testsuite>"
        )
        self.assertEqual(
            parse_junit_run(xml),
            (
                CaseResult("a.B.ok", PASSED, 0.5),
                CaseResult("a.B.bad", FAILED, None),
                CaseResult("skip", SKIPPED, None),
            ),
        )

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_run("<testsuites/>"), ())
        self.assertEqual(parse_junit_run("<testsuite tests='0'></testsuite>"), ())
        self.assertEqual(analyze_junit_runs(["<testsuites/>", "<testsuites/>"]), ())
        self.assertEqual(json.loads(render_json(())), {"tests": []})
        self.assertEqual(len(render_markdown(()).splitlines()), 2)

    def test_rejects_entity_declarations(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE t [<!ENTITY x "y">]><testsuites>&x;</testsuites>',
            '<!doctype testsuites SYSTEM "file:///etc/passwd"><testsuites/>',
            '<testsuites><!ENTITY x "y"></testsuites>',
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaisesRegex(ValueError, "DOCTYPE or ENTITY"):
                    parse_junit_run(payload)

    def test_rejects_malformed_and_unexpected_input(self) -> None:
        with self.assertRaisesRegex(ValueError, "malformed"):
            parse_junit_run("<testsuites>")
        with self.assertRaisesRegex(ValueError, "root"):
            parse_junit_run("<html/>")
        with self.assertRaises(TypeError):
            parse_junit_run(b"<testsuites/>")  # type: ignore[arg-type]


class ClassifyRunsTests(unittest.TestCase):
    def setUp(self) -> None:
        runs = [
            _report(
                ("steady", PASSED, "1"),
                ("broken", FAILED, "2"),
                ("regress", PASSED, "1"),
                ("flip", PASSED, "1"),
                ("fixed", FAILED, "1"),
                ("ignored", SKIPPED, "0"),
            ),
            _report(
                ("steady", SKIPPED, "0"),
                ("broken", FAILED, "4"),
                ("regress", PASSED, "1"),
                ("flip", FAILED, "3"),
                ("fixed", PASSED, "1"),
                ("ignored", SKIPPED, "0"),
            ),
            _report(
                ("steady", PASSED, "3"),
                ("broken", FAILED, "6"),
                ("regress", FAILED, "5"),
                ("flip", PASSED, "2"),
                ("fixed", PASSED, "1"),
            ),
        ]
        self.summaries = analyze_junit_runs(runs)
        self.by_id = {s.identifier: s for s in self.summaries}

    def test_multi_run_transitions(self) -> None:
        expected = {
            "pkg.steady": (STABLE_PASS, 0),
            "pkg.broken": (STABLE_FAIL, 0),
            "pkg.regress": (NEWLY_REGRESSED, 1),
            "pkg.flip": (FLAKY, 2),
            "pkg.fixed": (FLAKY, 1),
            "pkg.ignored": (NEVER_EXECUTED, 0),
        }
        actual = {
            ident: (s.classification, s.transitions) for ident, s in self.by_id.items()
        }
        self.assertEqual(actual, expected)
        self.assertEqual(self.by_id["pkg.flip"].outcomes, (PASSED, FAILED, PASSED))

    def test_pass_rates_and_p95(self) -> None:
        self.assertEqual(self.by_id["pkg.flip"].pass_rate, Fraction(2, 3))
        self.assertEqual(self.by_id["pkg.broken"].pass_rate, Fraction(0))
        self.assertEqual(self.by_id["pkg.broken"].duration_p95, 6.0)
        self.assertIsNone(self.by_id["pkg.ignored"].pass_rate)

    def test_skipped_runs_excluded_from_pass_rate(self) -> None:
        steady = self.by_id["pkg.steady"]
        self.assertEqual((steady.passed, steady.failed, steady.skipped), (2, 0, 1))
        self.assertEqual(steady.pass_rate, Fraction(1))
        ignored = self.by_id["pkg.ignored"]
        self.assertEqual((ignored.passed, ignored.failed, ignored.skipped), (0, 0, 2))

    def test_ranked_by_flakiness_then_failures(self) -> None:
        self.assertEqual(
            [s.identifier for s in self.summaries],
            [
                "pkg.flip",
                "pkg.fixed",
                "pkg.regress",
                "pkg.broken",
                "pkg.ignored",
                "pkg.steady",
            ],
        )

    def test_render_is_deterministic(self) -> None:
        output = render_json(self.summaries)
        self.assertEqual(output, render_json(self.summaries))
        tests = json.loads(output)["tests"]
        self.assertEqual(tests[0]["identifier"], "pkg.flip")
        self.assertEqual(tests[0]["pass_rate"], "2/3")
        self.assertEqual(list(tests[0]), sorted(tests[0]))

        markdown = render_markdown(self.summaries).splitlines()
        self.assertEqual(len(markdown), 2 + len(self.summaries))
        self.assertEqual(
            markdown[2], "| 1 | pkg.flip | flaky | 66.67% | 2 | 1 | 0 | 2 | 3.000 |"
        )
        self.assertIn("| n/a |", markdown[6])


if __name__ == "__main__":
    unittest.main()
