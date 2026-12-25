import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d25o4_095 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    analyze_junit_runs,
    parse_junit_run,
    render_json,
    render_markdown,
)


def _report(cases: dict[str, str], durations: dict[str, str] | None = None) -> str:
    """Build a JUnit document; ``cases`` maps test name to pass/fail/skip."""
    durations = durations or {}
    children = {"pass": "", "fail": "<failure/>", "skip": "<skipped/>"}
    body = "".join(
        f'<testcase classname="pkg" name="{name}" time="{durations.get(name, "0.1")}">'
        f"{children[outcome]}</testcase>"
        for name, outcome in cases.items()
    )
    return f'<?xml version="1.0"?><testsuites><testsuite name="s">{body}</testsuite></testsuites>'


class ParseTests(unittest.TestCase):
    def test_parses_statuses_and_durations(self) -> None:
        xml = (
            "<testsuite>"
            '<testcase classname="a" name="ok" time="1.5"/>'
            '<testcase classname="a" name="bad"><error/></testcase>'
            '<testcase name="skip"><skipped/></testcase>'
            "</testsuite>"
        )
        results = parse_junit_run(xml)
        self.assertEqual(results["a.ok"].status, PASSED)
        self.assertEqual(results["a.ok"].duration, 1.5)
        self.assertEqual(results["a.bad"].status, FAILED)
        self.assertEqual(results["a.bad"].duration, 0.0)
        self.assertEqual(results["skip"].status, SKIPPED)

    def test_duplicate_case_keeps_most_severe_outcome(self) -> None:
        xml = (
            "<testsuites>"
            '<testsuite><testcase classname="a" name="t" time="1"><failure/></testcase></testsuite>'
            '<testsuite><testcase classname="a" name="t" time="2"/></testsuite>'
            "</testsuites>"
        )
        result = parse_junit_run(xml)["a.t"]
        self.assertEqual((result.status, result.duration), (FAILED, 2.0))

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_run("<testsuites/>"), {})
        self.assertEqual(parse_junit_run('<testsuite tests="0"></testsuite>'), {})
        report = analyze_junit_runs(["<testsuites/>", "<testsuite/>"])
        self.assertEqual((report.run_count, report.tests, report.skipped_only), (2, (), ()))
        self.assertIn("_no executed tests_", render_markdown(report))

    def test_rejects_doctype_and_entity_payloads(self) -> None:
        payloads = [
            '<!DOCTYPE t [<!ENTITY x "boom">]><testsuites>&x;</testsuites>',
            '<?xml version="1.0"?>\n<!doctype testsuites SYSTEM "file:///etc/passwd"><testsuites/>',
            '<testsuites><!ENTITY x "boom"></testsuites>',
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaisesRegex(ValueError, "DOCTYPE or ENTITY"):
                    parse_junit_run(payload)

    def test_rejects_malformed_and_unexpected_input(self) -> None:
        for payload in ["", "<testsuites>", "<html/>", '<testsuite><testcase time="x"/></testsuite>']:
            with self.subTest(payload=payload):
                with self.assertRaises(ValueError):
                    parse_junit_run(payload)
        with self.assertRaises(TypeError):
            parse_junit_run(b"<testsuites/>")  # type: ignore[arg-type]


class ClassificationTests(unittest.TestCase):
    def setUp(self) -> None:
        runs = [
            {"steady": "pass", "broken": "fail", "regress": "pass", "flap": "pass", "fixed": "fail"},
            {"steady": "pass", "broken": "fail", "regress": "pass", "flap": "fail", "fixed": "pass"},
            {"steady": "pass", "broken": "fail", "regress": "fail", "flap": "pass", "fixed": "pass"},
            {"steady": "pass", "broken": "fail", "regress": "fail", "flap": "fail", "fixed": "pass"},
        ]
        self.report = analyze_junit_runs([_report(run) for run in runs])
        self.by_name = {test.identifier: test for test in self.report.tests}

    def test_multi_run_transitions(self) -> None:
        expected = {
            "pkg.steady": (STABLE_PASS, 0),
            "pkg.broken": (STABLE_FAIL, 0),
            "pkg.regress": (NEWLY_REGRESSED, 1),
            "pkg.flap": (FLAKY, 3),
            "pkg.fixed": (FLAKY, 1),
        }
        actual = {
            name: (test.classification, test.transitions) for name, test in self.by_name.items()
        }
        self.assertEqual(actual, expected)

    def test_exact_pass_rates(self) -> None:
        self.assertEqual(self.by_name["pkg.steady"].pass_rate, Fraction(1))
        self.assertEqual(self.by_name["pkg.broken"].pass_rate, Fraction(0))
        self.assertEqual(self.by_name["pkg.fixed"].pass_rate, Fraction(3, 4))

    def test_ranking_by_flakiness_then_failures(self) -> None:
        order = [test.identifier for test in self.report.tests]
        self.assertEqual(
            order, ["pkg.flap", "pkg.regress", "pkg.fixed", "pkg.broken", "pkg.steady"]
        )

    def test_skipped_and_absent_runs_are_ignored(self) -> None:
        runs = [
            _report({"a": "pass", "never": "skip"}),
            _report({"a": "skip", "never": "skip"}),
            _report({"never": "skip"}),
            _report({"a": "fail", "never": "skip"}),
        ]
        report = analyze_junit_runs(runs)
        (test,) = report.tests
        self.assertEqual(test.classification, NEWLY_REGRESSED)
        self.assertEqual(test.history, (PASSED, SKIPPED, SKIPPED, FAILED))
        self.assertEqual((test.passed, test.failed, test.skipped), (1, 1, 2))
        self.assertEqual(test.pass_rate, Fraction(1, 2))
        self.assertEqual(report.skipped_only, ("pkg.never",))
        self.assertIn("`pkg.never`", render_markdown(report))

    def test_duration_p95_nearest_rank(self) -> None:
        times = ["1", "2", "3", "4", "5", "6", "7", "8", "9", "10",
                 "11", "12", "13", "14", "15", "16", "17", "18", "19", "100"]
        runs = [_report({"t": "pass"}, {"t": value}) for value in times]
        runs.append(_report({"t": "skip"}, {"t": "999"}))
        (test,) = analyze_junit_runs(runs).tests
        self.assertEqual(test.duration_p95, 19.0)


class RenderTests(unittest.TestCase):
    def test_json_is_sorted_and_deterministic(self) -> None:
        runs = [_report({"b": "pass", "a": "pass"}), _report({"a": "fail", "b": "pass"})]
        reordered = [_report({"a": "pass", "b": "pass"}), _report({"b": "pass", "a": "fail"})]
        first = render_json(analyze_junit_runs(runs))
        second = render_json(analyze_junit_runs(reordered))
        self.assertEqual(first, second)
        payload = json.loads(first)
        self.assertEqual(list(payload), sorted(payload))
        self.assertEqual([t["identifier"] for t in payload["tests"]], ["pkg.a", "pkg.b"])
        self.assertEqual(payload["tests"][0]["pass_rate"], "1/2")
        self.assertEqual(payload["tests"][0]["classification"], NEWLY_REGRESSED)
        self.assertEqual(payload["tests"][0]["rank"], 1)

    def test_markdown_table(self) -> None:
        xml = '<testsuite><testcase classname="a|b" name="t" time="0.25"/></testsuite>'
        markdown = render_markdown(analyze_junit_runs([xml, xml, xml]))
        self.assertTrue(markdown.startswith("# Flaky test triage (3 runs)\n"))
        self.assertIn("| 1 | a\\|b.t | stable_pass | 3/3 (100.0%) | 0 | 0 | 0.250 |", markdown)


if __name__ == "__main__":
    unittest.main()
