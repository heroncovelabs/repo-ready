import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d27o10c_057 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    JUnitParseError,
    analyze_reports,
    parse_junit_xml,
    to_json,
    to_markdown,
)


def _report(outcomes: dict[str, str], time: str = "1.0") -> str:
    """Build a JUnit XML report from ``{name: status}``."""
    cases = []
    for name, status in outcomes.items():
        child = {
            PASSED: "",
            FAILED: "<failure message='boom'/>",
            SKIPPED: "<skipped/>",
        }[status]
        cases.append(
            f'<testcase classname="pkg" name="{name}" time="{time}">{child}</testcase>'
        )
    return (
        '<?xml version="1.0"?><testsuites><testsuite name="s">'
        + "".join(cases)
        + "</testsuite></testsuites>"
    )


def _by_id(report):
    return {stats.identifier: stats for stats in report.tests}


class TestParse(unittest.TestCase):
    def test_statuses_and_durations(self) -> None:
        xml = (
            "<testsuites><testsuite>"
            '<testcase classname="a" name="ok" time="0.5"/>'
            '<testcase classname="a" name="bad"><error/></testcase>'
            '<testcase name="skip"><skipped/></testcase>'
            "</testsuite></testsuites>"
        )
        results = parse_junit_xml(xml)
        self.assertEqual(results["a.ok"].status, PASSED)
        self.assertEqual(results["a.ok"].duration, 0.5)
        self.assertEqual(results["a.bad"].status, FAILED)
        self.assertIsNone(results["a.bad"].duration)
        self.assertEqual(results["skip"].status, SKIPPED)

    def test_bare_testsuite_root(self) -> None:
        results = parse_junit_xml('<testsuite><testcase name="t"/></testsuite>')
        self.assertEqual(list(results), ["t"])

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_xml(""), {})
        self.assertEqual(parse_junit_xml("<testsuites/>"), {})
        self.assertEqual(
            parse_junit_xml('<testsuites><testsuite name="e" tests="0"/></testsuites>'),
            {},
        )

    def test_duplicate_cases_merge_worst_outcome(self) -> None:
        xml = (
            "<testsuite>"
            '<testcase name="t" time="1"/>'
            '<testcase name="t" time="2"><failure/></testcase>'
            "</testsuite>"
        )
        case = parse_junit_xml(xml)["t"]
        self.assertEqual(case.status, FAILED)
        self.assertEqual(case.duration, 3.0)

    def test_rejects_entity_payloads(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE x [<!ENTITY a "aaaa">]>'
            "<testsuites>&a;</testsuites>",
            "<!doctype testsuites><testsuites/>",
            '<testsuites><!ENTITY a "x"></testsuites>',
            '<!-- c --><!DOCTYPE x SYSTEM "file:///etc/passwd"><testsuites/>',
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaises(JUnitParseError):
                    parse_junit_xml(payload)

    def test_rejects_malformed_and_invalid_input(self) -> None:
        payloads = [
            "<testsuites>",
            "<html/>",
            '<testsuite><testcase name="t" time="-1"/></testsuite>',
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaises(JUnitParseError):
                    parse_junit_xml(payload)
        with self.assertRaises(TypeError):
            parse_junit_xml(b"<testsuites/>")  # type: ignore[arg-type]


class TestClassification(unittest.TestCase):
    def test_multi_run_transitions(self) -> None:
        runs = [
            {"stable": PASSED, "broken": FAILED, "regress": PASSED, "flip": PASSED, "fixed": FAILED},
            {"stable": PASSED, "broken": FAILED, "regress": PASSED, "flip": FAILED, "fixed": FAILED},
            {"stable": PASSED, "broken": FAILED, "regress": FAILED, "flip": PASSED, "fixed": PASSED},
            {"stable": PASSED, "broken": FAILED, "regress": FAILED, "flip": FAILED, "fixed": PASSED},
        ]
        names = runs[0]
        report = analyze_reports(
            [_report({name: run[name] for name in names}) for run in runs]
        )
        stats = _by_id(report)
        self.assertEqual(stats["pkg.stable"].classification, STABLE_PASS)
        self.assertEqual(stats["pkg.broken"].classification, STABLE_FAIL)
        self.assertEqual(stats["pkg.regress"].classification, NEWLY_REGRESSED)
        self.assertEqual(stats["pkg.flip"].classification, FLAKY)
        self.assertEqual(stats["pkg.fixed"].classification, FLAKY)

        self.assertEqual(stats["pkg.stable"].pass_rate, Fraction(1))
        self.assertEqual(stats["pkg.regress"].pass_rate, Fraction(1, 2))
        self.assertEqual(stats["pkg.flip"].flakiness, Fraction(1))
        self.assertEqual(stats["pkg.regress"].flakiness, Fraction(1, 3))
        self.assertEqual(stats["pkg.broken"].failures, 4)

        ranked = [s.identifier for s in report.tests]
        self.assertEqual(
            ranked,
            ["pkg.flip", "pkg.fixed", "pkg.regress", "pkg.broken", "pkg.stable"],
        )

    def test_skipped_and_missing_runs_are_ignored(self) -> None:
        report = analyze_reports(
            [
                _report({"t": PASSED, "never": SKIPPED}),
                _report({"t": SKIPPED, "never": SKIPPED}),
                _report({"never": SKIPPED}),
                _report({"t": FAILED, "never": SKIPPED}),
            ]
        )
        stats = _by_id(report)["pkg.t"]
        self.assertEqual(stats.classification, NEWLY_REGRESSED)
        self.assertEqual(stats.pass_rate, Fraction(1, 2))
        self.assertEqual(stats.skips, 1)
        self.assertEqual(stats.history, (PASSED, SKIPPED, "missing", FAILED))
        self.assertEqual(report.never_executed, ("pkg.never",))
        self.assertNotIn("pkg.never", _by_id(report))

    def test_duration_p95_nearest_rank(self) -> None:
        runs = [_report({"t": PASSED}, time=str(i)) for i in range(1, 21)]
        runs.append(_report({"t": SKIPPED}, time="999"))
        stats = _by_id(analyze_reports(runs))["pkg.t"]
        self.assertEqual(stats.duration_p95, 19.0)

    def test_empty_runs(self) -> None:
        report = analyze_reports(["<testsuites/>", ""])
        self.assertEqual(report.run_count, 2)
        self.assertEqual(report.tests, ())
        self.assertEqual(json.loads(to_json(report))["tests"], [])


class TestRendering(unittest.TestCase):
    def setUp(self) -> None:
        self.reports = [
            _report({"b": PASSED, "a": FAILED, "c|pipe": PASSED}),
            _report({"b": FAILED, "a": FAILED, "c|pipe": PASSED}),
            _report({"b": PASSED, "a": FAILED, "c|pipe": PASSED}),
        ]

    def test_json_is_deterministic_and_sorted(self) -> None:
        first = to_json(analyze_reports(self.reports))
        second = to_json(analyze_reports(list(self.reports)))
        self.assertEqual(first, second)
        payload = json.loads(first)
        self.assertEqual(first, json.dumps(payload, indent=2, sort_keys=True) + "\n")
        self.assertEqual(
            [(t["rank"], t["id"]) for t in payload["tests"]],
            [(1, "pkg.b"), (2, "pkg.a"), (3, "pkg.c|pipe")],
        )
        self.assertEqual(payload["tests"][0]["pass_rate"], "2/3")
        self.assertEqual(payload["tests"][0]["classification"], FLAKY)

    def test_markdown_table(self) -> None:
        markdown = to_markdown(analyze_reports(self.reports))
        lines = markdown.splitlines()
        self.assertEqual(lines[0], "# Flaky test triage (3 runs)")
        self.assertTrue(lines[2].startswith("| Rank | Test | Classification"))
        self.assertEqual(lines[4], "| 1 | pkg.b | flaky | 2/3 | 1 | 1 | 1.000 |")
        self.assertEqual(lines[5], "| 2 | pkg.a | stable_fail | 0 | 3 | 0 | 1.000 |")
        self.assertIn("pkg.c\\|pipe", lines[6])


if __name__ == "__main__":
    unittest.main()
