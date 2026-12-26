import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d26o8a_007 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    UnsafeXMLError,
    analyze_reports,
    classify,
    duration_p95,
    parse_junit_xml,
    to_json,
    to_markdown,
)


def _report(**cases: str) -> str:
    """Build a JUnit document; values are ``status`` or ``status:time``."""
    body = []
    for name, spec in cases.items():
        status, _, time = spec.partition(":")
        child = {"pass": "", "fail": "<failure/>", "error": "<error/>", "skip": "<skipped/>"}[status]
        body.append(f'<testcase classname="pkg" name="{name}" time="{time or 0}">{child}</testcase>')
    return f'<testsuites><testsuite name="s">{"".join(body)}</testsuite></testsuites>'


class TestParse(unittest.TestCase):
    def test_statuses_and_durations(self) -> None:
        results = parse_junit_xml(_report(b="fail:1.5", a="pass:0.25", c="skip", d="error"))
        self.assertEqual(
            [(r.test_id, r.status, r.duration) for r in results],
            [
                ("pkg.a", PASSED, 0.25),
                ("pkg.b", FAILED, 1.5),
                ("pkg.c", SKIPPED, 0.0),
                ("pkg.d", FAILED, 0.0),
            ],
        )

    def test_bare_testsuite_root_and_missing_classname(self) -> None:
        results = parse_junit_xml('<testsuite><testcase name="t" time="bogus"/></testsuite>')
        self.assertEqual([(r.test_id, r.status, r.duration) for r in results], [("t", PASSED, 0.0)])

    def test_duplicate_case_keeps_worst_status(self) -> None:
        xml = (
            "<testsuite>"
            '<testcase name="t" time="1"/>'
            '<testcase name="t" time="2"><failure/></testcase>'
            "</testsuite>"
        )
        [result] = parse_junit_xml(xml)
        self.assertEqual((result.status, result.duration), (FAILED, 3.0))

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), [])
        self.assertEqual(parse_junit_xml('<testsuites><testsuite name="e"/></testsuites>'), [])

    def test_rejects_entity_payloads(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE t [<!ENTITY x "boom">]><testsuites>&x;</testsuites>',
            '<!DOCTYPE t SYSTEM "file:///etc/passwd"><testsuites/>',
            '<!-- c --><!doctype t><testsuites/>',
            b'<!ENTITY x "y"><testsuites/>',
            '<?xml version="1.0" encoding="utf-16"?><!DOCTYPE t [<!ENTITY x "boom">]>'
            '<testsuites><testsuite><testcase name="&x;"/></testsuite></testsuites>'.encode("utf-16"),
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaises(UnsafeXMLError):
                    parse_junit_xml(payload)

    def test_rejects_malformed_and_foreign_roots(self) -> None:
        with self.assertRaises(ValueError):
            parse_junit_xml("<testsuites>")
        with self.assertRaises(ValueError):
            parse_junit_xml("<html/>")


class TestClassify(unittest.TestCase):
    def test_transitions(self) -> None:
        cases = {
            (PASSED, PASSED): STABLE_PASS,
            (FAILED, FAILED): STABLE_FAIL,
            (PASSED, PASSED, FAILED): NEWLY_REGRESSED,
            (PASSED, FAILED, FAILED): NEWLY_REGRESSED,
            (FAILED, PASSED): FLAKY,
            (PASSED, FAILED, PASSED): FLAKY,
            (PASSED, FAILED, PASSED, FAILED): FLAKY,
        }
        for outcomes, expected in cases.items():
            with self.subTest(outcomes=outcomes):
                self.assertEqual(classify(outcomes), expected)

    def test_requires_executed_outcomes(self) -> None:
        with self.assertRaises(ValueError):
            classify(())

    def test_duration_p95_nearest_rank(self) -> None:
        self.assertEqual(duration_p95([]), 0.0)
        self.assertEqual(duration_p95([3.0]), 3.0)
        self.assertEqual(duration_p95([float(i) for i in range(20, 0, -1)]), 19.0)
        self.assertEqual(duration_p95([float(i) for i in range(1, 22)]), 20.0)


class TestAggregate(unittest.TestCase):
    def setUp(self) -> None:
        self.runs = [
            _report(stable="pass:1", flaky="pass:1", regress="pass:2", broken="fail", skippy="skip", gone="skip"),
            _report(stable="pass:2", flaky="fail:3", regress="pass:2", broken="fail", skippy="pass:4", gone="skip"),
            _report(stable="pass:3", flaky="pass:5", regress="fail:9", broken="fail", skippy="fail:1"),
        ]
        self.report = analyze_reports(self.runs)

    def test_multi_run_classification(self) -> None:
        by_id = {t.test_id: t for t in self.report.tests}
        self.assertEqual(
            {test_id: t.classification for test_id, t in by_id.items()},
            {
                "pkg.stable": STABLE_PASS,
                "pkg.flaky": FLAKY,
                "pkg.regress": NEWLY_REGRESSED,
                "pkg.broken": STABLE_FAIL,
                "pkg.skippy": NEWLY_REGRESSED,
            },
        )
        self.assertEqual(by_id["pkg.flaky"].pass_rate, Fraction(2, 3))
        self.assertEqual(by_id["pkg.flaky"].flips, 2)
        self.assertEqual(by_id["pkg.flaky"].duration_p95, 5.0)
        self.assertEqual(by_id["pkg.broken"].pass_rate, Fraction(0))

    def test_skipped_outcomes_excluded_from_pass_rate(self) -> None:
        skippy = next(t for t in self.report.tests if t.test_id == "pkg.skippy")
        self.assertEqual(skippy.outcomes, (SKIPPED, PASSED, FAILED))
        self.assertEqual((skippy.passes, skippy.failures, skippy.skipped), (1, 1, 1))
        self.assertEqual(skippy.pass_rate, Fraction(1, 2))
        self.assertEqual(skippy.duration_p95, 4.0)
        self.assertEqual(self.report.skipped_only, ("pkg.gone",))

    def test_ranking_by_flakiness_then_failures(self) -> None:
        self.assertEqual(
            [t.test_id for t in self.report.tests],
            ["pkg.flaky", "pkg.skippy", "pkg.regress", "pkg.broken", "pkg.stable"],
        )

    def test_empty_runs(self) -> None:
        report = analyze_reports(["<testsuites/>", "<testsuites/>"])
        self.assertEqual((report.run_count, report.tests, report.skipped_only), (2, (), ()))
        self.assertIn("_no executed tests_", to_markdown(report))
        self.assertEqual(json.loads(to_json(report)), {"run_count": 2, "skipped_only": [], "tests": []})


class TestRender(unittest.TestCase):
    def test_json_is_deterministic_and_sorted(self) -> None:
        runs = [_report(b="pass", a="fail"), _report(a="pass", b="pass")]
        output = to_json(analyze_reports(runs))
        self.assertEqual(output, to_json(analyze_reports(list(runs))))
        payload = json.loads(output)
        self.assertEqual([t["test_id"] for t in payload["tests"]], ["pkg.a", "pkg.b"])
        self.assertEqual(payload["tests"][0]["pass_rate"], "1/2")
        self.assertEqual(payload["tests"][0]["classification"], FLAKY)
        self.assertEqual(output, json.dumps(payload, indent=2, sort_keys=True) + "\n")

    def test_markdown_table(self) -> None:
        runs = [
            '<testsuite><testcase name="a|b" time="0.5"/></testsuite>',
            '<testsuite><testcase name="a|b" time="1.25"><failure/></testcase></testsuite>',
        ]
        markdown = to_markdown(analyze_reports(runs))
        self.assertIn("| 1 | a\\|b | newly_regressed | 1/2 | 1 | 1 | 0 | 1.250 |", markdown)
        self.assertTrue(markdown.startswith("# Flaky test triage (2 runs)\n"))


if __name__ == "__main__":
    unittest.main()
