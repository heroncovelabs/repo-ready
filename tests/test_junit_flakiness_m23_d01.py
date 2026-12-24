import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_m23_d01 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    JunitFlakinessError,
    TestOutcome,
    analyze_junit_runs,
    classify_runs,
    parse_junit_xml,
    report_to_json,
    report_to_markdown,
)


def junit(*cases: tuple[str, str, float]) -> str:
    """Build a JUnit report from (name, status, time) tuples in class ``pkg.T``."""
    body = {
        PASSED: "",
        FAILED: "<failure message='boom'/>",
        "error": "<error message='crash'/>",
        SKIPPED: "<skipped/>",
    }
    rows = "".join(
        f'<testcase classname="pkg.T" name="{name}" time="{time}">{body[status]}</testcase>'
        for name, status, time in cases
    )
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        f'<testsuites><testsuite name="suite">{rows}</testsuite></testsuites>'
    )


class TestParseJunitXml(unittest.TestCase):
    def test_parses_statuses_and_durations(self) -> None:
        outcomes = parse_junit_xml(
            junit(("a", PASSED, 0.5), ("b", FAILED, 1), ("c", "error", 2), ("d", SKIPPED, 0))
        )
        self.assertEqual(
            outcomes,
            [
                TestOutcome("pkg.T::a", PASSED, 0.5),
                TestOutcome("pkg.T::b", FAILED, 1.0),
                TestOutcome("pkg.T::c", FAILED, 2.0),
                TestOutcome("pkg.T::d", SKIPPED, 0.0),
            ],
        )

    def test_accepts_bare_testsuite_root_and_bytes(self) -> None:
        xml = b'<testsuite name="s"><testcase name="solo"/></testsuite>'
        self.assertEqual(parse_junit_xml(xml), [TestOutcome("solo", PASSED, 0.0)])

    def test_empty_suites_yield_no_outcomes(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), [])
        self.assertEqual(parse_junit_xml('<testsuite name="s" tests="0"></testsuite>'), [])

    def test_rejects_entity_payload(self) -> None:
        payload = (
            '<?xml version="1.0"?>'
            '<!DOCTYPE lolz [<!ENTITY lol "lol"><!ENTITY lol2 "&lol;&lol;&lol;">]>'
            '<testsuites><testsuite><testcase name="&lol2;"/></testsuite></testsuites>'
        )
        with self.assertRaises(JunitFlakinessError):
            parse_junit_xml(payload)
        with self.assertRaises(JunitFlakinessError):
            parse_junit_xml(payload.encode("utf-8"))

    def test_rejects_external_entity_and_lowercase_doctype(self) -> None:
        payload = (
            '<!doctype x [<!entity xxe SYSTEM "file:///etc/passwd">]>'
            "<testsuites>&xxe;</testsuites>"
        )
        with self.assertRaises(JunitFlakinessError):
            parse_junit_xml(payload)

    def test_rejects_malformed_and_foreign_documents(self) -> None:
        for bad in ("<testsuites>", "<html/>", '<testsuite><testcase name="a" time="x"/></testsuite>'):
            with self.subTest(bad=bad), self.assertRaises(JunitFlakinessError):
                parse_junit_xml(bad)

    def test_rejects_duplicate_test_ids_in_one_run(self) -> None:
        with self.assertRaises(JunitFlakinessError):
            parse_junit_xml(junit(("a", PASSED, 0), ("a", FAILED, 0)))


class TestClassifyRuns(unittest.TestCase):
    def setUp(self) -> None:
        self.report = analyze_junit_runs(
            [
                junit(("ok", PASSED, 1), ("bad", FAILED, 1), ("flip", PASSED, 1),
                      ("reg", PASSED, 1), ("skip", SKIPPED, 0), ("fixed", FAILED, 1)),
                junit(("ok", PASSED, 2), ("bad", FAILED, 1), ("flip", FAILED, 2),
                      ("reg", PASSED, 1), ("skip", SKIPPED, 0), ("fixed", PASSED, 1)),
                junit(("ok", SKIPPED, 0), ("bad", "error", 1), ("flip", PASSED, 3),
                      ("reg", FAILED, 4), ("skip", SKIPPED, 0), ("fixed", PASSED, 1)),
                junit(("ok", PASSED, 3), ("bad", FAILED, 1), ("flip", FAILED, 4),
                      ("reg", FAILED, 5), ("skip", SKIPPED, 0), ("fixed", PASSED, 1)),
            ]
        )
        self.by_id = {summary.test_id: summary for summary in self.report.tests}

    def test_multi_run_transitions(self) -> None:
        classes = {test_id: s.classification for test_id, s in self.by_id.items()}
        self.assertEqual(
            classes,
            {
                "pkg.T::ok": STABLE_PASS,
                "pkg.T::bad": STABLE_FAIL,
                "pkg.T::flip": FLAKY,
                "pkg.T::reg": NEWLY_REGRESSED,
                "pkg.T::fixed": FLAKY,
            },
        )
        self.assertEqual(self.by_id["pkg.T::flip"].flips, 3)
        self.assertEqual(self.by_id["pkg.T::reg"].flips, 1)

    def test_exact_pass_rates_and_p95(self) -> None:
        flip = self.by_id["pkg.T::flip"]
        self.assertEqual(flip.pass_rate, Fraction(1, 2))
        self.assertEqual(flip.duration_p95_s, 4.0)
        fixed = self.by_id["pkg.T::fixed"]
        self.assertEqual(fixed.pass_rate, Fraction(3, 4))

    def test_skipped_runs_are_excluded(self) -> None:
        ok = self.by_id["pkg.T::ok"]
        self.assertEqual((ok.passes, ok.failures, ok.skips), (3, 0, 1))
        self.assertEqual(ok.pass_rate, Fraction(1))
        self.assertEqual(ok.duration_p95_s, 3.0)
        self.assertNotIn("pkg.T::skip", self.by_id)
        self.assertEqual(self.report.skipped_only, ("pkg.T::skip",))

    def test_ranked_by_flakiness_then_failures(self) -> None:
        self.assertEqual(
            [summary.test_id for summary in self.report.tests],
            ["pkg.T::flip", "pkg.T::reg", "pkg.T::fixed", "pkg.T::bad", "pkg.T::ok"],
        )

    def test_p95_uses_nearest_rank(self) -> None:
        runs = [[TestOutcome("t", PASSED, float(i))] for i in range(1, 21)]
        (summary,) = classify_runs(runs).tests
        self.assertEqual(summary.duration_p95_s, 19.0)

    def test_empty_runs(self) -> None:
        report = analyze_junit_runs(["<testsuites/>", "<testsuites/>"])
        self.assertEqual((report.runs, report.tests, report.skipped_only), (2, (), ()))
        self.assertIn("_no executed tests_", report_to_markdown(report))
        self.assertEqual(json.loads(report_to_json(report))["tests"], [])


class TestRendering(unittest.TestCase):
    def setUp(self) -> None:
        self.runs = [
            junit(("b", PASSED, 1), ("a", PASSED, 1), ("s", SKIPPED, 0)),
            junit(("a", FAILED, 2), ("b", PASSED, 1), ("s", SKIPPED, 0)),
            junit(("a", PASSED, 3), ("b", FAILED, 1), ("s", SKIPPED, 0)),
        ]

    def test_json_is_deterministic_and_sorted(self) -> None:
        first = report_to_json(analyze_junit_runs(self.runs))
        second = report_to_json(analyze_junit_runs(self.runs))
        self.assertEqual(first, second)
        data = json.loads(first)
        self.assertEqual([t["test_id"] for t in data["tests"]], ["pkg.T::a", "pkg.T::b"])
        self.assertEqual(data["tests"][0]["pass_rate_exact"], "2/3")
        self.assertEqual(data["tests"][0]["pass_rate"], 0.666667)
        self.assertEqual(data["tests"][0]["classification"], FLAKY)
        self.assertEqual(data["tests"][1]["classification"], NEWLY_REGRESSED)
        self.assertEqual(data["skipped_only"], ["pkg.T::s"])
        self.assertEqual(list(data["tests"][0]), sorted(data["tests"][0]))

    def test_markdown_table(self) -> None:
        markdown = report_to_markdown(analyze_junit_runs(self.runs))
        self.assertIn("## Flaky test triage (3 runs)", markdown)
        self.assertIn("| 1 | `pkg.T::a` | flaky | 2/3 (66.67%) | 1 | 2 | 0 | 3.000 |", markdown)
        self.assertIn("| 2 | `pkg.T::b` | newly_regressed | 2/3 (66.67%) | 1 | 1 | 0 | 1.000 |", markdown)
        self.assertIn("- `pkg.T::s`", markdown)

    def test_markdown_escapes_pipes(self) -> None:
        report = classify_runs([[TestOutcome("t[a|b]", PASSED, 0.0)]])
        self.assertIn("`t[a\\|b]`", report_to_markdown(report))


if __name__ == "__main__":
    unittest.main()
