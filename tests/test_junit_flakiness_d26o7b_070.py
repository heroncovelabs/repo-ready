import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d26o7b_070 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    analyze_junit_reports,
    parse_junit_xml,
    render_json,
    render_markdown,
)

PASS = '<testcase classname="{cls}" name="{name}" time="{time}"/>'
FAIL = '<testcase classname="{cls}" name="{name}" time="{time}"><failure/></testcase>'
ERROR = '<testcase classname="{cls}" name="{name}" time="{time}"><error/></testcase>'
SKIP = '<testcase classname="{cls}" name="{name}" time="{time}"><skipped/></testcase>'


def suite(*cases: str) -> str:
    return '<testsuites><testsuite name="s">' + "".join(cases) + "</testsuite></testsuites>"


def case(template: str, name: str, time: str = "1.0", cls: str = "pkg") -> str:
    return template.format(cls=cls, name=name, time=time)


class ParseJunitXmlTests(unittest.TestCase):
    def test_parses_statuses_and_durations(self) -> None:
        results = parse_junit_xml(
            suite(
                case(PASS, "a", "0.5"),
                case(FAIL, "b"),
                case(ERROR, "c"),
                case(SKIP, "d"),
            )
        )
        self.assertEqual(
            [(r.identifier, r.status) for r in results],
            [("pkg.a", PASSED), ("pkg.b", FAILED), ("pkg.c", FAILED), ("pkg.d", SKIPPED)],
        )
        self.assertEqual(results[0].duration, 0.5)

    def test_single_testsuite_root_and_missing_time(self) -> None:
        results = parse_junit_xml('<testsuite><testcase name="t"/></testsuite>')
        self.assertEqual(results[0].identifier, "t")
        self.assertEqual(results[0].duration, 0.0)

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), ())
        self.assertEqual(parse_junit_xml('<testsuite name="empty" tests="0"/>'), ())

    def test_rejects_entity_and_doctype_payloads(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE t [<!ENTITY x "boom">]>'
            "<testsuites>&x;</testsuites>",
            '<!DOCTYPE testsuites SYSTEM "file:///etc/passwd"><testsuites/>',
            "<testsuites><!-- <!ENTITY y 'z'> --></testsuites>",
            "<testsuites><![CDATA[<!doctype x>]]></testsuites>",
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaisesRegex(ValueError, "DOCTYPE or ENTITY"):
                    parse_junit_xml(payload)

    def test_rejects_malformed_and_unexpected_input(self) -> None:
        for payload in ["", "<testsuites>", "<html/>"]:
            with self.subTest(payload=payload):
                with self.assertRaises(ValueError):
                    parse_junit_xml(payload)
        with self.assertRaises(ValueError):
            parse_junit_xml(suite(case(PASS, "a", "fast")))
        with self.assertRaises(ValueError):
            parse_junit_xml(suite(case(PASS, "a", "-1")))
        with self.assertRaises(TypeError):
            parse_junit_xml(b"<testsuites/>")  # type: ignore[arg-type]


class AnalyzeRunsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.runs = [
            suite(
                case(PASS, "stable", "1"),
                case(FAIL, "broken"),
                case(PASS, "flaky", "1"),
                case(PASS, "regressed"),
                case(SKIP, "ignored"),
            ),
            suite(
                case(PASS, "stable", "2"),
                case(FAIL, "broken"),
                case(FAIL, "flaky", "2"),
                case(PASS, "regressed"),
                case(SKIP, "ignored"),
            ),
            suite(
                case(PASS, "stable", "3"),
                case(FAIL, "broken"),
                case(SKIP, "flaky"),
                case(FAIL, "regressed"),
            ),
            suite(
                case(PASS, "stable", "10"),
                case(ERROR, "broken"),
                case(PASS, "flaky", "4"),
                case(FAIL, "regressed"),
            ),
        ]
        self.report = analyze_junit_reports(self.runs)
        self.by_id = {test.identifier: test for test in self.report.tests}

    def test_multi_run_transitions(self) -> None:
        self.assertEqual(self.by_id["pkg.stable"].classification, STABLE_PASS)
        self.assertEqual(self.by_id["pkg.broken"].classification, STABLE_FAIL)
        self.assertEqual(self.by_id["pkg.flaky"].classification, FLAKY)
        self.assertEqual(self.by_id["pkg.regressed"].classification, NEWLY_REGRESSED)
        self.assertEqual(self.by_id["pkg.flaky"].flips, 2)
        self.assertEqual(self.by_id["pkg.regressed"].flips, 1)

    def test_recovered_failure_is_flaky(self) -> None:
        runs = [suite(case(FAIL, "t")), suite(case(PASS, "t"))]
        self.assertEqual(analyze_junit_reports(runs).tests[0].classification, FLAKY)

    def test_skipped_runs_excluded_from_rates(self) -> None:
        flaky = self.by_id["pkg.flaky"]
        self.assertEqual((flaky.passes, flaky.failures, flaky.skips), (2, 1, 1))
        self.assertEqual(flaky.pass_rate, Fraction(2, 3))
        self.assertEqual(flaky.flakiness, Fraction(1))
        self.assertEqual(flaky.history, (PASSED, FAILED, SKIPPED, PASSED))
        self.assertEqual(self.report.skipped_only, ("pkg.ignored",))
        self.assertNotIn("pkg.ignored", self.by_id)

    def test_exact_pass_rate_and_p95(self) -> None:
        self.assertEqual(self.by_id["pkg.regressed"].pass_rate, Fraction(1, 2))
        self.assertEqual(self.by_id["pkg.stable"].duration_p95, 10.0)
        self.assertEqual(self.by_id["pkg.flaky"].duration_p95, 4.0)

    def test_ranked_by_flakiness_then_failures(self) -> None:
        self.assertEqual(
            [test.identifier for test in self.report.tests],
            ["pkg.flaky", "pkg.regressed", "pkg.broken", "pkg.stable"],
        )

    def test_duplicate_cases_in_one_run_keep_failure(self) -> None:
        report = analyze_junit_reports([suite(case(PASS, "t"), case(FAIL, "t"))])
        self.assertEqual(report.tests[0].history, (FAILED,))

    def test_no_runs_and_empty_suites(self) -> None:
        for runs in ([], ["<testsuites/>", "<testsuite/>"]):
            with self.subTest(runs=runs):
                report = analyze_junit_reports(runs)
                self.assertEqual(report.tests, ())
                self.assertIn("_no executed tests_", render_markdown(report))


class RenderTests(unittest.TestCase):
    def test_json_is_deterministic_and_sorted(self) -> None:
        runs = [
            suite(case(PASS, "b"), case(PASS, "a")),
            suite(case(FAIL, "a"), case(PASS, "b")),
        ]
        first = render_json(analyze_junit_reports(runs))
        second = render_json(analyze_junit_reports(list(runs)))
        self.assertEqual(first, second)
        data = json.loads(first)
        self.assertEqual(list(data), sorted(data))
        self.assertEqual([t["identifier"] for t in data["tests"]], ["pkg.a", "pkg.b"])
        self.assertEqual(data["tests"][0]["classification"], NEWLY_REGRESSED)
        self.assertEqual(data["tests"][0]["pass_rate"], 0.5)
        self.assertEqual(data["summary"][STABLE_PASS], 1)

    def test_markdown_table(self) -> None:
        runs = [
            suite(case(PASS, "x|y", "0.25"), case(SKIP, "s")),
            suite(case(FAIL, "x|y", "0.75"), case(SKIP, "s")),
        ]
        markdown = render_markdown(analyze_junit_reports(runs))
        self.assertIn("# Flaky test triage (2 runs)", markdown)
        self.assertIn(
            "| 1 | pkg.x\\|y | newly_regressed | 1.0000 | 1 | 0.5000 | 0.750 | P F |",
            markdown,
        )
        self.assertIn("- pkg.s", markdown)


if __name__ == "__main__":
    unittest.main()
