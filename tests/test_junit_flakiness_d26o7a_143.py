import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d26o7a_143 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    JUnitParseError,
    UnsafeXMLError,
    analyze_runs,
    parse_junit_report,
    render_json,
    render_markdown,
)

PASS = '<testcase classname="pkg" name="{name}" time="{time}"/>'
FAIL = '<testcase classname="pkg" name="{name}" time="{time}"><failure message="x"/></testcase>'
ERROR = '<testcase classname="pkg" name="{name}" time="{time}"><error type="E"/></testcase>'
SKIP = '<testcase classname="pkg" name="{name}" time="0"><skipped/></testcase>'


def report(*cases: str) -> str:
    body = "".join(cases)
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        f'<testsuites><testsuite name="unit">{body}</testsuite></testsuites>'
    )


def case(template: str, name: str, time: float = 0.1) -> str:
    return template.format(name=name, time=time)


class ParseJUnitReportTest(unittest.TestCase):
    def test_parses_outcomes_and_durations(self) -> None:
        results = parse_junit_report(
            report(
                case(PASS, "a", 0.5),
                case(FAIL, "b"),
                case(ERROR, "c"),
                case(SKIP, "d"),
            )
        )
        self.assertEqual(
            [(r.test_id, r.outcome) for r in results],
            [("pkg::a", PASSED), ("pkg::b", FAILED), ("pkg::c", FAILED), ("pkg::d", SKIPPED)],
        )
        self.assertEqual(results[0].duration, 0.5)

    def test_accepts_bare_testsuite_and_bytes(self) -> None:
        xml = b'<testsuite name="s"><testcase name="solo" time="1"/></testsuite>'
        (result,) = parse_junit_report(xml)
        self.assertEqual((result.test_id, result.outcome), ("solo", PASSED))

    def test_empty_suite_yields_no_results(self) -> None:
        self.assertEqual(parse_junit_report("<testsuites/>"), ())
        self.assertEqual(parse_junit_report('<testsuite name="empty" tests="0"/>'), ())

    def test_duplicate_testcase_keeps_failure(self) -> None:
        (result,) = parse_junit_report(report(case(PASS, "a"), case(FAIL, "a")))
        self.assertEqual(result.outcome, FAILED)

    def test_rejects_entity_payloads(self) -> None:
        payloads = [
            '<!DOCTYPE t [<!ENTITY x "boom">]><testsuites>&x;</testsuites>',
            '<?xml version="1.0"?><!DOCTYPE testsuites SYSTEM "file:///etc/passwd">'
            "<testsuites/>",
            '<testsuites><!ENTITY x "y"></testsuites>',
            b'<!doctype t><testsuites/>',
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaises(UnsafeXMLError):
                    parse_junit_report(payload)

    def test_allows_comments_and_cdata(self) -> None:
        xml = (
            "<testsuites><!-- note --><testsuite>"
            '<testcase name="a"><system-out><![CDATA[<!DOCTYPE>]]></system-out></testcase>'
            "</testsuite></testsuites>"
        )
        # CDATA containing "<!DOCTYPE" still fails closed.
        with self.assertRaises(UnsafeXMLError):
            parse_junit_report(xml)
        (result,) = parse_junit_report(
            '<testsuites><!-- note --><testsuite><testcase name="a">'
            "<system-out><![CDATA[ok]]></system-out></testcase></testsuite></testsuites>"
        )
        self.assertEqual(result.outcome, PASSED)

    def test_rejects_malformed_documents(self) -> None:
        for xml in ["<testsuites>", "<report/>", '<testsuite><testcase time="1"/></testsuite>',
                    '<testsuite><testcase name="a" time="slow"/></testsuite>']:
            with self.subTest(xml=xml):
                with self.assertRaises(JUnitParseError):
                    parse_junit_report(xml)


class AnalyzeRunsTest(unittest.TestCase):
    def setUp(self) -> None:
        self.runs = [
            report(case(PASS, "stable", 1.0), case(FAIL, "broken"), case(PASS, "flip"),
                   case(PASS, "regress"), case(SKIP, "skipped")),
            report(case(PASS, "stable", 2.0), case(ERROR, "broken"), case(FAIL, "flip"),
                   case(PASS, "regress"), case(SKIP, "skipped")),
            report(case(PASS, "stable", 3.0), case(FAIL, "broken"), case(PASS, "flip"),
                   case(FAIL, "regress"), case(SKIP, "skipped")),
            report(case(SKIP, "stable"), case(FAIL, "broken"), case(FAIL, "flip"),
                   case(FAIL, "regress"), case(SKIP, "skipped")),
        ]
        self.result = analyze_runs(self.runs)
        self.by_id = {s.test_id: s for s in self.result.tests}

    def test_classifies_multi_run_transitions(self) -> None:
        self.assertEqual(self.result.run_count, 4)
        self.assertEqual(
            {test_id: s.status for test_id, s in self.by_id.items()},
            {
                "pkg::stable": STABLE_PASS,
                "pkg::broken": STABLE_FAIL,
                "pkg::flip": FLAKY,
                "pkg::regress": NEWLY_REGRESSED,
            },
        )
        self.assertEqual(self.by_id["pkg::flip"].flips, 3)
        self.assertEqual(self.by_id["pkg::regress"].flips, 1)

    def test_recovery_after_failures_is_flaky(self) -> None:
        result = analyze_runs([report(case(FAIL, "a")), report(case(PASS, "a"))])
        self.assertEqual(result.tests[0].status, FLAKY)

    def test_skipped_runs_are_excluded_from_rates(self) -> None:
        stable = self.by_id["pkg::stable"]
        self.assertEqual((stable.passes, stable.failures, stable.skips), (3, 0, 1))
        self.assertEqual(stable.pass_rate, Fraction(1))
        self.assertEqual(self.result.never_executed, ("pkg::skipped",))
        self.assertNotIn("pkg::skipped", self.by_id)

    def test_exact_pass_rate_and_p95(self) -> None:
        self.assertEqual(self.by_id["pkg::flip"].pass_rate, Fraction(1, 2))
        self.assertEqual(self.by_id["pkg::stable"].duration_p95, 3.0)
        durations = [report(case(PASS, "a", t / 10)) for t in range(1, 21)]
        self.assertEqual(analyze_runs(durations).tests[0].duration_p95, 1.9)

    def test_test_missing_from_a_run_is_not_counted(self) -> None:
        result = analyze_runs([report(case(PASS, "a")), report(), report(case(FAIL, "a"))])
        stats = result.tests[0]
        self.assertEqual((stats.passes, stats.failures, stats.skips), (1, 1, 0))
        self.assertEqual(stats.status, NEWLY_REGRESSED)

    def test_ranked_by_flakiness_then_failures(self) -> None:
        self.assertEqual(
            [s.test_id for s in self.result.tests],
            ["pkg::flip", "pkg::regress", "pkg::broken", "pkg::stable"],
        )

    def test_empty_runs(self) -> None:
        for runs in ([], [report()], ["<testsuites/>", "<testsuites/>"]):
            with self.subTest(runs=runs):
                result = analyze_runs(runs)
                self.assertEqual(result.tests, ())
                self.assertEqual(result.never_executed, ())
                self.assertIn("_no executed tests_", render_markdown(result))


class RenderTest(unittest.TestCase):
    def test_json_is_deterministic_and_sorted(self) -> None:
        runs = [report(case(PASS, "b"), case(FAIL, "a")), report(case(FAIL, "b"), case(FAIL, "a"))]
        first = render_json(analyze_runs(runs))
        second = render_json(analyze_runs(list(runs)))
        self.assertEqual(first, second)
        payload = json.loads(first)
        self.assertEqual([t["test_id"] for t in payload["tests"]], ["pkg::b", "pkg::a"])
        self.assertEqual(payload["tests"][0]["pass_rate"], "1/2")
        self.assertEqual(payload["tests"][0]["status"], NEWLY_REGRESSED)
        self.assertEqual(first, json.dumps(payload, indent=2, sort_keys=True) + "\n")

    def test_markdown_table(self) -> None:
        runs = [
            report(case(PASS, "a|b", 0.25), case(SKIP, "s")),
            report(case(FAIL, "a|b", 0.5), case(SKIP, "s")),
        ]
        markdown = render_markdown(analyze_runs(runs))
        lines = markdown.splitlines()
        self.assertEqual(lines[0], "## Flaky test triage (2 runs)")
        self.assertIn(
            "| 1 | `pkg::a\\|b` | newly_regressed | 50.00% | 1 | 1 | 0 | 1 | 0.500 |", lines
        )
        self.assertIn("- `pkg::s`", lines)


if __name__ == "__main__":
    unittest.main()
