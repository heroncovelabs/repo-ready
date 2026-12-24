import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d24a6_300 import (
    FAILED,
    FLAKY,
    MISSING,
    NEVER_RAN,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    CaseResult,
    JUnitParseError,
    aggregate_runs,
    analyze_junit_runs,
    parse_junit_xml,
    render_json,
    render_markdown,
)


def junit(*cases: str) -> str:
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<testsuites><testsuite name="suite">' + "".join(cases) + "</testsuite></testsuites>"
    )


def case(name: str, outcome: str = PASSED, time: str = "0.1") -> str:
    body = {
        PASSED: "",
        FAILED: '<failure message="boom">trace</failure>',
        SKIPPED: "<skipped/>",
        "error": '<error message="crash"/>',
    }[outcome]
    return f'<testcase classname="pkg.mod" name="{name}" time="{time}">{body}</testcase>'


class ParseJUnitXmlTests(unittest.TestCase):
    def test_parses_outcomes_and_durations(self) -> None:
        results = parse_junit_xml(
            junit(
                case("ok", PASSED, "1.5"),
                case("bad", FAILED),
                case("crash", "error"),
                case("skip", SKIPPED),
            )
        )
        self.assertEqual(
            results,
            [
                CaseResult("pkg.mod::ok", PASSED, 1.5),
                CaseResult("pkg.mod::bad", FAILED, 0.1),
                CaseResult("pkg.mod::crash", FAILED, 0.1),
                CaseResult("pkg.mod::skip", SKIPPED, 0.1),
            ],
        )

    def test_accepts_bare_testsuite_root_and_bytes(self) -> None:
        document = b'<testsuite name="s"><testcase name="t"/></testsuite>'
        self.assertEqual(parse_junit_xml(document), [CaseResult("t", PASSED, 0.0)])

    def test_empty_suite_yields_no_results(self) -> None:
        self.assertEqual(parse_junit_xml(junit()), [])
        self.assertEqual(parse_junit_xml("<testsuites/>"), [])

    def test_rejects_doctype_with_internal_entity(self) -> None:
        payload = (
            '<?xml version="1.0"?>\n'
            '<!DOCTYPE testsuites [<!ENTITY boom "boom">]>\n'
            '<testsuites><testsuite><testcase name="&boom;"/></testsuite></testsuites>'
        )
        with self.assertRaisesRegex(JUnitParseError, "DOCTYPE or ENTITY"):
            parse_junit_xml(payload)

    def test_rejects_external_entity_and_lowercase_declarations(self) -> None:
        payloads = [
            '<!DOCTYPE t [<!ENTITY x SYSTEM "file:///etc/passwd">]><testsuites>&x;</testsuites>',
            "<!doctype testsuites><testsuites/>",
            b"<!ENTITY x 'y'><testsuites/>",
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaises(JUnitParseError):
                    parse_junit_xml(payload)

    def test_rejects_malformed_documents(self) -> None:
        for payload in [
            "<testsuites>",
            "<html/>",
            junit('<testcase classname="c"/>'),
            junit(case("t", time="fast")),
            junit(case("t", time="-1")),
            b"\xff\xfe<testsuites/>",
        ]:
            with self.subTest(payload=payload):
                with self.assertRaises(JUnitParseError):
                    parse_junit_xml(payload)


class AggregateRunsTests(unittest.TestCase):
    def classify(self, *outcomes: str) -> str:
        runs = [
            junit() if outcome == MISSING else junit(case("t", outcome)) for outcome in outcomes
        ]
        (report,) = analyze_junit_runs(runs)
        return report.status

    def test_multi_run_transitions(self) -> None:
        expectations = {
            (PASSED, PASSED, PASSED): STABLE_PASS,
            (FAILED, FAILED): STABLE_FAIL,
            (PASSED, PASSED, FAILED): NEWLY_REGRESSED,
            (PASSED, FAILED, FAILED): NEWLY_REGRESSED,
            (PASSED, FAILED, PASSED): FLAKY,
            (FAILED, PASSED, FAILED): FLAKY,
            (FAILED, PASSED): FLAKY,
        }
        for outcomes, status in expectations.items():
            with self.subTest(outcomes=outcomes):
                self.assertEqual(self.classify(*outcomes), status)

    def test_skipped_and_missing_runs_are_not_executions(self) -> None:
        self.assertEqual(self.classify(PASSED, SKIPPED, MISSING, PASSED), STABLE_PASS)
        self.assertEqual(self.classify(PASSED, SKIPPED, FAILED), NEWLY_REGRESSED)
        self.assertEqual(self.classify(SKIPPED, MISSING), NEVER_RAN)

    def test_never_executed_test_has_no_rate_or_p95(self) -> None:
        (report,) = analyze_junit_runs([junit(case("t", SKIPPED)), junit(case("t", SKIPPED))])
        self.assertEqual(report.history, (SKIPPED, SKIPPED))
        self.assertEqual(report.skipped, 2)
        self.assertIsNone(report.pass_rate)
        self.assertIsNone(report.duration_p95_s)

    def test_exact_pass_rate_flips_and_p95(self) -> None:
        outcomes = [PASSED, FAILED, PASSED, SKIPPED, PASSED, PASSED, FAILED]
        runs = [
            [CaseResult("t", outcome, float(index + 1))] for index, outcome in enumerate(outcomes)
        ]
        (report,) = aggregate_runs(runs)
        self.assertEqual(report.status, FLAKY)
        self.assertEqual((report.passed, report.failed, report.skipped), (4, 2, 1))
        self.assertEqual(report.pass_rate, Fraction(2, 3))
        self.assertEqual(report.flips, 3)
        self.assertEqual(report.flip_rate, Fraction(3, 5))
        # Executed durations 1,2,3,5,6,7: nearest rank ceil(0.95 * 6) = 6.
        self.assertEqual(report.duration_p95_s, 7.0)

    def test_p95_nearest_rank_over_many_runs(self) -> None:
        runs = [[CaseResult("t", PASSED, float(seconds))] for seconds in range(20, 0, -1)]
        (report,) = aggregate_runs(runs)
        self.assertEqual(report.duration_p95_s, 19.0)

    def test_repeated_testcase_in_one_run_counts_failure(self) -> None:
        run = [CaseResult("t", PASSED, 1.0), CaseResult("t", FAILED, 2.0)]
        (report,) = aggregate_runs([run])
        self.assertEqual(report.history, (FAILED,))
        self.assertEqual(report.duration_p95_s, 3.0)

    def test_no_runs_or_empty_suites_yield_no_reports(self) -> None:
        self.assertEqual(aggregate_runs([]), [])
        self.assertEqual(analyze_junit_runs([junit(), "<testsuites/>"]), [])

    def test_ranked_by_flip_rate_then_failures_then_id(self) -> None:
        runs = [
            [CaseResult("b_fail", FAILED, 0), CaseResult("a_fail", FAILED, 0),
             CaseResult("flaky", PASSED, 0), CaseResult("pass", PASSED, 0),
             CaseResult("regress", PASSED, 0)],
            [CaseResult("b_fail", FAILED, 0), CaseResult("a_fail", FAILED, 0),
             CaseResult("flaky", FAILED, 0), CaseResult("pass", PASSED, 0),
             CaseResult("regress", PASSED, 0)],
            [CaseResult("b_fail", FAILED, 0), CaseResult("a_fail", FAILED, 0),
             CaseResult("flaky", PASSED, 0), CaseResult("pass", PASSED, 0),
             CaseResult("regress", FAILED, 0)],
        ]
        ranked = [report.test_id for report in aggregate_runs(runs)]
        self.assertEqual(ranked, ["flaky", "regress", "a_fail", "b_fail", "pass"])


class RenderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.runs = [
            junit(case("stable"), case("fl|aky", PASSED, "0.25"), case("skip", SKIPPED)),
            junit(case("stable"), case("fl|aky", FAILED, "0.5")),
            junit(case("stable"), case("fl|aky", PASSED, "0.75"), case("skip", SKIPPED)),
        ]

    def test_json_is_deterministic_and_sorted(self) -> None:
        reports = analyze_junit_runs(self.runs)
        rendered = render_json(reports)
        self.assertEqual(rendered, render_json(list(reversed(reports))))
        payload = json.loads(rendered)
        self.assertEqual(payload["summary"], {FLAKY: 1, NEVER_RAN: 1, STABLE_PASS: 1})
        first = payload["tests"][0]
        self.assertEqual(first["test_id"], "pkg.mod::fl|aky")
        self.assertEqual(first["history"], [PASSED, FAILED, PASSED])
        self.assertAlmostEqual(first["pass_rate"], 2 / 3)
        self.assertEqual(first["duration_p95_s"], 0.75)
        self.assertEqual(list(first), sorted(first))
        self.assertEqual(payload["tests"][1]["history"], [SKIPPED, MISSING, SKIPPED])

    def test_markdown_triage_table(self) -> None:
        markdown = render_markdown(analyze_junit_runs(self.runs))
        lines = markdown.splitlines()
        self.assertTrue(lines[0].startswith("| Rank | Test | Status |"))
        self.assertEqual(
            lines[2],
            "| 1 | `pkg.mod::fl\\|aky` | flaky | 2/3 (66.7%) | 1 | 2 | 0.750 | P F P |",
        )
        self.assertEqual(lines[3], "| 2 | `pkg.mod::skip` | skipped | n/a | 0 | 0 | n/a | S M S |")
        self.assertEqual(len(lines), 5)

    def test_markdown_for_no_tests_is_header_only(self) -> None:
        self.assertEqual(len(render_markdown([]).splitlines()), 2)
        self.assertEqual(json.loads(render_json([])), {"summary": {}, "tests": []})


if __name__ == "__main__":
    unittest.main()
