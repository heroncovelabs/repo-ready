import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d25o6a_067 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    JUnitParseError,
    TestCaseResult,
    classify_runs,
    parse_junit_xml,
    render_json,
    render_markdown,
)


def junit(*cases: str) -> str:
    body = "\n".join(cases)
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        f'<testsuites><testsuite name="unit">{body}</testsuite></testsuites>'
    )


def case(name: str, outcome: str = PASSED, time: str = "0.1") -> str:
    child = {PASSED: "", FAILED: "<failure/>", SKIPPED: "<skipped/>"}[outcome]
    return f'<testcase classname="pkg" name="{name}" time="{time}">{child}</testcase>'


def report_for(*documents: str):
    return classify_runs([parse_junit_xml(doc) for doc in documents])


class ParseJUnitXmlTests(unittest.TestCase):
    def test_parses_statuses_and_durations(self) -> None:
        document = junit(
            case("ok", PASSED, "0.5"),
            '<testcase classname="pkg" name="err"><error/></testcase>',
            case("skip", SKIPPED),
            '<testcase name="bare"/>',
        )
        self.assertEqual(
            parse_junit_xml(document),
            [
                TestCaseResult("pkg.ok", PASSED, 0.5),
                TestCaseResult("pkg.err", FAILED, 0.0),
                TestCaseResult("pkg.skip", SKIPPED, 0.1),
                TestCaseResult("bare", PASSED, 0.0),
            ],
        )

    def test_accepts_bytes_and_single_testsuite_root(self) -> None:
        document = b'<testsuite name="s"><testcase name="t" time="1"/></testsuite>'
        self.assertEqual(
            parse_junit_xml(document), [TestCaseResult("t", PASSED, 1.0)]
        )

    def test_empty_suites_yield_no_results(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), [])
        self.assertEqual(parse_junit_xml(junit()), [])

    def test_rejects_internal_entity_payload(self) -> None:
        document = (
            '<?xml version="1.0"?>\n'
            '<!DOCTYPE lolz [<!ENTITY lol "lol">]>\n'
            "<testsuites><testsuite><testcase name='&lol;'/></testsuite></testsuites>"
        )
        with self.assertRaisesRegex(JUnitParseError, "DOCTYPE"):
            parse_junit_xml(document)

    def test_rejects_external_entity_payload(self) -> None:
        document = (
            '<!doctype t SYSTEM "file:///etc/passwd">'
            "<testsuites/>"
        )
        with self.assertRaises(JUnitParseError):
            parse_junit_xml(document)

    def test_rejects_entity_declaration_anywhere(self) -> None:
        with self.assertRaises(JUnitParseError):
            parse_junit_xml(b"<testsuites><!ENTITY x 'y'></testsuites>")

    def test_rejects_malformed_and_unexpected_documents(self) -> None:
        for document in (
            "<testsuites>",
            "<html/>",
            junit('<testcase classname="pkg"/>'),
            junit(case("t", time="soon")),
            junit(case("t", time="-1")),
            b"\xff\xfe<testsuites/>",
        ):
            with self.subTest(document=document):
                with self.assertRaises(JUnitParseError):
                    parse_junit_xml(document)


class ClassifyRunsTests(unittest.TestCase):
    def test_classifies_multi_run_transitions(self) -> None:
        report = report_for(
            junit(case("steady"), case("broken", FAILED), case("regress"),
                  case("flip"), case("recovered", FAILED)),
            junit(case("steady"), case("broken", FAILED), case("regress"),
                  case("flip", FAILED), case("recovered", FAILED)),
            junit(case("steady"), case("broken", FAILED), case("regress", FAILED),
                  case("flip"), case("recovered")),
        )
        classes = {t.test_id: t.classification for t in report.tests}
        self.assertEqual(
            classes,
            {
                "pkg.steady": STABLE_PASS,
                "pkg.broken": STABLE_FAIL,
                "pkg.regress": NEWLY_REGRESSED,
                "pkg.flip": FLAKY,
                "pkg.recovered": FLAKY,
            },
        )
        flip = next(t for t in report.tests if t.test_id == "pkg.flip")
        self.assertEqual(flip.pass_rate, Fraction(2, 3))
        self.assertEqual(flip.flips, 2)
        self.assertEqual(flip.last_status, PASSED)

    def test_regression_needs_every_later_run_failing(self) -> None:
        report = report_for(
            junit(case("t")), junit(case("t", FAILED)), junit(case("t", FAILED))
        )
        self.assertEqual(report.tests[0].classification, NEWLY_REGRESSED)
        self.assertEqual(report.tests[0].pass_rate, Fraction(1, 3))

    def test_skipped_runs_are_excluded_from_rates(self) -> None:
        report = report_for(
            junit(case("t"), case("never", SKIPPED)),
            junit(case("t", SKIPPED, "9.0"), case("never", SKIPPED)),
            junit(case("t", FAILED)),
        )
        (stats,) = report.tests
        self.assertEqual(stats.classification, NEWLY_REGRESSED)
        self.assertEqual((stats.executed, stats.skipped), (2, 1))
        self.assertEqual(stats.pass_rate, Fraction(1, 2))
        self.assertEqual(stats.duration_p95, 0.1)
        self.assertEqual(report.skipped_only, ("pkg.never",))

    def test_duration_p95_uses_nearest_rank(self) -> None:
        runs = [[TestCaseResult("t", PASSED, float(i))] for i in range(1, 21)]
        self.assertEqual(classify_runs(runs).tests[0].duration_p95, 19.0)
        runs.append([TestCaseResult("t", PASSED, 21.0)])
        self.assertEqual(classify_runs(runs).tests[0].duration_p95, 20.0)

    def test_repeated_case_in_one_run_keeps_worst_outcome(self) -> None:
        run = [
            TestCaseResult("t", FAILED, 0.2),
            TestCaseResult("t", PASSED, 0.5),
        ]
        (stats,) = classify_runs([run]).tests
        self.assertEqual((stats.failed, stats.executed), (1, 1))
        self.assertEqual(stats.duration_p95, 0.5)

    def test_empty_runs(self) -> None:
        report = classify_runs([parse_junit_xml("<testsuites/>"), []])
        self.assertEqual((report.run_count, report.tests), (2, ()))
        self.assertIn("_no executed tests_", render_markdown(report))

    def test_ranks_by_flips_then_failures_then_id(self) -> None:
        report = report_for(
            junit(case("b", FAILED), case("a", FAILED), case("flaky"), case("ok")),
            junit(case("b", FAILED), case("a", FAILED), case("flaky", FAILED),
                  case("ok")),
            junit(case("b", FAILED), case("a"), case("flaky"), case("ok")),
        )
        self.assertEqual(
            [t.test_id for t in report.tests],
            ["pkg.flaky", "pkg.a", "pkg.b", "pkg.ok"],
        )


class RenderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.report = report_for(
            junit(case("x|y"), case("z", FAILED)),
            junit(case("x|y", FAILED), case("z", FAILED)),
        )

    def test_json_is_sorted_and_deterministic(self) -> None:
        rendered = render_json(self.report)
        self.assertEqual(rendered, render_json(self.report))
        payload = json.loads(rendered)
        self.assertEqual(list(payload), ["run_count", "skipped_only", "tests"])
        self.assertEqual(
            payload["tests"][0],
            {
                "classification": NEWLY_REGRESSED,
                "duration_p95": 0.1,
                "executed": 2,
                "failed": 1,
                "flips": 1,
                "last_status": FAILED,
                "pass_rate": "1/2",
                "passed": 1,
                "skipped": 0,
                "test_id": "pkg.x|y",
            },
        )
        self.assertEqual(payload["tests"][1]["pass_rate"], "0/2")

    def test_markdown_table_is_ranked_and_escaped(self) -> None:
        lines = render_markdown(self.report).splitlines()
        self.assertEqual(lines[0], "# Flaky test triage (2 runs)")
        self.assertEqual(
            lines[4],
            "| 1 | pkg.x\\|y | newly_regressed | 1/2 (50.00%) | 1 | 1 | 0 | 0.100 |",
        )
        self.assertEqual(
            lines[5],
            "| 2 | pkg.z | stable_fail | 0/2 (0.00%) | 2 | 0 | 0 | 0.100 |",
        )


if __name__ == "__main__":
    unittest.main()
