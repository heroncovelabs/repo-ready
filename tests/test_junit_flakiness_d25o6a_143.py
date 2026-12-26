import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d25o6a_143 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    JUnitFlakinessError,
    TestOutcome,
    analyze_junit_runs,
    parse_junit_xml,
    report_to_json,
    report_to_markdown,
)


def case(name: str, status: str = PASSED, time: str = "1.0") -> str:
    body = {
        PASSED: "",
        FAILED: "<failure message='boom'/>",
        SKIPPED: "<skipped/>",
        "error": "<error/>",
    }[status]
    return f'<testcase classname="pkg.T" name="{name}" time="{time}">{body}</testcase>'


def run(*cases: str) -> str:
    return "<testsuites><testsuite name='s'>" + "".join(cases) + "</testsuite></testsuites>"


class TestParse(unittest.TestCase):
    def test_parses_statuses_and_durations(self) -> None:
        outcomes = parse_junit_xml(
            run(case("a"), case("b", FAILED, "2.5"), case("c", SKIPPED), case("d", "error"))
        )
        self.assertEqual(
            outcomes,
            [
                TestOutcome("pkg.T.a", PASSED, 1.0),
                TestOutcome("pkg.T.b", FAILED, 2.5),
                TestOutcome("pkg.T.c", SKIPPED, 1.0),
                TestOutcome("pkg.T.d", FAILED, 1.0),
            ],
        )

    def test_single_testsuite_root_and_missing_classname(self) -> None:
        outcomes = parse_junit_xml('<testsuite><testcase name="x"/></testsuite>')
        self.assertEqual(outcomes, [TestOutcome("x", PASSED, 0.0)])

    def test_duplicate_cases_merge_failure_wins(self) -> None:
        outcomes = parse_junit_xml(run(case("a", PASSED, "1"), case("a", FAILED, "3")))
        self.assertEqual(outcomes, [TestOutcome("pkg.T.a", FAILED, 3.0)])

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), [])
        self.assertEqual(parse_junit_xml('<testsuite tests="0"></testsuite>'), [])

    def test_rejects_entity_payloads(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE t [<!ENTITY x "boom">]>'
            "<testsuites>&x;</testsuites>",
            '<!DOCTYPE testsuites SYSTEM "file:///etc/passwd"><testsuites/>',
            '<testsuites><!ENTITY x "y"></testsuites>',
            "<!doctype testsuites><testsuites/>",
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaisesRegex(JUnitFlakinessError, "DOCTYPE/ENTITY"):
                    parse_junit_xml(payload)

    def test_rejects_malformed_input(self) -> None:
        for payload in ["<testsuites>", "<html/>", run('<testcase name=""/>'),
                        run(case("a", time="soon")), run(case("a", time="-1"))]:
            with self.subTest(payload=payload):
                with self.assertRaises(JUnitFlakinessError):
                    parse_junit_xml(payload)


class TestClassify(unittest.TestCase):
    def stats(self, *runs: str) -> dict:
        report = analyze_junit_runs(list(runs))
        return {s.test_id.rsplit(".", 1)[1]: s for s in report.tests}

    def test_multi_run_transitions(self) -> None:
        stats = self.stats(
            run(case("ok"), case("bad", FAILED), case("flip"), case("reg")),
            run(case("ok"), case("bad", FAILED), case("flip", FAILED), case("reg")),
            run(case("ok"), case("bad", FAILED), case("flip"), case("reg", FAILED)),
            run(case("ok"), case("bad", FAILED), case("flip", FAILED), case("reg", FAILED)),
        )
        self.assertEqual(stats["ok"].classification, STABLE_PASS)
        self.assertEqual(stats["bad"].classification, STABLE_FAIL)
        self.assertEqual(stats["flip"].classification, FLAKY)
        self.assertEqual(stats["reg"].classification, NEWLY_REGRESSED)
        self.assertEqual(stats["flip"].transitions, 3)
        self.assertEqual(stats["reg"].transitions, 1)
        self.assertEqual(stats["flip"].pass_rate, Fraction(1, 2))
        self.assertEqual(stats["bad"].pass_rate, Fraction(0))
        self.assertEqual(stats["reg"].history, (PASSED, PASSED, FAILED, FAILED))

    def test_recovered_test_is_flaky_not_regressed(self) -> None:
        stats = self.stats(run(case("a", FAILED)), run(case("a")))
        self.assertEqual(stats["a"].classification, FLAKY)

    def test_skipped_and_missing_runs_are_ignored(self) -> None:
        report = analyze_junit_runs(
            [
                run(case("a"), case("never", SKIPPED)),
                run(case("a", SKIPPED), case("never", SKIPPED)),
                run(case("never", SKIPPED)),
                run(case("a", FAILED)),
            ]
        )
        (a,) = report.tests
        self.assertEqual(a.history, (PASSED, SKIPPED, SKIPPED, FAILED))
        self.assertEqual((a.passed, a.failed, a.skipped), (1, 1, 2))
        self.assertEqual(a.classification, NEWLY_REGRESSED)
        self.assertEqual(report.never_executed, ("pkg.T.never",))

    def test_duration_p95_nearest_rank(self) -> None:
        runs = [run(case("a", time=str(t))) for t in range(1, 21)]
        self.assertEqual(self.stats(*runs)["a"].duration_p95, 19.0)
        self.assertEqual(self.stats(run(case("a", time="0.5")))["a"].duration_p95, 0.5)

    def test_ranking_by_flakiness_then_failures(self) -> None:
        report = analyze_junit_runs(
            [
                run(case("z_ok"), case("y_bad", FAILED), case("x_flip"), case("w_reg")),
                run(case("z_ok"), case("y_bad", FAILED), case("x_flip", FAILED), case("w_reg")),
                run(case("z_ok"), case("y_bad", FAILED), case("x_flip"), case("w_reg", FAILED)),
            ]
        )
        order = [s.test_id.rsplit(".", 1)[1] for s in report.tests]
        self.assertEqual(order, ["x_flip", "w_reg", "y_bad", "z_ok"])

    def test_empty_runs(self) -> None:
        report = analyze_junit_runs(["<testsuites/>", "<testsuite/>"])
        self.assertEqual(report.run_count, 2)
        self.assertEqual(report.tests, ())
        self.assertIn("_No executed tests._", report_to_markdown(report))
        self.assertEqual(json.loads(report_to_json(report))["tests"], [])


class TestRender(unittest.TestCase):
    def setUp(self) -> None:
        self.runs = [
            run(case("a"), case("b|pipe"), case("c")),
            run(case("a", FAILED), case("b|pipe"), case("c", FAILED)),
            run(case("a"), case("b|pipe"), case("c", FAILED)),
        ]

    def test_json_is_deterministic_and_sorted(self) -> None:
        first = report_to_json(analyze_junit_runs(self.runs))
        self.assertEqual(first, report_to_json(analyze_junit_runs(self.runs)))
        payload = json.loads(first)
        self.assertEqual(list(payload), sorted(payload))
        top = payload["tests"][0]
        self.assertEqual(top["test_id"], "pkg.T.a")
        self.assertEqual(top["classification"], FLAKY)
        self.assertEqual(top["pass_rate"], "2/3")
        self.assertEqual(top["pass_rate_percent"], 66.67)
        self.assertEqual(top["history"], [PASSED, FAILED, PASSED])

    def test_markdown_table(self) -> None:
        markdown = report_to_markdown(analyze_junit_runs(self.runs))
        rows = [line for line in markdown.splitlines() if line.startswith("| ")]
        self.assertEqual(len(rows), 5)  # header, separator, three tests
        self.assertEqual(
            rows[2], "| 1 | pkg.T.a | flaky | 2/3 (66.67%) | 1 | 2 | 1.000 |"
        )
        self.assertIn("| 2 | pkg.T.c | newly_regressed | 1/3 (33.33%) | 2 | 1 |", rows[3])
        self.assertIn("pkg.T.b\\|pipe", rows[4])


if __name__ == "__main__":
    unittest.main()
