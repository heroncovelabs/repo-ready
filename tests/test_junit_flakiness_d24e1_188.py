import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d24e1_188 import (
    FAILED,
    FLAKY,
    MISSING,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    CaseResult,
    aggregate_runs,
    parse_junit_xml,
    render_json,
    render_markdown,
)


def suite(*cases: str) -> str:
    return (
        '<?xml version="1.0"?>\n<testsuites><testsuite name="s">'
        + "".join(cases)
        + "</testsuite></testsuites>"
    )


def case(name: str, outcome: str = PASSED, time: str = "1.0") -> str:
    body = {
        PASSED: "",
        FAILED: '<failure message="boom"/>',
        SKIPPED: "<skipped/>",
        "error": "<error/>",
    }[outcome]
    return f'<testcase classname="pkg.T" name="{name}" time="{time}">{body}</testcase>'


def runs_of(*reports: str):
    return aggregate_runs([parse_junit_xml(report) for report in reports])


class TestParseJunitXml(unittest.TestCase):
    def test_statuses_ids_and_durations(self) -> None:
        results = parse_junit_xml(
            suite(
                case("a"),
                case("b", FAILED, "2.5"),
                case("c", "error"),
                case("d", SKIPPED),
                '<testcase name="bare"/>',
            )
        )
        self.assertEqual(
            results,
            (
                CaseResult("pkg.T.a", PASSED, 1.0),
                CaseResult("pkg.T.b", FAILED, 2.5),
                CaseResult("pkg.T.c", FAILED, 1.0),
                CaseResult("pkg.T.d", SKIPPED, 1.0),
                CaseResult("bare", PASSED, 0.0),
            ),
        )

    def test_single_testsuite_root(self) -> None:
        results = parse_junit_xml('<testsuite><testcase name="x"/></testsuite>')
        self.assertEqual(results, (CaseResult("x", PASSED, 0.0),))

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), ())
        self.assertEqual(parse_junit_xml(suite()), ())

    def test_rejects_doctype_and_entities(self) -> None:
        payloads = [
            '<!DOCTYPE testsuites [<!ENTITY x "y">]><testsuites>&x;</testsuites>',
            '<?xml version="1.0"?><!doctype testsuites><testsuites/>',
            '<!DOCTYPE t SYSTEM "file:///etc/passwd"><testsuites/>',
            "<testsuites><!-- <!ENTITY sneaky 'x'> --></testsuites>",
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaisesRegex(ValueError, "DOCTYPE or ENTITY"):
                    parse_junit_xml(payload)

    def test_rejects_malformed_and_invalid_input(self) -> None:
        for payload in ["", "<testsuites>", "<report/>", suite(case("a", time="-1")),
                        suite(case("a", time="nan")), suite('<testcase time="1"/>')]:
            with self.subTest(payload=payload):
                with self.assertRaises(ValueError):
                    parse_junit_xml(payload)
        with self.assertRaises(TypeError):
            parse_junit_xml(b"<testsuites/>")  # type: ignore[arg-type]


class TestAggregateRuns(unittest.TestCase):
    def classification(self, *outcomes: str) -> str:
        report = runs_of(*(suite(case("t", outcome)) for outcome in outcomes))
        return report.tests[0].classification

    def test_multi_run_transitions(self) -> None:
        self.assertEqual(self.classification(PASSED, PASSED, PASSED), STABLE_PASS)
        self.assertEqual(self.classification(FAILED, FAILED), STABLE_FAIL)
        self.assertEqual(self.classification(PASSED, PASSED, FAILED), NEWLY_REGRESSED)
        self.assertEqual(self.classification(PASSED, FAILED, FAILED), NEWLY_REGRESSED)
        self.assertEqual(self.classification(PASSED, FAILED, PASSED), FLAKY)
        self.assertEqual(self.classification(FAILED, PASSED, FAILED), FLAKY)
        self.assertEqual(self.classification(FAILED, PASSED), FLAKY)

    def test_skipped_and_missing_runs_are_ignored(self) -> None:
        report = runs_of(
            suite(case("t", PASSED), case("never", SKIPPED)),
            suite(case("t", SKIPPED), case("never", SKIPPED)),
            suite(),
            suite(case("t", FAILED)),
        )
        (test,) = report.tests
        self.assertEqual(test.outcomes, (PASSED, SKIPPED, MISSING, FAILED))
        self.assertEqual(test.classification, NEWLY_REGRESSED)
        self.assertEqual((test.passes, test.failures, test.skips), (1, 1, 1))
        self.assertEqual(test.pass_rate, Fraction(1, 2))
        self.assertEqual(report.unexecuted, ("pkg.T.never",))

    def test_exact_pass_rate_and_nearest_rank_p95(self) -> None:
        times = [str(t) for t in range(1, 21)]
        outcomes = [FAILED if i % 3 == 0 else PASSED for i in range(20)]
        report = runs_of(*(suite(case("t", o, t)) for o, t in zip(outcomes, times)))
        (test,) = report.tests
        self.assertEqual(test.pass_rate, Fraction(13, 20))
        self.assertEqual(test.duration_p95, 19.0)  # ceil(0.95 * 20) = 19th value

    def test_duplicate_cases_in_one_run_keep_worst_outcome(self) -> None:
        report = runs_of(suite(case("t", PASSED, "1"), case("t", FAILED, "3")))
        (test,) = report.tests
        self.assertEqual(test.outcomes, (FAILED,))
        self.assertEqual(test.duration_p95, 3.0)

    def test_empty_inputs(self) -> None:
        for runs in ([], [()]):
            report = aggregate_runs(runs)
            self.assertEqual((report.tests, report.unexecuted), ((), ()))

    def test_ranking_by_flips_then_failures_then_id(self) -> None:
        report = runs_of(
            suite(case("stable"), case("fail", FAILED), case("flip"), case("regress"),
                  case("zflap", FAILED)),
            suite(case("stable"), case("fail", FAILED), case("flip", FAILED),
                  case("regress"), case("zflap")),
            suite(case("stable"), case("fail", FAILED), case("flip"),
                  case("regress", FAILED), case("zflap", FAILED)),
        )
        self.assertEqual(
            [t.test_id.rsplit(".", 1)[-1] for t in report.tests],
            ["zflap", "flip", "regress", "fail", "stable"],
        )


class TestRendering(unittest.TestCase):
    def setUp(self) -> None:
        self.report = runs_of(
            suite(case("a|b"), case("c", FAILED, "0.5")),
            suite(case("a|b", FAILED, "2"), case("c", PASSED, "0.25")),
            suite(case("a|b"), case("c", PASSED, "0.75")),
        )

    def test_json_is_sorted_and_deterministic(self) -> None:
        text = render_json(self.report)
        self.assertEqual(text, render_json(self.report))
        data = json.loads(text)
        self.assertEqual(list(data), sorted(data))
        self.assertEqual(data["run_count"], 3)
        first = data["tests"][0]
        self.assertEqual(
            first,
            {
                "classification": FLAKY,
                "duration_p95": 2.0,
                "failures": 1,
                "flips": 2,
                "outcomes": [PASSED, FAILED, PASSED],
                "pass_rate": "2/3",
                "passes": 2,
                "rank": 1,
                "skips": 0,
                "test_id": "pkg.T.a|b",
            },
        )
        self.assertEqual(data["tests"][1]["test_id"], "pkg.T.c")

    def test_markdown_table(self) -> None:
        markdown = render_markdown(self.report)
        lines = markdown.splitlines()
        self.assertEqual(lines[0], "## Flaky test triage (3 runs)")
        self.assertEqual(
            lines[4],
            "| 1 | `pkg.T.a\\|b` | flaky | 66.67% (2/3) | 1 | 2 | 2.000 |",
        )
        self.assertEqual(
            lines[5],
            "| 2 | `pkg.T.c` | flaky | 66.67% (2/3) | 1 | 1 | 0.750 |",
        )

    def test_markdown_for_empty_report(self) -> None:
        markdown = render_markdown(runs_of(suite(case("s", SKIPPED))))
        self.assertIn("_no executed tests_", markdown)
        self.assertIn("Never executed: `pkg.T.s`", markdown)


if __name__ == "__main__":
    unittest.main()
