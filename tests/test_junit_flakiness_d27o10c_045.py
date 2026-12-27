import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d27o10c_045 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    CaseResult,
    JUnitParseError,
    UnsafeXMLError,
    classify_runs,
    parse_junit_xml,
    render_json,
    render_markdown,
)


def junit(*cases: str) -> str:
    body = "".join(cases)
    return f'<?xml version="1.0"?><testsuites><testsuite name="s">{body}</testsuite></testsuites>'


def case(name: str, outcome: str = PASSED, time: str = "0.1") -> str:
    child = {PASSED: "", FAILED: "<failure message='boom'/>", SKIPPED: "<skipped/>"}[outcome]
    return f'<testcase classname="pkg.T" name="{name}" time="{time}">{child}</testcase>'


def stats_by_id(report):
    return {stats.test_id: stats for stats in report.tests}


class TestParse(unittest.TestCase):
    def test_parses_outcomes_and_durations(self) -> None:
        xml = junit(
            case("a", PASSED, "1.5"),
            case("b", FAILED),
            case("c", SKIPPED),
            '<testcase classname="pkg.T" name="d"><error type="E"/></testcase>',
        )
        self.assertEqual(
            parse_junit_xml(xml),
            [
                CaseResult("pkg.T::a", PASSED, 1.5),
                CaseResult("pkg.T::b", FAILED, 0.1),
                CaseResult("pkg.T::c", SKIPPED, 0.1),
                CaseResult("pkg.T::d", FAILED, 0.0),
            ],
        )

    def test_bare_testsuite_root_and_missing_classname(self) -> None:
        xml = '<testsuite name="s"><testcase name="solo" time="2"/></testsuite>'
        self.assertEqual(parse_junit_xml(xml), [CaseResult("solo", PASSED, 2.0)])

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), [])
        self.assertEqual(parse_junit_xml('<testsuite name="s" tests="0"></testsuite>'), [])

    def test_duplicate_case_keeps_worst_outcome(self) -> None:
        xml = junit(case("a", FAILED, "0.5"), case("a", PASSED, "0.9"))
        self.assertEqual(parse_junit_xml(xml), [CaseResult("pkg.T::a", FAILED, 0.9)])

    def test_rejects_entity_payloads(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE x [<!ENTITY a "aaaa">]><testsuites>&a;</testsuites>',
            '<!DOCTYPE x SYSTEM "file:///etc/passwd"><testsuites/>',
            "<!doctype testsuites><testsuites/>",
            '<testsuites><!ENTITY a "x"></testsuites>',
        ]
        for payload in payloads:
            with self.subTest(payload=payload), self.assertRaises(UnsafeXMLError):
                parse_junit_xml(payload)

    def test_rejects_malformed_documents(self) -> None:
        for payload in ["<testsuites>", "<html/>", junit('<testcase classname="x"/>'),
                        junit(case("a", time="abc")), junit(case("a", time="-1"))]:
            with self.subTest(payload=payload), self.assertRaises(JUnitParseError):
                parse_junit_xml(payload)


class TestClassify(unittest.TestCase):
    def classify(self, *runs: str):
        return classify_runs([parse_junit_xml(run) for run in runs])

    def test_multi_run_transitions(self) -> None:
        report = self.classify(
            junit(case("steady"), case("broken", FAILED), case("regress"), case("flap"), case("fixed", FAILED)),
            junit(case("steady"), case("broken", FAILED), case("regress"), case("flap", FAILED), case("fixed", FAILED)),
            junit(case("steady"), case("broken", FAILED), case("regress", FAILED), case("flap"), case("fixed")),
        )
        by_id = stats_by_id(report)
        self.assertEqual(by_id["pkg.T::steady"].classification, STABLE_PASS)
        self.assertEqual(by_id["pkg.T::broken"].classification, STABLE_FAIL)
        self.assertEqual(by_id["pkg.T::regress"].classification, NEWLY_REGRESSED)
        self.assertEqual(by_id["pkg.T::flap"].classification, FLAKY)
        self.assertEqual(by_id["pkg.T::fixed"].classification, FLAKY)
        self.assertEqual(by_id["pkg.T::flap"].transitions, 2)
        self.assertEqual(by_id["pkg.T::flap"].pass_rate, Fraction(2, 3))
        self.assertEqual(by_id["pkg.T::regress"].pass_rate, Fraction(2, 3))
        self.assertEqual(report.summary(), {FLAKY: 2, NEWLY_REGRESSED: 1, STABLE_FAIL: 1, STABLE_PASS: 1})

    def test_regression_persisting_over_several_runs(self) -> None:
        report = self.classify(
            junit(case("a")), junit(case("a")), junit(case("a", FAILED)), junit(case("a", FAILED))
        )
        self.assertEqual(report.tests[0].classification, NEWLY_REGRESSED)
        self.assertEqual(report.tests[0].pass_rate, Fraction(1, 2))

    def test_skipped_runs_are_ignored(self) -> None:
        report = self.classify(
            junit(case("a"), case("ghost", SKIPPED)),
            junit(case("a", SKIPPED), case("ghost", SKIPPED)),
            junit(case("a"), case("ghost", SKIPPED)),
        )
        (stats,) = report.tests
        self.assertEqual(stats.classification, STABLE_PASS)
        self.assertEqual((stats.passes, stats.failures, stats.skips), (2, 0, 1))
        self.assertEqual(stats.pass_rate, Fraction(1))
        self.assertEqual(report.never_executed, ("pkg.T::ghost",))

    def test_test_missing_from_some_runs(self) -> None:
        report = self.classify(junit(), junit(case("new", FAILED)))
        self.assertEqual(report.tests[0].classification, STABLE_FAIL)
        self.assertEqual(report.run_count, 2)

    def test_empty_runs(self) -> None:
        report = self.classify("<testsuites/>", "<testsuites/>")
        self.assertEqual(report.tests, ())
        self.assertEqual(report.summary(), {FLAKY: 0, NEWLY_REGRESSED: 0, STABLE_FAIL: 0, STABLE_PASS: 0})
        self.assertIn("_no executed tests_", render_markdown(report))

    def test_duration_p95_nearest_rank(self) -> None:
        runs = [junit(case("a", time=str(seconds))) for seconds in range(1, 21)]
        self.assertEqual(self.classify(*runs).tests[0].duration_p95, 19.0)
        self.assertEqual(self.classify(junit(case("a", time="3"))).tests[0].duration_p95, 3.0)

    def test_ranking_by_flakiness_then_failures_then_id(self) -> None:
        report = self.classify(
            junit(case("z"), case("b", FAILED), case("a", FAILED), case("flap")),
            junit(case("z"), case("b", FAILED), case("a", FAILED), case("flap", FAILED)),
            junit(case("z"), case("b", FAILED), case("a"), case("flap")),
        )
        self.assertEqual(
            [stats.test_id for stats in report.tests],
            ["pkg.T::flap", "pkg.T::a", "pkg.T::b", "pkg.T::z"],
        )


class TestRender(unittest.TestCase):
    def setUp(self) -> None:
        self.runs = [
            parse_junit_xml(junit(case("a|b"), case("c", FAILED), case("s", SKIPPED))),
            parse_junit_xml(junit(case("a|b", FAILED), case("c", FAILED), case("s", SKIPPED))),
        ]

    def test_json_is_sorted_and_deterministic(self) -> None:
        first = render_json(classify_runs(self.runs))
        second = render_json(classify_runs(list(reversed([list(reversed(run)) for run in self.runs]))))
        payload = json.loads(first)
        self.assertEqual(first, json.dumps(payload, indent=2, sort_keys=True) + "\n")
        self.assertEqual(payload["tests"][0]["test_id"], "pkg.T::a|b")
        self.assertEqual(payload["tests"][0]["classification"], NEWLY_REGRESSED)
        self.assertEqual(payload["tests"][0]["pass_rate_exact"], "1/2")
        self.assertEqual(payload["never_executed"], ["pkg.T::s"])
        # Reversing run order changes history, but per-run element order never matters.
        self.assertEqual(json.loads(second)["tests"][0]["classification"], FLAKY)
        self.assertEqual(render_json(classify_runs([list(reversed(run)) for run in self.runs])), first)

    def test_markdown_table(self) -> None:
        markdown = render_markdown(classify_runs(self.runs))
        self.assertIn("| 1 | `pkg.T::a\\|b` | newly_regressed | 50.00% | 1 | 1 | 0.100 |", markdown)
        self.assertIn("| 2 | `pkg.T::c` | stable_fail | 0.00% | 2 | 0 | 0.100 |", markdown)
        self.assertIn("- `pkg.T::s`", markdown)
        self.assertEqual(markdown, render_markdown(classify_runs(self.runs)))


if __name__ == "__main__":
    unittest.main()
