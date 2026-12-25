import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d24e1_125 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    JUnitXMLError,
    CaseResult,
    analyze_junit_runs,
    classify_runs,
    parse_junit_xml,
    render_json,
    render_markdown,
)


def case(name: str, outcome: str = PASSED, time: float = 0.1, classname: str = "pkg.T") -> str:
    body = {PASSED: "", FAILED: "<failure message='boom'/>", SKIPPED: "<skipped/>"}[outcome]
    return f'<testcase classname="{classname}" name="{name}" time="{time}">{body}</testcase>'


def suites(*cases: str) -> str:
    return f'<testsuites><testsuite name="s">{"".join(cases)}</testsuite></testsuites>'


def results(*outcomes: str, test_id: str = "t") -> list[list[CaseResult]]:
    return [[CaseResult(test_id, outcome, 1.0)] for outcome in outcomes]


class TestParse(unittest.TestCase):
    def test_outcomes_and_ids(self) -> None:
        xml = suites(
            case("b", FAILED, 0.5),
            case("a", PASSED, 1.25),
            case("c", SKIPPED, 0),
            '<testcase name="d" time="2"><error type="E"/></testcase>',
        )
        self.assertEqual(
            parse_junit_xml(xml),
            [
                CaseResult("d", FAILED, 2.0),
                CaseResult("pkg.T::a", PASSED, 1.25),
                CaseResult("pkg.T::b", FAILED, 0.5),
                CaseResult("pkg.T::c", SKIPPED, 0.0),
            ],
        )

    def test_bare_testsuite_root(self) -> None:
        xml = f'<testsuite name="s">{case("a")}</testsuite>'
        self.assertEqual([r.test_id for r in parse_junit_xml(xml)], ["pkg.T::a"])

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), [])
        self.assertEqual(parse_junit_xml('<testsuites><testsuite name="s"/></testsuites>'), [])

    def test_duplicate_case_failure_wins(self) -> None:
        xml = suites(case("a", PASSED, 3), case("a", FAILED, 1))
        self.assertEqual(parse_junit_xml(xml), [CaseResult("pkg.T::a", FAILED, 3.0)])

    def test_rejects_entity_payloads(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE lolz [<!ENTITY lol "lol">]>'
            "<testsuites><testsuite name='&lol;'/></testsuites>",
            '<!doctype testsuites SYSTEM "file:///etc/passwd"><testsuites/>',
            "<testsuites><! ENTITY x 'y'></testsuites>",
        ]
        for payload in payloads:
            with self.subTest(payload=payload), self.assertRaises(JUnitXMLError):
                parse_junit_xml(payload)

    def test_rejects_malformed_documents(self) -> None:
        for payload in [
            "<testsuites>",
            "<report/>",
            suites('<testcase classname="x"/>'),
            suites('<testcase name="a" time="slow"/>'),
            suites('<testcase name="a" time="-1"/>'),
        ]:
            with self.subTest(payload=payload), self.assertRaises(JUnitXMLError):
                parse_junit_xml(payload)


class TestClassify(unittest.TestCase):
    def classify(self, *outcomes: str):
        (entry,) = classify_runs(results(*outcomes))
        return entry

    def test_stable_pass_and_fail(self) -> None:
        self.assertEqual(self.classify(PASSED, PASSED, PASSED).classification, STABLE_PASS)
        self.assertEqual(self.classify(FAILED, FAILED).classification, STABLE_FAIL)

    def test_newly_regressed(self) -> None:
        entry = self.classify(PASSED, PASSED, FAILED, FAILED)
        self.assertEqual(entry.classification, NEWLY_REGRESSED)
        self.assertEqual(entry.flips, 1)
        self.assertEqual(entry.pass_rate, Fraction(1, 2))
        self.assertEqual(entry.flakiness, Fraction(1, 3))

    def test_flaky_transitions(self) -> None:
        for outcomes in [
            (PASSED, FAILED, PASSED),
            (FAILED, PASSED),
            (PASSED, FAILED, PASSED, FAILED),
        ]:
            with self.subTest(outcomes=outcomes):
                self.assertEqual(self.classify(*outcomes).classification, FLAKY)
        entry = self.classify(PASSED, FAILED, PASSED)
        self.assertEqual(entry.pass_rate, Fraction(2, 3))
        self.assertEqual(entry.flakiness, Fraction(1))

    def test_skipped_runs_are_ignored(self) -> None:
        entry = self.classify(PASSED, SKIPPED, PASSED, FAILED, SKIPPED)
        self.assertEqual(entry.classification, NEWLY_REGRESSED)
        self.assertEqual((entry.passed, entry.failed, entry.skipped), (2, 1, 2))
        self.assertEqual(entry.pass_rate, Fraction(2, 3))

    def test_always_skipped_tests_are_omitted(self) -> None:
        self.assertEqual(classify_runs(results(SKIPPED, SKIPPED)), [])

    def test_empty_runs(self) -> None:
        self.assertEqual(classify_runs([]), [])
        self.assertEqual(classify_runs([[], []]), [])

    def test_duration_p95_nearest_rank(self) -> None:
        runs = [[CaseResult("t", PASSED, float(d))] for d in range(20, 0, -1)]
        runs.append([CaseResult("t", SKIPPED, 99.0)])
        (entry,) = classify_runs(runs)
        self.assertEqual(entry.duration_p95, 19.0)
        (single,) = classify_runs([[CaseResult("t", PASSED, 0.5)]])
        self.assertEqual(single.duration_p95, 0.5)
        self.assertEqual(single.flakiness, 0)

    def test_ranking_by_flakiness_then_failures(self) -> None:
        runs = [
            [
                CaseResult("stable", PASSED, 1),
                CaseResult("broken", FAILED, 1),
                CaseResult("flaky_b", FAILED, 1),
                CaseResult("flaky_a", PASSED, 1),
                CaseResult("regressed", PASSED, 1),
            ],
            [
                CaseResult("stable", PASSED, 1),
                CaseResult("broken", FAILED, 1),
                CaseResult("flaky_b", PASSED, 1),
                CaseResult("flaky_a", FAILED, 1),
                CaseResult("regressed", PASSED, 1),
            ],
            [
                CaseResult("stable", PASSED, 1),
                CaseResult("broken", FAILED, 1),
                CaseResult("flaky_b", FAILED, 1),
                CaseResult("flaky_a", PASSED, 1),
                CaseResult("regressed", FAILED, 1),
            ],
        ]
        self.assertEqual(
            [t.test_id for t in classify_runs(runs)],
            ["flaky_b", "flaky_a", "regressed", "broken", "stable"],
        )


class TestRender(unittest.TestCase):
    def setUp(self) -> None:
        self.documents = [
            suites(case("a", PASSED, 1), case("b|x", PASSED, 2), case("c", SKIPPED)),
            suites(case("a", FAILED, 3), case("b|x", PASSED, 4)),
            suites(case("a", PASSED, 2), case("b|x", FAILED, 6)),
        ]

    def test_json_is_deterministic_and_ranked(self) -> None:
        report = analyze_junit_runs(self.documents)
        rendered = render_json(report)
        self.assertEqual(rendered, render_json(analyze_junit_runs(self.documents)))
        data = json.loads(rendered)
        self.assertEqual(
            data["summary"], {FLAKY: 1, NEWLY_REGRESSED: 1, STABLE_FAIL: 0, STABLE_PASS: 0}
        )
        self.assertEqual(
            data["tests"][0],
            {
                "classification": FLAKY,
                "duration_p95": 3.0,
                "failed": 1,
                "flakiness": 1.0,
                "flips": 2,
                "pass_rate": 0.6667,
                "passed": 2,
                "rank": 1,
                "skipped": 0,
                "test_id": "pkg.T::a",
            },
        )
        self.assertEqual(data["tests"][1]["classification"], NEWLY_REGRESSED)
        self.assertEqual(data["tests"][1]["flakiness"], 0.5)

    def test_markdown_table(self) -> None:
        markdown = render_markdown(analyze_junit_runs(self.documents))
        self.assertEqual(
            markdown.splitlines()[2:],
            [
                "| 1 | `pkg.T::a` | flaky | 66.67% | 1 | 2 | 3.000 |",
                "| 2 | `pkg.T::b\\|x` | newly_regressed | 66.67% | 1 | 1 | 6.000 |",
            ],
        )

    def test_empty_report(self) -> None:
        report = analyze_junit_runs(["<testsuites/>"])
        self.assertEqual(json.loads(render_json(report))["tests"], [])
        self.assertIn("_no executed tests_", render_markdown(report))


if __name__ == "__main__":
    unittest.main()
