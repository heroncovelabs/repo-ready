import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d24e1_276 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    JUnitParseError,
    CaseResult,
    classify_runs,
    duration_p95,
    parse_junit_xml,
    render_json,
    render_markdown,
)


def _report(*cases: str) -> str:
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<testsuites><testsuite name="suite">'
        + "".join(cases)
        + "</testsuite></testsuites>"
    )


def _case(name: str, outcome: str = PASSED, time: str = "0.1") -> str:
    body = {
        PASSED: "",
        FAILED: '<failure message="boom">trace</failure>',
        SKIPPED: "<skipped/>",
        "error": '<error message="crash"/>',
    }[outcome]
    return f'<testcase classname="pkg.mod" name="{name}" time="{time}">{body}</testcase>'


def _run(**outcomes: str) -> list[CaseResult]:
    return [CaseResult(name, outcome, 1.0) for name, outcome in outcomes.items()]


class ParseJUnitXmlTest(unittest.TestCase):
    def test_parses_outcomes_and_durations(self) -> None:
        results = parse_junit_xml(
            _report(
                _case("test_b", FAILED, "2.5"),
                _case("test_a"),
                _case("test_c", SKIPPED),
                _case("test_d", "error"),
            )
        )
        self.assertEqual(
            results,
            [
                CaseResult("pkg.mod::test_a", PASSED, 0.1),
                CaseResult("pkg.mod::test_b", FAILED, 2.5),
                CaseResult("pkg.mod::test_c", SKIPPED, 0.1),
                CaseResult("pkg.mod::test_d", FAILED, 0.1),
            ],
        )

    def test_single_testsuite_root_and_bytes_input(self) -> None:
        document = b'<testsuite><testcase name="only" time="1"/></testsuite>'
        self.assertEqual(parse_junit_xml(document), [CaseResult("only", PASSED, 1.0)])

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), [])
        self.assertEqual(parse_junit_xml(_report()), [])

    def test_rerun_in_same_report_keeps_worst_outcome(self) -> None:
        results = parse_junit_xml(
            _report(_case("t", FAILED, "1"), _case("t", PASSED, "2"))
        )
        self.assertEqual(results, [CaseResult("pkg.mod::t", FAILED, 3.0)])

    def test_rejects_entity_payloads(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE lolz [<!ENTITY lol "lol">]>'
            "<testsuites>&lol;</testsuites>",
            '<!DOCTYPE t SYSTEM "file:///etc/passwd"><testsuites/>',
            b'<!doctype t [<!entity x "y">]><testsuites/>',
            '<!ENTITY x "y"><testsuites/>',
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaises(JUnitParseError):
                    parse_junit_xml(payload)

    def test_rejects_malformed_documents(self) -> None:
        for payload in [
            "<testsuites>",
            "<html/>",
            '<testsuite><testcase name="t" time="soon"/></testsuite>',
            '<testsuite><testcase name="t" time="-1"/></testsuite>',
            "<testsuite><testcase/></testsuite>",
            b"\xff\xfe<testsuite/>",
        ]:
            with self.subTest(payload=payload):
                with self.assertRaises(JUnitParseError):
                    parse_junit_xml(payload)


class ClassifyRunsTest(unittest.TestCase):
    def test_multi_run_transitions(self) -> None:
        runs = [
            _run(stable=PASSED, broken=FAILED, flip=PASSED, regress=PASSED, heal=FAILED),
            _run(stable=PASSED, broken=FAILED, flip=FAILED, regress=PASSED, heal=PASSED),
            _run(stable=PASSED, broken=FAILED, flip=PASSED, regress=FAILED, heal=PASSED),
            _run(stable=PASSED, broken=FAILED, flip=FAILED, regress=FAILED, heal=PASSED),
        ]
        report = classify_runs(runs)
        by_id = {h.test_id: h for h in report.tests}
        self.assertEqual(by_id["stable"].classification, STABLE_PASS)
        self.assertEqual(by_id["broken"].classification, STABLE_FAIL)
        self.assertEqual(by_id["flip"].classification, FLAKY)
        self.assertEqual(by_id["regress"].classification, NEWLY_REGRESSED)
        self.assertEqual(by_id["heal"].classification, FLAKY)

        self.assertEqual(by_id["flip"].pass_rate, Fraction(1, 2))
        self.assertEqual(by_id["flip"].flip_rate, Fraction(1))
        self.assertEqual(by_id["heal"].pass_rate, Fraction(3, 4))
        self.assertEqual(by_id["regress"].flip_rate, Fraction(1, 3))
        self.assertEqual(
            [h.test_id for h in report.tests],
            ["flip", "regress", "heal", "broken", "stable"],
        )

    def test_regression_after_flaky_history_is_flaky(self) -> None:
        runs = [_run(t=FAILED), _run(t=PASSED), _run(t=FAILED)]
        self.assertEqual(classify_runs(runs).tests[0].classification, FLAKY)

    def test_skipped_runs_are_not_executions(self) -> None:
        runs = [
            _run(t=PASSED, s=SKIPPED),
            _run(t=SKIPPED, s=SKIPPED),
            _run(t=FAILED, s=SKIPPED),
        ]
        report = classify_runs(runs)
        (history,) = report.tests
        self.assertEqual(history.classification, NEWLY_REGRESSED)
        self.assertEqual((history.passed, history.failed, history.skipped), (1, 1, 1))
        self.assertEqual(history.flip_rate, Fraction(1))
        self.assertEqual(report.skipped_only, ("s",))

    def test_missing_from_run_is_ignored(self) -> None:
        runs = [_run(t=PASSED), _run(), _run(t=PASSED)]
        (history,) = classify_runs(runs).tests
        self.assertEqual(history.classification, STABLE_PASS)
        self.assertEqual(history.executed, 2)

    def test_empty_runs(self) -> None:
        report = classify_runs([[], []])
        self.assertEqual(report.tests, ())
        self.assertIn("_no executed tests_", render_markdown(report))
        self.assertEqual(json.loads(render_json(report))["run_count"], 2)

    def test_duration_p95_nearest_rank(self) -> None:
        self.assertEqual(duration_p95([]), 0.0)
        self.assertEqual(duration_p95([3.0]), 3.0)
        self.assertEqual(duration_p95([float(i) for i in range(20, 0, -1)]), 19.0)
        self.assertEqual(duration_p95([float(i) for i in range(1, 22)]), 20.0)

    def test_p95_ignores_skipped_durations(self) -> None:
        runs = [
            [CaseResult("t", PASSED, 1.0)],
            [CaseResult("t", SKIPPED, 99.0)],
            [CaseResult("t", PASSED, 2.0)],
        ]
        self.assertEqual(classify_runs(runs).tests[0].duration_p95, 2.0)


class RenderTest(unittest.TestCase):
    def setUp(self) -> None:
        self.runs = [
            parse_junit_xml(_report(_case("a"), _case("b|c", FAILED))),
            parse_junit_xml(_report(_case("a", FAILED), _case("b|c", FAILED))),
        ]

    def test_json_is_deterministic_and_sorted(self) -> None:
        first = render_json(classify_runs(self.runs))
        second = render_json(classify_runs(self.runs))
        self.assertEqual(first, second)
        data = json.loads(first)
        self.assertEqual(list(data), sorted(data))
        self.assertEqual(
            [t["test_id"] for t in data["tests"]], ["pkg.mod::a", "pkg.mod::b|c"]
        )
        self.assertEqual(data["tests"][0]["classification"], NEWLY_REGRESSED)
        self.assertEqual(data["tests"][0]["pass_rate"], "1/2")
        self.assertEqual(data["summary"][STABLE_FAIL], 1)

    def test_markdown_table(self) -> None:
        markdown = render_markdown(classify_runs(self.runs))
        lines = markdown.splitlines()
        self.assertTrue(lines[0].startswith("| Rank | Test |"))
        self.assertEqual(
            lines[2], "| 1 | `pkg.mod::a` | newly_regressed | 1/2 | 1 | 1/1 | 0.100 |"
        )
        self.assertEqual(
            lines[3],
            "| 2 | `pkg.mod::b\\|c` | stable_fail | 0/2 | 2 | 0/1 | 0.100 |",
        )


if __name__ == "__main__":
    unittest.main()
