import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d26o8b_194 import (
    FAILED,
    PASSED,
    SKIPPED,
    CaseResult,
    UnsafeXMLError,
    aggregate_runs,
    parse_junit_xml,
    render_json,
    render_markdown,
)


def _junit(*cases: str) -> str:
    body = "".join(cases)
    return f'<testsuites><testsuite name="s">{body}</testsuite></testsuites>'


def _case(name: str, outcome: str = PASSED, time: str = "1.0") -> str:
    child = {PASSED: "", FAILED: "<failure/>", SKIPPED: "<skipped/>"}[outcome]
    return f'<testcase classname="pkg.T" name="{name}" time="{time}">{child}</testcase>'


def _run(**outcomes: str) -> list[CaseResult]:
    return parse_junit_xml(_junit(*(_case(n, o) for n, o in outcomes.items())))


class ParseTests(unittest.TestCase):
    def test_parses_outcomes_and_durations(self) -> None:
        xml = _junit(
            _case("a"),
            _case("b", FAILED, "2.5"),
            '<testcase name="c"><error message="boom"/></testcase>',
            _case("d", SKIPPED),
        )
        self.assertEqual(
            parse_junit_xml(xml),
            [
                CaseResult("pkg.T::a", PASSED, 1.0),
                CaseResult("pkg.T::b", FAILED, 2.5),
                CaseResult("c", FAILED, 0.0),
                CaseResult("pkg.T::d", SKIPPED, 1.0),
            ],
        )

    def test_accepts_bare_testsuite_root_and_bytes(self) -> None:
        xml = b'<?xml version="1.0"?><testsuite><testcase name="x"/></testsuite>'
        self.assertEqual(parse_junit_xml(xml), [CaseResult("x", PASSED, 0.0)])

    def test_empty_suites_yield_no_cases(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), [])
        self.assertEqual(parse_junit_xml(_junit()), [])

    def test_rejects_entity_payloads(self) -> None:
        payloads = [
            '<!DOCTYPE t [<!ENTITY x "boom">]><testsuites>&x;</testsuites>',
            '<!doctype testsuites SYSTEM "file:///etc/passwd"><testsuites/>',
            '<!ENTITY x "boom"><testsuites/>',
        ]
        for payload in payloads:
            with self.subTest(payload=payload), self.assertRaises(UnsafeXMLError):
                parse_junit_xml(payload)

    def test_rejects_doctype_hidden_from_text_scan(self) -> None:
        payload = '<!DOCTYPE t [<!ENTITY x "boom">]><testsuites>&x;</testsuites>'
        with self.assertRaises(UnsafeXMLError):
            parse_junit_xml(payload.encode("utf-16"))

    def test_rejects_malformed_documents(self) -> None:
        for payload in ("<testsuites>", "<report/>", _junit(_case("a", time="x"))):
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                parse_junit_xml(payload)


class AggregateTests(unittest.TestCase):
    def setUp(self) -> None:
        runs = [
            _run(stable="passed", broken="failed", regress="passed", flaky="passed"),
            _run(stable="passed", broken="failed", regress="passed", flaky="failed"),
            _run(stable="passed", broken="failed", regress="failed", flaky="passed"),
            _run(stable="passed", broken="failed", regress="failed", flaky="passed"),
        ]
        self.report = aggregate_runs(runs)
        self.by_id = {t.test_id.split("::")[1]: t for t in self.report.tests}

    def test_classifies_multi_run_transitions(self) -> None:
        statuses = {name: t.status for name, t in self.by_id.items()}
        self.assertEqual(
            statuses,
            {
                "stable": "stable_pass",
                "broken": "stable_fail",
                "regress": "newly_regressed",
                "flaky": "flaky",
            },
        )
        self.assertEqual(self.by_id["flaky"].flips, 2)
        self.assertEqual(self.by_id["flaky"].flip_rate, Fraction(2, 3))

    def test_exact_pass_rates(self) -> None:
        self.assertEqual(self.by_id["flaky"].pass_rate, Fraction(3, 4))
        self.assertEqual(self.by_id["regress"].pass_rate, Fraction(1, 2))
        self.assertEqual(self.by_id["broken"].pass_rate, Fraction(0))

    def test_ranked_by_flakiness_then_failures(self) -> None:
        ranked = [t.test_id.split("::")[1] for t in self.report.tests]
        self.assertEqual(ranked, ["flaky", "regress", "broken", "stable"])

    def test_recovery_after_failures_is_flaky(self) -> None:
        report = aggregate_runs([_run(a="failed"), _run(a="passed")])
        self.assertEqual(report.tests[0].status, "flaky")

    def test_skipped_runs_are_excluded(self) -> None:
        report = aggregate_runs(
            [
                _run(a="passed", b="skipped"),
                _run(a="skipped", b="skipped"),
                _run(a="failed"),
            ]
        )
        a, b = sorted(report.tests, key=lambda t: t.test_id)
        self.assertEqual(a.status, "newly_regressed")
        self.assertEqual((a.passed, a.failed, a.skipped), (1, 1, 1))
        self.assertEqual(a.pass_rate, Fraction(1, 2))
        self.assertEqual(a.history, (PASSED, SKIPPED, FAILED))
        self.assertEqual(b.status, "skipped")
        self.assertIsNone(b.pass_rate)
        self.assertIsNone(b.duration_p95)
        self.assertEqual(b.history, (SKIPPED, SKIPPED, None))

    def test_duration_p95_nearest_rank(self) -> None:
        runs = [
            [CaseResult("t", PASSED, float(seconds))] for seconds in range(20, 0, -1)
        ]
        self.assertEqual(aggregate_runs(runs).tests[0].duration_p95, 19.0)
        runs.append([CaseResult("t", PASSED, 100.0)])
        self.assertEqual(aggregate_runs(runs).tests[0].duration_p95, 20.0)

    def test_repeated_case_in_run_fails_if_any_attempt_failed(self) -> None:
        run = [CaseResult("t", FAILED, 1.0), CaseResult("t", PASSED, 2.0)]
        test = aggregate_runs([run]).tests[0]
        self.assertEqual((test.status, test.duration_p95), ("stable_fail", 3.0))

    def test_empty_runs(self) -> None:
        report = aggregate_runs([parse_junit_xml("<testsuites/>")])
        self.assertEqual((report.run_count, report.tests), (1, ()))
        self.assertIn("_no tests_", render_markdown(report))
        self.assertEqual(json.loads(render_json(report))["tests"], [])


class RenderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.runs = [_run(b="passed", a="failed"), _run(a="passed", b="failed")]

    def test_json_is_deterministic_and_sorted(self) -> None:
        first = render_json(aggregate_runs(self.runs))
        second = render_json(aggregate_runs(list(reversed(self.runs))))
        data = json.loads(first)
        self.assertEqual(first, json.dumps(data, indent=2, sort_keys=True) + "\n")
        self.assertEqual(data["summary"]["flaky"], 1)
        self.assertEqual(data["summary"]["newly_regressed"], 1)
        self.assertEqual(
            data["tests"][0],
            {
                "duration_p95": 1.0,
                "failed": 1,
                "flip_rate": "1/1",
                "flips": 1,
                "history": "FP",
                "pass_rate": "1/2",
                "passed": 1,
                "skipped": 0,
                "status": "flaky",
                "test_id": "pkg.T::a",
            },
        )
        self.assertEqual(json.loads(second)["tests"][0]["test_id"], "pkg.T::a")

    def test_markdown_table(self) -> None:
        markdown = render_markdown(aggregate_runs(self.runs))
        self.assertEqual(
            markdown.splitlines()[4:],
            [
                "| 1 | pkg.T::a | flaky | 50.00% (1/2) | 1 | 1 | `FP` | 1.000 |",
                "| 2 | pkg.T::b | newly_regressed | 50.00% (1/2) | 1 | 1 | `PF` "
                "| 1.000 |",
            ],
        )

    def test_markdown_escapes_pipes(self) -> None:
        report = aggregate_runs([[CaseResult("a|b", PASSED, 0.0)]])
        self.assertIn("| a\\|b |", render_markdown(report))


if __name__ == "__main__":
    unittest.main()
