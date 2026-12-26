import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d26o8a_095 import (
    FAILED,
    PASSED,
    SKIPPED,
    CaseResult,
    JUnitParseError,
    build_report,
    classify_runs,
    parse_junit_xml,
    render_json,
    render_markdown,
)


def _suite(*cases: str) -> str:
    return "<testsuites><testsuite name='s'>" + "".join(cases) + "</testsuite></testsuites>"


def _case(name: str, outcome: str = PASSED, time: str = "1.0") -> str:
    body = {PASSED: "", FAILED: "<failure message='boom'/>", SKIPPED: "<skipped/>"}[outcome]
    return f"<testcase classname='pkg.T' name='{name}' time='{time}'>{body}</testcase>"


def _runs(*outcome_rows: dict[str, str]) -> list[tuple[CaseResult, ...]]:
    return [
        parse_junit_xml(_suite(*(_case(name, outcome) for name, outcome in row.items())))
        for row in outcome_rows
    ]


class TestParse(unittest.TestCase):
    def test_parses_outcomes_and_durations(self) -> None:
        xml = _suite(
            _case("a", PASSED, "0.5"),
            _case("b", FAILED),
            "<testcase name='c'><error/></testcase>",
            _case("d", SKIPPED, ""),
        )
        self.assertEqual(
            parse_junit_xml(xml),
            (
                CaseResult("pkg.T.a", PASSED, 0.5),
                CaseResult("pkg.T.b", FAILED, 1.0),
                CaseResult("c", FAILED, 0.0),
                CaseResult("pkg.T.d", SKIPPED, 0.0),
            ),
        )

    def test_bare_testsuite_root(self) -> None:
        xml = "<testsuite>" + _case("a") + "</testsuite>"
        self.assertEqual(parse_junit_xml(xml.encode()), (CaseResult("pkg.T.a", PASSED, 1.0),))

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), ())
        self.assertEqual(parse_junit_xml("<testsuite name='s' tests='0'/>"), ())

    def test_rejects_entity_payloads(self) -> None:
        payloads = [
            "<?xml version='1.0'?><!DOCTYPE lolz [<!ENTITY lol 'lol'>]>"
            "<testsuites><testsuite name='&lol;'/></testsuites>",
            "<!doctype testsuites SYSTEM 'file:///etc/passwd'><testsuites/>",
            "<testsuites><!-- <!ENTITY x 'y'> --></testsuites>",
        ]
        for payload in payloads:
            with self.subTest(payload=payload), self.assertRaises(JUnitParseError):
                parse_junit_xml(payload)

    def test_rejects_malformed_documents(self) -> None:
        for payload in ["<testsuites>", "<report/>", _suite(_case("a", time="soon"))]:
            with self.subTest(payload=payload), self.assertRaises(JUnitParseError):
                parse_junit_xml(payload)


class TestClassify(unittest.TestCase):
    def test_multi_run_transitions(self) -> None:
        runs = _runs(
            {"steady": PASSED, "broken": FAILED, "regress": PASSED, "flaky": PASSED},
            {"steady": PASSED, "broken": FAILED, "regress": PASSED, "flaky": FAILED},
            {"steady": PASSED, "broken": FAILED, "regress": FAILED, "flaky": PASSED},
            {"steady": PASSED, "broken": FAILED, "regress": FAILED, "flaky": FAILED},
        )
        results, skipped_only = classify_runs(runs)
        by_id = {r.test_id: r for r in results}
        self.assertEqual(skipped_only, ())
        self.assertEqual(by_id["pkg.T.steady"].classification, "stable_pass")
        self.assertEqual(by_id["pkg.T.broken"].classification, "stable_fail")
        self.assertEqual(by_id["pkg.T.regress"].classification, "newly_regressed")
        self.assertEqual(by_id["pkg.T.flaky"].classification, "flaky")
        self.assertEqual(by_id["pkg.T.flaky"].flips, 3)
        self.assertEqual(by_id["pkg.T.regress"].pass_rate, Fraction(1, 2))
        self.assertEqual(
            [r.test_id for r in results],
            ["pkg.T.flaky", "pkg.T.regress", "pkg.T.broken", "pkg.T.steady"],
        )

    def test_recovery_after_failure_is_flaky(self) -> None:
        results, _ = classify_runs(_runs({"t": FAILED}, {"t": PASSED}))
        self.assertEqual(results[0].classification, "flaky")

    def test_skipped_runs_do_not_count(self) -> None:
        runs = _runs(
            {"t": PASSED, "never": SKIPPED},
            {"t": SKIPPED, "never": SKIPPED},
            {"t": FAILED},
        )
        results, skipped_only = classify_runs(runs)
        self.assertEqual(skipped_only, ("pkg.T.never",))
        (result,) = results
        self.assertEqual(result.classification, "newly_regressed")
        self.assertEqual((result.passed, result.failed, result.skipped), (1, 1, 1))
        self.assertEqual(result.pass_rate, Fraction(1, 2))

    def test_exact_pass_rate_and_p95(self) -> None:
        runs = [
            (CaseResult("t", PASSED if i % 3 else FAILED, float(i)),) for i in range(1, 21)
        ]
        (result,) = classify_runs(runs)[0]
        self.assertEqual(result.pass_rate, Fraction(14, 20))
        self.assertEqual(result.duration_p95, 19.0)

    def test_duplicate_cases_in_one_run_merge_worst_outcome(self) -> None:
        run = (CaseResult("t", PASSED, 1.0), CaseResult("t", FAILED, 2.0))
        (result,) = classify_runs([run])[0]
        self.assertEqual((result.failed, result.duration_p95), (1, 3.0))

    def test_empty_runs(self) -> None:
        self.assertEqual(classify_runs([]), ((), ()))
        report = build_report([parse_junit_xml("<testsuites/>")])
        self.assertEqual(report["runs"], 1)
        self.assertEqual(report["tests"], [])
        self.assertIn("_no executed tests_", render_markdown(report))


class TestRender(unittest.TestCase):
    def setUp(self) -> None:
        self.runs = _runs(
            {"b|pipe": PASSED, "a": FAILED, "s": SKIPPED},
            {"b|pipe": FAILED, "a": FAILED},
        )

    def test_json_is_deterministic_and_sorted(self) -> None:
        first = render_json(build_report(self.runs))
        second = render_json(build_report(self.runs))
        self.assertEqual(first, second)
        data = json.loads(first)
        self.assertEqual(list(data), sorted(data))
        self.assertEqual([t["test_id"] for t in data["tests"]], ["pkg.T.b|pipe", "pkg.T.a"])
        self.assertEqual(data["tests"][0]["pass_rate_exact"], "1/2")
        self.assertEqual(data["skipped_only"], ["pkg.T.s"])
        self.assertEqual(data["summary"]["newly_regressed"], 1)
        self.assertEqual(data["summary"]["stable_fail"], 1)

    def test_markdown_table(self) -> None:
        markdown = render_markdown(build_report(self.runs))
        self.assertIn("| 1 | pkg.T.b\\|pipe | newly_regressed | 1/2 | 1 | 1 | 0 | 1 | 1.000 |", markdown)
        self.assertIn("| 2 | pkg.T.a | stable_fail | 0/2 | 0 | 2 | 0 | 0 | 1.000 |", markdown)
        self.assertIn("- pkg.T.s", markdown)


if __name__ == "__main__":
    unittest.main()
