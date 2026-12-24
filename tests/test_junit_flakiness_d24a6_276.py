import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d24a6_276 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    JUnitParseError,
    analyze_runs,
    parse_junit_run,
    render_json,
    render_markdown,
)


def _report(*cases: str) -> str:
    body = "".join(cases)
    return f'<?xml version="1.0"?><testsuites><testsuite name="s">{body}</testsuite></testsuites>'


def _case(name: str, outcome: str = PASSED, time: str = "0.1") -> str:
    child = {PASSED: "", FAILED: '<failure message="boom"/>', SKIPPED: "<skipped/>"}[outcome]
    return f'<testcase classname="pkg.T" name="{name}" time="{time}">{child}</testcase>'


def _runs(*histories: dict[str, str]) -> list[str]:
    return [_report(*(_case(name, outcome) for name, outcome in run.items())) for run in histories]


class ParseJUnitRunTests(unittest.TestCase):
    def test_parses_outcomes_and_durations(self) -> None:
        xml = _report(
            _case("ok", PASSED, "1.5"),
            _case("bad", FAILED),
            '<testcase classname="pkg.T" name="err"><error/></testcase>',
            _case("skip", SKIPPED),
        )
        results = parse_junit_run(xml)
        self.assertEqual(results["pkg.T::ok"].outcome, PASSED)
        self.assertEqual(results["pkg.T::ok"].duration, 1.5)
        self.assertEqual(results["pkg.T::bad"].outcome, FAILED)
        self.assertEqual(results["pkg.T::err"].outcome, FAILED)
        self.assertEqual(results["pkg.T::err"].duration, 0.0)
        self.assertEqual(results["pkg.T::skip"].outcome, SKIPPED)

    def test_accepts_bare_testsuite_root_and_bytes(self) -> None:
        xml = b'<testsuite name="s"><testcase name="solo" time="2"/></testsuite>'
        self.assertEqual(parse_junit_run(xml)["solo"].duration, 2.0)

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_run("<testsuites/>"), {})
        self.assertEqual(parse_junit_run('<testsuite name="s" tests="0"></testsuite>'), {})

    def test_duplicate_case_keeps_worst_outcome(self) -> None:
        xml = _report(_case("dup", PASSED, "1"), _case("dup", FAILED, "3"))
        result = parse_junit_run(xml)["pkg.T::dup"]
        self.assertEqual((result.outcome, result.duration), (FAILED, 3.0))

    def test_rejects_entity_payloads(self) -> None:
        payloads = [
            '<!DOCTYPE x [<!ENTITY a "aaaa">]><testsuites>&a;</testsuites>',
            '<?xml version="1.0"?><!doctype testsuites SYSTEM "file:///etc/passwd"><testsuites/>',
            '<testsuites><!-- <!ENTITY hidden "x"> --></testsuites>',
            '<testsuites><testsuite name="&undefined;"/></testsuites>',
        ]
        for payload in payloads:
            with self.subTest(payload=payload), self.assertRaises(JUnitParseError):
                parse_junit_run(payload)

    def test_rejects_malformed_documents(self) -> None:
        for payload in ["<testsuites>", "<html/>", _report(_case("t", time="abc")),
                        _report(_case("t", time="-1")), "<testsuite><testcase/></testsuite>"]:
            with self.subTest(payload=payload), self.assertRaises(JUnitParseError):
                parse_junit_run(payload)


class AnalyzeRunsTests(unittest.TestCase):
    def test_multi_run_transitions(self) -> None:
        histories = {
            "steady": (PASSED, PASSED, PASSED),
            "broken": (FAILED, FAILED, FAILED),
            "regress": (PASSED, PASSED, FAILED),
            "flip": (PASSED, FAILED, PASSED),
            "fixed": (FAILED, PASSED, PASSED),
        }
        runs = _runs(*({name: h[i] for name, h in histories.items()} for i in range(3)))
        report = analyze_runs(runs)
        by_id = {test.test_id.split("::")[1]: test for test in report.tests}
        self.assertEqual(by_id["steady"].classification, STABLE_PASS)
        self.assertEqual(by_id["broken"].classification, STABLE_FAIL)
        self.assertEqual(by_id["regress"].classification, NEWLY_REGRESSED)
        self.assertEqual(by_id["flip"].classification, FLAKY)
        self.assertEqual(by_id["fixed"].classification, FLAKY)
        self.assertEqual(by_id["flip"].pass_rate, Fraction(2, 3))
        self.assertEqual(by_id["flip"].flakiness, Fraction(1))
        self.assertEqual(report.run_count, 3)
        self.assertEqual(
            report.counts(), {FLAKY: 2, NEWLY_REGRESSED: 1, STABLE_FAIL: 1, STABLE_PASS: 1}
        )

    def test_ranking_by_flakiness_then_failures(self) -> None:
        runs = _runs(
            {"a_steady": PASSED, "b_broken": FAILED, "c_flip": PASSED, "d_regress": PASSED},
            {"a_steady": PASSED, "b_broken": FAILED, "c_flip": FAILED, "d_regress": FAILED},
            {"a_steady": PASSED, "b_broken": FAILED, "c_flip": PASSED, "d_regress": FAILED},
        )
        ranked = [test.test_id for test in analyze_runs(runs).tests]
        self.assertEqual(
            ranked, ["pkg.T::c_flip", "pkg.T::d_regress", "pkg.T::b_broken", "pkg.T::a_steady"]
        )

    def test_skipped_and_missing_runs_are_not_executions(self) -> None:
        runs = _runs(
            {"sometimes": PASSED, "never": SKIPPED},
            {"sometimes": SKIPPED, "never": SKIPPED},
            {"never": SKIPPED},
            {"sometimes": FAILED},
        )
        report = analyze_runs(runs)
        self.assertEqual(report.skipped, ("pkg.T::never",))
        (test,) = report.tests
        self.assertEqual(test.outcomes, (PASSED, FAILED))
        self.assertEqual(test.classification, NEWLY_REGRESSED)
        self.assertEqual(test.pass_rate, Fraction(1, 2))

    def test_duration_p95_nearest_rank(self) -> None:
        runs = [_report(_case("t", PASSED, str(seconds))) for seconds in range(1, 21)]
        runs.append(_report(_case("t", SKIPPED, "999")))
        (test,) = analyze_runs(runs).tests
        self.assertEqual(test.duration_p95, 19.0)
        (single,) = analyze_runs([_report(_case("t", FAILED, "4.25"))]).tests
        self.assertEqual(single.duration_p95, 4.25)

    def test_empty_inputs(self) -> None:
        for runs in ([], ["<testsuites/>", '<testsuite name="empty"/>']):
            with self.subTest(runs=runs):
                report = analyze_runs(runs)
                self.assertEqual((report.tests, report.skipped), ((), ()))
                self.assertEqual(json.loads(render_json(report))["tests"], [])
                self.assertIn("_no executed tests_", render_markdown(report))


class RenderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.histories = (
            {"z_pass": PASSED, "flip|pipe": FAILED, "gone": SKIPPED},
            {"z_pass": PASSED, "flip|pipe": PASSED, "gone": SKIPPED},
        )
        self.runs = _runs(*self.histories)

    def test_json_is_deterministic_and_sorted(self) -> None:
        first = render_json(analyze_runs(self.runs))
        reordered = _runs(*(dict(reversed(run.items())) for run in self.histories))
        self.assertEqual(first, render_json(analyze_runs(reordered)))
        payload = json.loads(first)
        self.assertEqual(list(payload), sorted(payload))
        self.assertEqual(payload["skipped"], ["pkg.T::gone"])
        top = payload["tests"][0]
        self.assertEqual(top["test_id"], "pkg.T::flip|pipe")
        self.assertEqual(top["rank"], 1)
        self.assertEqual(top["pass_rate"], "1/2")
        self.assertEqual(top["classification"], FLAKY)
        self.assertEqual(payload["tests"][1]["pass_rate"], "1/1")

    def test_markdown_table(self) -> None:
        markdown = render_markdown(analyze_runs(self.runs))
        self.assertIn("## Flaky test triage (2 runs)", markdown)
        rows = [line for line in markdown.splitlines() if line.startswith("| 1 ")]
        self.assertEqual(
            rows, ["| 1 | `pkg.T::flip\\|pipe` | flaky | 1/2 (50.0%) | 1 | 1 | 0.100 |"]
        )
        self.assertIn("Skipped in every run: `pkg.T::gone`", markdown)


if __name__ == "__main__":
    unittest.main()
