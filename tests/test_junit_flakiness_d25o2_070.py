import json
import unittest
from decimal import Decimal
from fractions import Fraction

from repo_ready.junit_flakiness_d25o2_070 import (
    FAILED,
    FLAKY,
    MISSING,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    CaseRun,
    analyze_junit_runs,
    classify_runs,
    parse_junit_xml,
    render_json,
    render_markdown,
)


def _report(*cases: str) -> str:
    body = "\n".join(cases)
    return f'<?xml version="1.0"?>\n<testsuites><testsuite name="unit">{body}</testsuite></testsuites>'


def _passing(name: str, time: str = "0.1") -> str:
    return f'<testcase classname="pkg" name="{name}" time="{time}"/>'


def _failing(name: str, time: str = "0.1") -> str:
    return f'<testcase classname="pkg" name="{name}" time="{time}"><failure message="boom"/></testcase>'


def _skipped(name: str) -> str:
    return f'<testcase classname="pkg" name="{name}"><skipped/></testcase>'


class ParseJunitXmlTest(unittest.TestCase):
    def test_parses_statuses_and_durations(self) -> None:
        xml_text = _report(
            _passing("ok", "0.25"),
            _failing("bad"),
            '<testcase classname="pkg" name="err"><error/></testcase>',
            _skipped("skip"),
            '<testcase name="bare"/>',
        )
        self.assertEqual(
            parse_junit_xml(xml_text),
            {
                "pkg.ok": CaseRun(PASSED, Decimal("0.25")),
                "pkg.bad": CaseRun(FAILED, Decimal("0.1")),
                "pkg.err": CaseRun(FAILED, None),
                "pkg.skip": CaseRun(SKIPPED, None),
                "bare": CaseRun(PASSED, None),
            },
        )

    def test_single_testsuite_root_and_namespaces(self) -> None:
        xml_text = '<j:testsuite xmlns:j="urn:x"><j:testcase classname="c" name="n"/></j:testsuite>'
        self.assertEqual(parse_junit_xml(xml_text), {"c.n": CaseRun(PASSED, None)})

    def test_repeated_case_in_one_run_worst_status_wins(self) -> None:
        xml_text = _report(_passing("retry", "0.2"), _failing("retry", "0.3"))
        self.assertEqual(parse_junit_xml(xml_text), {"pkg.retry": CaseRun(FAILED, Decimal("0.5"))})

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), {})
        self.assertEqual(parse_junit_xml('<testsuite name="empty" tests="0"></testsuite>'), {})

    def test_rejects_doctype_and_entity_payloads(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE t [<!ENTITY x "boom">]><testsuites>&x;</testsuites>',
            '<!doctype testsuites SYSTEM "file:///etc/passwd"><testsuites/>',
            '<testsuites><!-- <!ENTITY hidden "x"> --></testsuites>',
            '<!DOCTYPE lol [<!ENTITY a "aaaa"><!ENTITY b "&a;&a;&a;">]><testsuites>&b;</testsuites>',
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaisesRegex(ValueError, "DOCTYPE or ENTITY"):
                    parse_junit_xml(payload)

    def test_rejects_malformed_input(self) -> None:
        for payload in ["", "<testsuites>", "<report/>", _report('<testcase name="t" time="soon"/>')]:
            with self.subTest(payload=payload):
                with self.assertRaises(ValueError):
                    parse_junit_xml(payload)
        with self.assertRaises(TypeError):
            parse_junit_xml(b"<testsuites/>")  # type: ignore[arg-type]


class ClassifyRunsTest(unittest.TestCase):
    def test_multi_run_transitions(self) -> None:
        runs = [
            _report(_passing("stable"), _failing("broken"), _passing("regress"), _passing("flip")),
            _report(_passing("stable"), _failing("broken"), _passing("regress"), _failing("flip")),
            _report(_passing("stable"), _failing("broken"), _failing("regress"), _passing("flip")),
            _report(_passing("stable"), _failing("broken"), _failing("regress"), _failing("flip")),
        ]
        report = analyze_junit_runs(runs)
        by_id = {test.test_id: test for test in report.tests}

        self.assertEqual(by_id["pkg.stable"].classification, STABLE_PASS)
        self.assertEqual(by_id["pkg.broken"].classification, STABLE_FAIL)
        self.assertEqual(by_id["pkg.regress"].classification, NEWLY_REGRESSED)
        self.assertEqual(by_id["pkg.flip"].classification, FLAKY)

        self.assertEqual(by_id["pkg.flip"].pass_rate, Fraction(1, 2))
        self.assertEqual(by_id["pkg.flip"].flakiness, Fraction(1))
        self.assertEqual(by_id["pkg.regress"].flakiness, Fraction(1, 3))
        self.assertEqual(by_id["pkg.broken"].pass_rate, Fraction(0))
        self.assertEqual(
            [test.test_id for test in report.tests],
            ["pkg.flip", "pkg.regress", "pkg.broken", "pkg.stable"],
        )

    def test_recovery_after_failure_is_flaky(self) -> None:
        report = analyze_junit_runs([_report(_failing("t")), _report(_passing("t"))])
        self.assertEqual(report.tests[0].classification, FLAKY)

    def test_exact_pass_rate(self) -> None:
        report = analyze_junit_runs(
            [_report(_passing("t")), _report(_failing("t")), _report(_passing("t"))]
        )
        self.assertEqual(report.tests[0].pass_rate, Fraction(2, 3))

    def test_skipped_and_missing_runs_are_not_executions(self) -> None:
        report = analyze_junit_runs(
            [
                _report(_passing("t"), _skipped("never")),
                _report(_skipped("t"), _skipped("never")),
                _report(),
                _report(_failing("t")),
            ]
        )
        (test,) = report.tests
        self.assertEqual(test.history, (PASSED, SKIPPED, MISSING, FAILED))
        self.assertEqual(test.classification, NEWLY_REGRESSED)
        self.assertEqual((test.passes, test.failures, test.skips), (1, 1, 1))
        self.assertEqual(test.pass_rate, Fraction(1, 2))
        self.assertEqual(report.skipped_only, ("pkg.never",))

    def test_duration_p95_nearest_rank(self) -> None:
        runs = [{"t": CaseRun(PASSED, Decimal(n))} for n in range(1, 21)]
        runs.append({"t": CaseRun(SKIPPED, Decimal(1000))})
        runs.append({"t": CaseRun(PASSED, None)})
        self.assertEqual(classify_runs(runs).tests[0].duration_p95, Decimal(19))
        self.assertIsNone(classify_runs([{"t": CaseRun(FAILED, None)}]).tests[0].duration_p95)

    def test_no_runs_and_empty_suites(self) -> None:
        for runs in ([], ["<testsuites/>", '<testsuite tests="0"/>']):
            with self.subTest(runs=runs):
                report = analyze_junit_runs(runs)
                self.assertEqual((report.tests, report.skipped_only), ((), ()))


class RenderTest(unittest.TestCase):
    RUNS = [
        _report(_passing("a|b", "0.5"), _failing("c"), _passing("d")),
        _report(_failing("a|b", "1.5"), _failing("c"), _passing("d")),
    ]

    def test_json_is_sorted_and_deterministic(self) -> None:
        rendered = render_json(analyze_junit_runs(self.RUNS))
        self.assertEqual(rendered, render_json(analyze_junit_runs(list(self.RUNS))))
        data = json.loads(rendered)
        self.assertEqual(list(data), sorted(data))
        self.assertEqual([test["test_id"] for test in data["tests"]], ["pkg.a|b", "pkg.c", "pkg.d"])
        self.assertEqual(
            data["tests"][0],
            {
                "classification": NEWLY_REGRESSED,
                "duration_p95": "1.5",
                "failures": 1,
                "flakiness": "1/1",
                "history": [PASSED, FAILED],
                "pass_rate": "1/2",
                "passes": 1,
                "rank": 1,
                "skips": 0,
                "test_id": "pkg.a|b",
            },
        )

    def test_markdown_table(self) -> None:
        markdown = render_markdown(analyze_junit_runs(self.RUNS))
        lines = markdown.splitlines()
        self.assertEqual(lines[0], "## Flaky test triage (2 runs)")
        self.assertEqual(
            lines[4],
            "| 1 | pkg.a\\|b | newly_regressed | 50.00% (1/2) | 1 | 1/1 | 1.5 | `PF` |",
        )
        self.assertEqual(lines[5], "| 2 | pkg.c | stable_fail | 0.00% (0/2) | 2 | 0/1 | 0.1 | `FF` |")
        self.assertEqual(lines[6], "| 3 | pkg.d | stable_pass | 100.00% (2/2) | 0 | 0/1 | 0.1 | `PP` |")


if __name__ == "__main__":
    unittest.main()
