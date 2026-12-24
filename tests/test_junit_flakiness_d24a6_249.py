import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d24a6_249 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    CaseResult,
    analyze_runs,
    classify_outcomes,
    parse_junit_xml,
    render_json,
    render_markdown,
)


def _case(name, outcome="pass", time=None):
    time_attr = "" if time is None else f' time="{time}"'
    body = {
        "pass": "",
        "fail": "<failure message='boom'>trace</failure>",
        "error": "<error type='RuntimeError'/>",
        "skip": "<skipped/>",
    }[outcome]
    return f'<testcase classname="pkg" name="{name}"{time_attr}>{body}</testcase>'


def _report(*cases):
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        f'<testsuites><testsuite name="unit">{"".join(cases)}</testsuite></testsuites>'
    )


class ParseJunitXmlTest(unittest.TestCase):
    def test_parses_statuses_and_durations(self) -> None:
        results = parse_junit_xml(
            _report(
                _case("b_fail", "fail", "0.5"),
                _case("a_ok", "pass", "1.25"),
                _case("c_err", "error"),
                _case("d_skip", "skip", "0"),
            )
        )
        self.assertEqual(
            results,
            (
                CaseResult("pkg.a_ok", PASSED, 1.25),
                CaseResult("pkg.b_fail", FAILED, 0.5),
                CaseResult("pkg.c_err", FAILED, None),
                CaseResult("pkg.d_skip", SKIPPED, 0.0),
            ),
        )

    def test_repeated_case_in_one_run_keeps_worst_status(self) -> None:
        results = parse_junit_xml(
            _report(_case("t", "fail", "1"), _case("t", "pass", "2"))
        )
        self.assertEqual(results, (CaseResult("pkg.t", FAILED, 3.0),))

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), ())
        self.assertEqual(parse_junit_xml('<testsuite name="x" tests="0"/>'), ())

    def test_rejects_doctype_and_entities(self) -> None:
        payloads = [
            '<!DOCTYPE testsuites [<!ENTITY x "boom">]><testsuites>&x;</testsuites>',
            '<?xml version="1.0"?>\n<!doctype testsuites SYSTEM "file:///etc/passwd">'
            "<testsuites/>",
            '<testsuites><!-- <!ENTITY y "z"> --></testsuites>',
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaisesRegex(ValueError, "DOCTYPE or ENTITY"):
                    parse_junit_xml(payload)

    def test_rejects_malformed_input(self) -> None:
        for payload in ["", "<testsuites>", "<html/>"]:
            with self.subTest(payload=payload):
                with self.assertRaises(ValueError):
                    parse_junit_xml(payload)
        with self.assertRaises(ValueError):
            parse_junit_xml(_report(_case("t", "pass", "nan")))
        with self.assertRaises(TypeError):
            parse_junit_xml(b"<testsuites/>")


class ClassifyOutcomesTest(unittest.TestCase):
    def test_transitions(self) -> None:
        cases = {
            (PASSED, PASSED): STABLE_PASS,
            (FAILED,): STABLE_FAIL,
            (PASSED, PASSED, FAILED, FAILED): NEWLY_REGRESSED,
            (PASSED, FAILED, PASSED): FLAKY,
            (FAILED, PASSED): FLAKY,
            (PASSED, FAILED, PASSED, FAILED): FLAKY,
        }
        for outcomes, expected in cases.items():
            with self.subTest(outcomes=outcomes):
                self.assertEqual(classify_outcomes(outcomes), expected)

    def test_requires_outcomes(self) -> None:
        with self.assertRaises(ValueError):
            classify_outcomes(())


class AnalyzeRunsTest(unittest.TestCase):
    def setUp(self) -> None:
        self.reports = [
            _report(
                _case("stable", "pass", "1"),
                _case("regress", "pass", "2"),
                _case("flaky", "fail", "3"),
                _case("broken", "fail"),
                _case("skipped", "skip"),
            ),
            _report(
                _case("stable", "pass", "2"),
                _case("regress", "pass", "4"),
                _case("flaky", "pass", "1"),
                _case("broken", "error"),
                _case("skipped", "skip"),
            ),
            _report(
                _case("stable", "skip", "99"),
                _case("regress", "fail", "6"),
                _case("flaky", "fail", "2"),
                _case("skipped", "skip"),
            ),
        ]
        self.report = analyze_runs(self.reports)

    def test_classifies_and_ranks(self) -> None:
        tests = {t.identifier: t for t in self.report.tests}
        self.assertEqual(
            [t.identifier for t in self.report.tests],
            ["pkg.flaky", "pkg.regress", "pkg.broken", "pkg.stable"],
        )
        self.assertEqual(tests["pkg.flaky"].classification, FLAKY)
        self.assertEqual(tests["pkg.flaky"].flips, 2)
        self.assertEqual(tests["pkg.flaky"].pass_rate, Fraction(1, 3))
        self.assertEqual(tests["pkg.regress"].classification, NEWLY_REGRESSED)
        self.assertEqual(tests["pkg.broken"].classification, STABLE_FAIL)
        self.assertEqual(tests["pkg.broken"].history, (FAILED, FAILED, None))
        self.assertEqual(tests["pkg.stable"].classification, STABLE_PASS)
        self.assertEqual(self.report.never_executed, ("pkg.skipped",))

    def test_skipped_runs_excluded_from_rate_and_duration(self) -> None:
        stable = next(t for t in self.report.tests if t.identifier == "pkg.stable")
        self.assertEqual((stable.passes, stable.executed), (2, 2))
        self.assertEqual(stable.pass_rate, Fraction(1))
        self.assertEqual(stable.duration_p95, 2.0)

    def test_duration_p95_uses_nearest_rank(self) -> None:
        reports = [_report(_case("t", "pass", str(i))) for i in range(1, 21)]
        (test,) = analyze_runs(reports).tests
        self.assertEqual(test.duration_p95, 19.0)
        self.assertIsNone(next(
            t for t in self.report.tests if t.identifier == "pkg.broken"
        ).duration_p95)

    def test_empty_inputs(self) -> None:
        for reports in ([], ["<testsuites/>", "<testsuites></testsuites>"]):
            with self.subTest(reports=reports):
                report = analyze_runs(reports)
                self.assertEqual(report.tests, ())
                self.assertEqual(report.never_executed, ())

    def test_entity_payload_in_any_run_fails_closed(self) -> None:
        reports = [
            self.reports[0],
            '<!DOCTYPE t [<!ENTITY a "aaaa">]><testsuites>&a;</testsuites>',
        ]
        with self.assertRaises(ValueError):
            analyze_runs(reports)


class RenderTest(unittest.TestCase):
    def setUp(self) -> None:
        self.reports = [
            _report(_case("a|b", "pass", "1"), _case("z", "fail", "0.5")),
            _report(_case("a|b", "fail", "2"), _case("z", "pass")),
            _report(_case("a|b", "pass", "3")),
        ]

    def test_json_is_deterministic_and_sorted(self) -> None:
        rendered = render_json(analyze_runs(self.reports))
        self.assertEqual(rendered, render_json(analyze_runs(self.reports)))
        payload = json.loads(rendered)
        self.assertEqual(rendered, json.dumps(payload, indent=2, sort_keys=True) + "\n")
        self.assertEqual(payload["run_count"], 3)
        self.assertEqual(
            payload["summary"],
            {
                "flaky": 2,
                "never_executed": 0,
                "newly_regressed": 0,
                "stable_fail": 0,
                "stable_pass": 0,
            },
        )
        first = payload["tests"][0]
        self.assertEqual(first["identifier"], "pkg.a|b")
        self.assertEqual(first["pass_rate"], "2/3")
        self.assertEqual(first["history"], "PFP")
        self.assertEqual(first["duration_p95"], 3.0)
        self.assertEqual(payload["tests"][1]["history"], "FP-")

    def test_markdown_table(self) -> None:
        self.assertEqual(
            render_markdown(analyze_runs(self.reports)),
            "| Rank | Test | Classification | Pass rate | Failures | Flips "
            "| p95 duration (s) | History |\n"
            "| ---: | --- | --- | ---: | ---: | ---: | ---: | --- |\n"
            "| 1 | pkg.a\\|b | flaky | 2/3 (66.67%) | 1 | 2 | 3.000 | `PFP` |\n"
            "| 2 | pkg.z | flaky | 1/2 (50.00%) | 1 | 1 | 0.500 | `FP-` |\n",
        )

    def test_markdown_lists_never_executed(self) -> None:
        rendered = render_markdown(analyze_runs([_report(_case("s", "skip"))]))
        self.assertTrue(rendered.endswith("\nNever executed: pkg.s\n"))


if __name__ == "__main__":
    unittest.main()
