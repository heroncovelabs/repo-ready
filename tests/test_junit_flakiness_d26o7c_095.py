import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d26o7c_095 import (
    FAILED,
    PASSED,
    SKIPPED,
    JUnitParseError,
    JUnitSecurityError,
    TestCaseResult,
    analyze_documents,
    analyze_runs,
    parse_junit_xml,
    render_json,
    render_markdown,
)


def _junit(*cases: str) -> str:
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<testsuites><testsuite name="suite">'
        + "".join(cases)
        + "</testsuite></testsuites>"
    )


def _case(name: str, outcome: str = PASSED, time: str = "1.0") -> str:
    body = {
        PASSED: "",
        FAILED: '<failure message="boom">trace</failure>',
        SKIPPED: "<skipped/>",
        "error": '<error message="crash"/>',
    }[outcome]
    return f'<testcase classname="pkg.T" name="{name}" time="{time}">{body}</testcase>'


class ParseTests(unittest.TestCase):
    def test_parses_outcomes_and_durations(self) -> None:
        results = parse_junit_xml(
            _junit(
                _case("ok", time="0.5"),
                _case("bad", FAILED),
                _case("crash", "error"),
                _case("skip", SKIPPED),
            )
        )
        self.assertEqual(
            results,
            [
                TestCaseResult("pkg.T.ok", PASSED, 0.5),
                TestCaseResult("pkg.T.bad", FAILED, 1.0),
                TestCaseResult("pkg.T.crash", FAILED, 1.0),
                TestCaseResult("pkg.T.skip", SKIPPED, 1.0),
            ],
        )

    def test_accepts_bare_testsuite_bytes(self) -> None:
        document = b'<testsuite><testcase name="t" time="2"/></testsuite>'
        self.assertEqual(
            parse_junit_xml(document), [TestCaseResult("t", PASSED, 2.0)]
        )

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), [])
        self.assertEqual(parse_junit_xml('<testsuite tests="0"></testsuite>'), [])

    def test_rejects_entity_payloads(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE t [<!ENTITY x "boom">]>'
            "<testsuites>&x;</testsuites>",
            '<!DOCTYPE testsuites SYSTEM "file:///etc/passwd"><testsuites/>',
            "<testsuites><!-- c --></testsuites><!ENTITY y 'z'>",
            b"<!doctype testsuites><testsuites/>",
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaises(JUnitSecurityError):
                    parse_junit_xml(payload)

    def test_rejects_malformed_documents(self) -> None:
        for payload in [
            "<testsuites>",
            "<report/>",
            '<testsuite><testcase name="t" time="soon"/></testsuite>',
            '<testsuite><testcase name="t" time="-1"/></testsuite>',
            "<testsuite><testcase/></testsuite>",
            b"\xff\xfe<testsuites/>",
        ]:
            with self.subTest(payload=payload):
                with self.assertRaises(JUnitParseError):
                    parse_junit_xml(payload)


class ClassificationTests(unittest.TestCase):
    def _report(self, runs: list[list[str]]):
        return analyze_documents([_junit(*run) for run in runs])

    def _by_id(self, report):
        return {test.identifier: test for test in report.tests}

    def test_multi_run_transitions(self) -> None:
        report = self._report(
            [
                [_case("a"), _case("b", FAILED), _case("c"), _case("d")],
                [_case("a"), _case("b", FAILED), _case("c", FAILED), _case("d")],
                [_case("a"), _case("b", FAILED), _case("c"), _case("d", FAILED)],
                [_case("a"), _case("b", FAILED), _case("c", FAILED), _case("d", FAILED)],
            ]
        )
        tests = self._by_id(report)
        a, b, c, d = (tests[f"pkg.T.{name}"] for name in "abcd")
        self.assertEqual(a.classification, "stable_pass")
        self.assertEqual(b.classification, "stable_fail")
        self.assertEqual(c.classification, "flaky")
        self.assertEqual(d.classification, "newly_regressed")
        self.assertEqual(c.pass_rate, Fraction(1, 2))
        self.assertEqual(c.flakiness, Fraction(1))
        self.assertEqual(d.pass_rate, Fraction(1, 2))
        self.assertEqual(d.flakiness, Fraction(1, 3))
        self.assertEqual(d.history_code, "PPFF")
        self.assertEqual(
            [test.identifier for test in report.tests],
            ["pkg.T.c", "pkg.T.d", "pkg.T.b", "pkg.T.a"],
        )

    def test_recovered_test_is_flaky(self) -> None:
        report = self._report([[_case("t", FAILED)], [_case("t")]])
        self.assertEqual(report.tests[0].classification, "flaky")

    def test_skipped_and_missing_runs_are_not_executions(self) -> None:
        report = self._report(
            [
                [_case("t"), _case("never", SKIPPED)],
                [_case("t", SKIPPED), _case("never", SKIPPED)],
                [],
                [_case("t", FAILED)],
            ]
        )
        (test,) = report.tests
        self.assertEqual(test.classification, "newly_regressed")
        self.assertEqual(test.history_code, "PS-F")
        self.assertEqual(test.executions, 2)
        self.assertEqual(test.pass_rate, Fraction(1, 2))
        self.assertEqual(test.flakiness, Fraction(1))
        self.assertEqual(report.skipped_tests, ("pkg.T.never",))

    def test_duration_p95_nearest_rank(self) -> None:
        runs = [
            [TestCaseResult("t", PASSED, float(seconds))] for seconds in range(1, 21)
        ]
        runs.append([TestCaseResult("t", SKIPPED, 999.0)])
        report = analyze_runs(runs)
        self.assertEqual(report.tests[0].duration_p95, 19.0)
        self.assertEqual(report.tests[0].classification, "stable_pass")

    def test_duplicate_case_in_run_counts_as_failure(self) -> None:
        report = analyze_runs(
            [[TestCaseResult("t", PASSED, 1.0), TestCaseResult("t", FAILED, 2.0)]]
        )
        self.assertEqual(report.tests[0].classification, "stable_fail")

    def test_empty_runs(self) -> None:
        report = self._report([[], []])
        self.assertEqual(report.tests, ())
        self.assertEqual(json.loads(render_json(report))["tests"], [])
        self.assertIn("_No executed tests._", render_markdown(report))


class RenderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.runs = [
            [
                TestCaseResult("z.stable", PASSED, 1.0),
                TestCaseResult("a|pipe", PASSED, 0.25),
                TestCaseResult("m.skip", SKIPPED, 0.0),
            ],
            [
                TestCaseResult("a|pipe", FAILED, 0.5),
                TestCaseResult("z.stable", PASSED, 1.0),
            ],
            [
                TestCaseResult("z.stable", PASSED, 1.5),
                TestCaseResult("a|pipe", PASSED, 0.25),
            ],
        ]

    def test_json_is_deterministic_and_ranked(self) -> None:
        first = render_json(analyze_runs(self.runs))
        second = render_json(analyze_runs([list(reversed(run)) for run in self.runs]))
        self.assertEqual(first, second)
        payload = json.loads(first)
        self.assertEqual(list(payload), sorted(payload))
        self.assertEqual(payload["run_count"], 3)
        self.assertEqual(payload["skipped_tests"], ["m.skip"])
        self.assertEqual(
            payload["summary"],
            {"flaky": 1, "newly_regressed": 0, "stable_fail": 0, "stable_pass": 1},
        )
        top = payload["tests"][0]
        self.assertEqual(
            top,
            {
                "classification": "flaky",
                "duration_p95": 0.5,
                "executions": 3,
                "failures": 1,
                "flakiness": "1/1",
                "history": "PFP",
                "identifier": "a|pipe",
                "pass_rate": "2/3",
                "passes": 2,
                "rank": 1,
            },
        )
        self.assertEqual(payload["tests"][1]["identifier"], "z.stable")

    def test_markdown_table(self) -> None:
        markdown = render_markdown(analyze_runs(self.runs))
        self.assertIn("Runs analyzed: 3", markdown)
        self.assertIn(
            "| 1 | `a\\|pipe` | flaky | 2/3 (66.67%) | 1 | 1/1 | 0.500 | `PFP` |",
            markdown,
        )
        self.assertIn(
            "| 2 | `z.stable` | stable_pass | 1/1 (100.00%) | 0 | 0/1 | 1.500 | `PPP` |",
            markdown,
        )
        self.assertIn("## Never executed\n\n- `m.skip`", markdown)


if __name__ == "__main__":
    unittest.main()
