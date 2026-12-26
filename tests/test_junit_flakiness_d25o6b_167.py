import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d25o6b_167 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    CaseResult,
    JunitParseError,
    analyze_junit_runs,
    classify_runs,
    parse_junit_xml,
    render_json,
    render_markdown,
)


def _case(name: str, outcome: str = PASSED, time: str = "1.0") -> str:
    body = {
        PASSED: "",
        FAILED: '<failure message="boom">trace</failure>',
        SKIPPED: "<skipped/>",
        "error": '<error message="crash"/>',
    }[outcome]
    return f'<testcase classname="pkg.Mod" name="{name}" time="{time}">{body}</testcase>'


def _run(*cases: str) -> str:
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        f'<testsuites><testsuite name="s">{"".join(cases)}</testsuite></testsuites>'
    )


class ParseJunitXmlTest(unittest.TestCase):
    def test_parses_outcomes_and_durations(self) -> None:
        results = parse_junit_xml(
            _run(
                _case("b", FAILED, "2.5"),
                _case("a", PASSED, "0.25"),
                _case("c", SKIPPED),
                _case("d", "error"),
            )
        )
        self.assertEqual(
            results,
            (
                CaseResult("pkg.Mod.a", PASSED, 0.25),
                CaseResult("pkg.Mod.b", FAILED, 2.5),
                CaseResult("pkg.Mod.c", SKIPPED, 1.0),
                CaseResult("pkg.Mod.d", FAILED, 1.0),
            ),
        )

    def test_accepts_bare_testsuite_root_and_bytes(self) -> None:
        doc = b'<testsuite name="s"><testcase name="t"/></testsuite>'
        self.assertEqual(parse_junit_xml(doc), (CaseResult("t", PASSED, 0.0),))

    def test_empty_suites_yield_no_results(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), ())
        self.assertEqual(
            parse_junit_xml('<testsuite name="empty" tests="0"></testsuite>'), ()
        )

    def test_duplicate_case_in_one_run_keeps_failure(self) -> None:
        results = parse_junit_xml(
            _run(_case("t", PASSED, "1"), _case("t", FAILED, "3"))
        )
        self.assertEqual(results, (CaseResult("pkg.Mod.t", FAILED, 3.0),))

    def test_rejects_internal_entity_payload(self) -> None:
        payload = (
            '<?xml version="1.0"?>'
            '<!DOCTYPE lol [<!ENTITY lol "lol"><!ENTITY lol2 "&lol;&lol;">]>'
            "<testsuites><testsuite><testcase name='&lol2;'/></testsuite></testsuites>"
        )
        with self.assertRaises(JunitParseError):
            parse_junit_xml(payload)

    def test_rejects_external_entity_and_lowercase_doctype(self) -> None:
        payload = (
            '<!doctype x [<!ENTITY xxe SYSTEM "file:///etc/passwd">]>'
            "<testsuites>&xxe;</testsuites>"
        )
        with self.assertRaises(JunitParseError):
            parse_junit_xml(payload)
        with self.assertRaises(JunitParseError):
            parse_junit_xml(payload.encode("utf-8"))

    def test_rejects_malformed_and_unexpected_documents(self) -> None:
        for doc in (
            "<testsuites>",
            "<report/>",
            "<testsuite><testcase/></testsuite>",
            '<testsuite><testcase name="t" time="soon"/></testsuite>',
            '<testsuite><testcase name="t" time="-1"/></testsuite>',
            "<testsuite/>".encode("utf-16"),
        ):
            with self.subTest(doc=doc), self.assertRaises(JunitParseError):
                parse_junit_xml(doc)


class ClassifyRunsTest(unittest.TestCase):
    def test_multi_run_transitions(self) -> None:
        runs = [
            _run(
                _case("stable_ok"),
                _case("always_bad", FAILED),
                _case("regress"),
                _case("flip", PASSED),
                _case("recovered", FAILED),
            ),
            _run(
                _case("stable_ok"),
                _case("always_bad", FAILED),
                _case("regress"),
                _case("flip", FAILED),
                _case("recovered", PASSED),
            ),
            _run(
                _case("stable_ok"),
                _case("always_bad", FAILED),
                _case("regress", FAILED),
                _case("flip", PASSED),
                _case("recovered", PASSED),
            ),
        ]
        report = analyze_junit_runs(runs)
        by_id = {s.test_id.removeprefix("pkg.Mod."): s for s in report.tests}

        self.assertEqual(report.run_count, 3)
        self.assertEqual(by_id["stable_ok"].classification, STABLE_PASS)
        self.assertEqual(by_id["always_bad"].classification, STABLE_FAIL)
        self.assertEqual(by_id["regress"].classification, NEWLY_REGRESSED)
        self.assertEqual(by_id["flip"].classification, FLAKY)
        self.assertEqual(by_id["recovered"].classification, FLAKY)

        self.assertEqual(by_id["flip"].transitions, 2)
        self.assertEqual(by_id["flip"].pass_rate, Fraction(2, 3))
        self.assertEqual(by_id["regress"].pass_rate, Fraction(2, 3))
        self.assertEqual(by_id["always_bad"].pass_rate, Fraction(0))
        self.assertEqual(
            [s.test_id.removeprefix("pkg.Mod.") for s in report.tests],
            ["flip", "recovered", "regress", "always_bad", "stable_ok"],
        )

    def test_skipped_and_missing_runs_are_not_executions(self) -> None:
        report = analyze_junit_runs(
            [
                _run(_case("t", PASSED), _case("never", SKIPPED)),
                _run(_case("t", SKIPPED), _case("never", SKIPPED)),
                _run(_case("other")),
                _run(_case("t", PASSED)),
            ]
        )
        (stats,) = [s for s in report.tests if s.test_id == "pkg.Mod.t"]
        self.assertEqual(stats.classification, STABLE_PASS)
        self.assertEqual((stats.passes, stats.failures, stats.skips), (2, 0, 1))
        self.assertEqual(stats.pass_rate, Fraction(1))
        self.assertEqual(stats.outcomes, (PASSED, SKIPPED, "missing", PASSED))
        self.assertEqual(report.skipped_only, ("pkg.Mod.never",))

    def test_skip_between_pass_and_fail_still_regresses(self) -> None:
        report = analyze_junit_runs(
            [_run(_case("t")), _run(_case("t", SKIPPED)), _run(_case("t", FAILED))]
        )
        self.assertEqual(report.tests[0].classification, NEWLY_REGRESSED)

    def test_duration_p95_uses_nearest_rank(self) -> None:
        runs = [
            [CaseResult("t", PASSED, float(seconds))] for seconds in range(1, 21)
        ]
        runs.append([CaseResult("t", SKIPPED, 999.0)])
        self.assertEqual(classify_runs(runs).tests[0].duration_p95, 19.0)
        single = classify_runs([[CaseResult("t", FAILED, 4.5)]])
        self.assertEqual(single.tests[0].duration_p95, 4.5)

    def test_empty_inputs(self) -> None:
        for report in (
            classify_runs([]),
            analyze_junit_runs(["<testsuites/>", "<testsuite/>"]),
        ):
            self.assertEqual(report.tests, ())
            self.assertEqual(report.skipped_only, ())
        self.assertEqual(analyze_junit_runs(["<testsuites/>"]).run_count, 1)


class RenderTest(unittest.TestCase):
    def setUp(self) -> None:
        self.runs = [
            _run(_case("a|b"), _case("z", FAILED, "0.5"), _case("s", SKIPPED)),
            _run(_case("a|b", FAILED), _case("z", PASSED, "1.5")),
        ]

    def test_json_is_deterministic_and_sorted(self) -> None:
        first = render_json(analyze_junit_runs(self.runs))
        second = render_json(analyze_junit_runs(list(self.runs)))
        self.assertEqual(first, second)
        data = json.loads(first)
        self.assertEqual(list(data), sorted(data))
        self.assertEqual(
            [t["test_id"] for t in data["tests"]], ["pkg.Mod.a|b", "pkg.Mod.z"]
        )
        z = data["tests"][1]
        self.assertEqual(z["pass_rate"], "1/2")
        self.assertEqual(z["classification"], FLAKY)
        self.assertEqual(z["duration_p95"], 1.5)
        self.assertEqual(list(z), sorted(z))
        self.assertEqual(data["tests"][0]["classification"], NEWLY_REGRESSED)
        self.assertEqual(data["skipped_only"], ["pkg.Mod.s"])

    def test_markdown_table(self) -> None:
        markdown = render_markdown(analyze_junit_runs(self.runs))
        lines = markdown.splitlines()
        self.assertIn(
            "| 1 | pkg.Mod.a\\|b | newly_regressed | 1 | 1 | 1/2 (50.00%)"
            " | 1.000 |",
            lines,
        )
        self.assertIn(
            "| 2 | pkg.Mod.z | flaky | 1 | 1 | 1/2 (50.00%) | 1.500 |", lines
        )
        self.assertIn("- pkg.Mod.s", lines)
        self.assertEqual(markdown, render_markdown(analyze_junit_runs(self.runs)))


if __name__ == "__main__":
    unittest.main()
