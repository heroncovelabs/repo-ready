import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d27o9a_107 import (
    FAILED,
    FLAKY,
    NEVER_RUN,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    CaseResult,
    JUnitXMLError,
    analyze_runs,
    parse_junit_xml,
    report_to_json,
    report_to_markdown,
)


def case(name: str, outcome: str = PASSED, time: str = "0.5") -> str:
    body = {
        PASSED: "",
        FAILED: '<failure message="boom">trace</failure>',
        "error": '<error message="crash"/>',
        SKIPPED: "<skipped/>",
    }[outcome]
    return f'<testcase classname="pkg.mod" name="{name}" time="{time}">{body}</testcase>'


def run(*cases: str) -> str:
    return f'<testsuites><testsuite name="unit">{"".join(cases)}</testsuite></testsuites>'


def by_id(report):
    return {item.test_id: item for item in report}


class ParseTests(unittest.TestCase):
    def test_parses_outcomes_and_durations(self) -> None:
        xml = run(
            case("b", FAILED, "1.25"),
            case("a", PASSED),
            case("c", "error"),
            case("d", SKIPPED, "0"),
        )
        self.assertEqual(
            parse_junit_xml(xml),
            [
                CaseResult("pkg.mod::a", PASSED, 0.5),
                CaseResult("pkg.mod::b", FAILED, 1.25),
                CaseResult("pkg.mod::c", FAILED, 0.5),
                CaseResult("pkg.mod::d", SKIPPED, 0.0),
            ],
        )

    def test_single_testsuite_root_and_bytes(self) -> None:
        xml = b'<testsuite><testcase name="solo"/></testsuite>'
        self.assertEqual(parse_junit_xml(xml), [CaseResult("solo", PASSED, 0.0)])

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), [])
        self.assertEqual(parse_junit_xml(run()), [])
        self.assertEqual(analyze_runs([run(), "<testsuites/>"]), [])

    def test_rejects_entity_payloads(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE lol [<!ENTITY lol "lol">]>'
            "<testsuites>&lol;</testsuites>",
            '<!DOCTYPE t SYSTEM "file:///etc/passwd"><testsuites/>',
            "<!DOCTYPE testsuites><testsuites/>",
            '<!DOCTYPE t [<!ENTITY a "x"><!ENTITY b "&a;&a;&a;">]>'
            '<testsuites><testsuite><testcase name="&b;"/></testsuite></testsuites>',
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaisesRegex(JUnitXMLError, "DOCTYPE and ENTITY"):
                    parse_junit_xml(payload)
                with self.assertRaises(JUnitXMLError):
                    analyze_runs([run(case("a")), payload])

    def test_rejects_malformed_input(self) -> None:
        for payload in (
            "<testsuites>",
            "<report/>",
            '<testsuite><testcase classname="x"/></testsuite>',
            run(case("a", time="soon")),
            run(case("a", time="-1")),
            run(case("a"), case("a")),
        ):
            with self.subTest(payload=payload):
                with self.assertRaises(JUnitXMLError):
                    parse_junit_xml(payload)


class AnalyzeTests(unittest.TestCase):
    def test_multi_run_transitions(self) -> None:
        runs = [
            run(case("steady"), case("broken", FAILED), case("regress"), case("flip")),
            run(case("steady"), case("broken", FAILED), case("regress"), case("flip", FAILED)),
            run(case("steady"), case("broken", FAILED), case("regress", FAILED), case("flip")),
            run(case("steady"), case("broken", FAILED), case("regress", FAILED), case("flip")),
        ]
        report = by_id(analyze_runs(runs))
        self.assertEqual(report["pkg.mod::steady"].classification, STABLE_PASS)
        self.assertEqual(report["pkg.mod::broken"].classification, STABLE_FAIL)
        self.assertEqual(report["pkg.mod::regress"].classification, NEWLY_REGRESSED)
        self.assertEqual(report["pkg.mod::flip"].classification, FLAKY)
        self.assertEqual(report["pkg.mod::flip"].flips, 2)
        self.assertEqual(report["pkg.mod::flip"].pass_rate, Fraction(3, 4))
        self.assertEqual(report["pkg.mod::regress"].pass_rate, Fraction(1, 2))
        self.assertEqual(report["pkg.mod::broken"].pass_rate, Fraction(0))

    def test_recovery_after_failure_is_flaky(self) -> None:
        report = analyze_runs([run(case("t", FAILED)), run(case("t"))])
        self.assertEqual(report[0].classification, FLAKY)

    def test_skipped_runs_are_excluded_from_rates(self) -> None:
        runs = [
            run(case("t"), case("never", SKIPPED)),
            run(case("t", SKIPPED, "0"), case("never", SKIPPED)),
            run(case("t", FAILED)),
        ]
        report = by_id(analyze_runs(runs))
        regress = report["pkg.mod::t"]
        self.assertEqual(regress.classification, NEWLY_REGRESSED)
        self.assertEqual((regress.passed, regress.failed, regress.skipped), (1, 1, 1))
        self.assertEqual(regress.pass_rate, Fraction(1, 2))
        self.assertEqual(regress.duration_p95_s, 0.5)
        never = report["pkg.mod::never"]
        self.assertEqual(never.classification, NEVER_RUN)
        self.assertIsNone(never.pass_rate)
        self.assertIsNone(never.duration_p95_s)
        self.assertEqual(never.outcomes, (SKIPPED, SKIPPED, None))

    def test_duration_p95_nearest_rank(self) -> None:
        runs = [run(case("t", time=str(seconds))) for seconds in range(1, 21)]
        self.assertEqual(analyze_runs(runs)[0].duration_p95_s, 19.0)
        runs = [run(case("t", time=str(seconds))) for seconds in (3, 1, 2)]
        self.assertEqual(analyze_runs(runs)[0].duration_p95_s, 3.0)

    def test_ranked_by_flips_then_failures_then_id(self) -> None:
        runs = [
            run(case("a"), case("b", FAILED), case("c"), case("d", FAILED), case("e")),
            run(case("a", FAILED), case("b"), case("c"), case("d", FAILED), case("e", FAILED)),
            run(case("a"), case("b", FAILED), case("c"), case("d", FAILED), case("e")),
        ]
        order = [item.test_id.split("::")[1] for item in analyze_runs(runs)]
        self.assertEqual(order, ["b", "a", "e", "d", "c"])


class RenderTests(unittest.TestCase):
    RUNS = [
        run(case("ok"), case("flip|pipe"), case("gone", SKIPPED)),
        run(case("ok"), case("flip|pipe", FAILED)),
        run(case("ok", time="0.75"), case("flip|pipe")),
    ]

    def test_json_is_sorted_and_deterministic(self) -> None:
        first = report_to_json(analyze_runs(self.RUNS))
        self.assertEqual(first, report_to_json(analyze_runs(list(self.RUNS))))
        payload = json.loads(first)
        self.assertEqual(
            payload["summary"],
            {FLAKY: 1, NEWLY_REGRESSED: 0, STABLE_FAIL: 0, STABLE_PASS: 1, NEVER_RUN: 1},
        )
        self.assertEqual(
            [item["test_id"] for item in payload["tests"]],
            ["pkg.mod::flip|pipe", "pkg.mod::gone", "pkg.mod::ok"],
        )
        flaky = payload["tests"][0]
        self.assertEqual(flaky["pass_rate_fraction"], "2/3")
        self.assertAlmostEqual(flaky["pass_rate"], 2 / 3)
        self.assertEqual(flaky["outcomes"], [PASSED, FAILED, PASSED])
        self.assertEqual(payload["tests"][2]["duration_p95_s"], 0.75)
        self.assertEqual(first, json.dumps(payload, indent=2, sort_keys=True) + "\n")

    def test_markdown_table(self) -> None:
        lines = report_to_markdown(analyze_runs(self.RUNS)).splitlines()
        self.assertEqual(len(lines), 5)
        self.assertTrue(lines[0].startswith("| Rank | Test | Classification |"))
        self.assertEqual(
            lines[2],
            "| 1 | pkg.mod::flip\\|pipe | flaky | 2/3 (66.67%) | 2 | 1 | 0 | 2 | 0.500 |",
        )
        self.assertEqual(lines[3], "| 2 | pkg.mod::gone | skipped | n/a | 0 | 0 | 1 | 0 | n/a |")
        self.assertEqual(
            lines[4], "| 3 | pkg.mod::ok | stable_pass | 1/1 (100.00%) | 3 | 0 | 0 | 0 | 0.750 |"
        )

    def test_empty_report_renders(self) -> None:
        self.assertEqual(json.loads(report_to_json([]))["tests"], [])
        self.assertEqual(len(report_to_markdown([]).splitlines()), 2)


if __name__ == "__main__":
    unittest.main()
