import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d25o3_082 import (
    FAILED,
    PASSED,
    SKIPPED,
    CaseResult,
    UnsafeXMLError,
    aggregate_runs,
    analyze_junit_runs,
    parse_junit_xml,
    render_json,
    render_markdown,
)


def _junit(*cases: str) -> str:
    return (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<testsuites><testsuite name="suite">' + "".join(cases) + "</testsuite></testsuites>"
    )


def _case(name: str, body: str = "", time: str = "0.1") -> str:
    return f'<testcase classname="pkg.mod" name="{name}" time="{time}">{body}</testcase>'


PASS = ""
FAIL = '<failure message="boom">trace</failure>'
SKIP = "<skipped/>"


def _by_id(report):
    return {stats.test_id: stats for stats in report.tests}


class ParseTests(unittest.TestCase):
    def test_parses_outcomes_and_durations(self) -> None:
        results = parse_junit_xml(
            _junit(
                _case("ok", PASS, "1.5"),
                _case("bad", FAIL),
                _case("err", '<error message="x"/>'),
                _case("skip", SKIP),
                '<testcase name="bare"/>',
            )
        )
        self.assertEqual(
            results,
            [
                CaseResult("pkg.mod::ok", PASSED, 1.5),
                CaseResult("pkg.mod::bad", FAILED, 0.1),
                CaseResult("pkg.mod::err", FAILED, 0.1),
                CaseResult("pkg.mod::skip", SKIPPED, 0.1),
                CaseResult("bare", PASSED, 0.0),
            ],
        )

    def test_accepts_single_testsuite_root_and_bytes(self) -> None:
        document = b'<testsuite name="s"><testcase name="t" time="2"/></testsuite>'
        self.assertEqual(parse_junit_xml(document), [CaseResult("t", PASSED, 2.0)])

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), [])
        self.assertEqual(parse_junit_xml('<testsuite name="empty" tests="0"></testsuite>'), [])

    def test_rejects_entity_payloads(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE lolz [<!ENTITY lol "lol">]>'
            "<testsuites>&lol;</testsuites>",
            '<!DOCTYPE testsuites SYSTEM "file:///etc/passwd"><testsuites/>',
            "<!doctype testsuites><testsuites/>",
            '<testsuites><!ENTITY x "y"></testsuites>',
            b'<!DOCTYPE t [<!ENTITY a "b">]><testsuites/>',
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaises(UnsafeXMLError):
                    parse_junit_xml(payload)

    def test_rejects_malformed_input(self) -> None:
        payloads = [
            "<testsuites>",
            "<html/>",
            '<testsuite><testcase time="x" name="t"/></testsuite>',
            '<testsuite><testcase time="-1" name="t"/></testsuite>',
            '<testsuite><testcase time="1"/></testsuite>',
            "<testsuites/>".encode("utf-16"),
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaises(ValueError):
                    parse_junit_xml(payload)


class AggregateTests(unittest.TestCase):
    def test_multi_run_transitions(self) -> None:
        runs = [
            _junit(_case("steady"), _case("broken", FAIL), _case("wobbly"), _case("regress"), _case("fixed", FAIL)),
            _junit(_case("steady"), _case("broken", FAIL), _case("wobbly", FAIL), _case("regress"), _case("fixed")),
            _junit(_case("steady"), _case("broken", FAIL), _case("wobbly"), _case("regress", FAIL), _case("fixed")),
            _junit(_case("steady"), _case("broken", FAIL), _case("wobbly", FAIL), _case("regress", FAIL), _case("fixed")),
        ]
        stats = _by_id(analyze_junit_runs(runs))
        self.assertEqual(stats["pkg.mod::steady"].classification, "stable_pass")
        self.assertEqual(stats["pkg.mod::broken"].classification, "stable_fail")
        self.assertEqual(stats["pkg.mod::wobbly"].classification, "flaky")
        self.assertEqual(stats["pkg.mod::regress"].classification, "newly_regressed")
        self.assertEqual(stats["pkg.mod::fixed"].classification, "flaky")
        self.assertEqual(stats["pkg.mod::wobbly"].pass_rate, Fraction(1, 2))
        self.assertEqual(stats["pkg.mod::wobbly"].flip_rate, Fraction(1))
        self.assertEqual(stats["pkg.mod::regress"].flip_rate, Fraction(1, 3))
        self.assertEqual(stats["pkg.mod::fixed"].pass_rate, Fraction(3, 4))

    def test_skipped_runs_are_ignored_for_classification(self) -> None:
        runs = [
            _junit(_case("t"), _case("always_skip", SKIP)),
            _junit(_case("t", SKIP), _case("always_skip", SKIP)),
            _junit(_case("t", FAIL), _case("always_skip", SKIP)),
        ]
        report = analyze_junit_runs(runs)
        stats = _by_id(report)["pkg.mod::t"]
        self.assertEqual(stats.classification, "newly_regressed")
        self.assertEqual(stats.outcomes, (PASSED, SKIPPED, FAILED))
        self.assertEqual((stats.passes, stats.failures, stats.skips), (1, 1, 1))
        self.assertEqual(stats.pass_rate, Fraction(1, 2))
        self.assertEqual(report.skipped_only, ("pkg.mod::always_skip",))

    def test_duplicate_case_in_run_takes_worst_outcome(self) -> None:
        run = [CaseResult("t", PASSED, 1.0), CaseResult("t", FAILED, 2.0)]
        stats = aggregate_runs([run])
        self.assertEqual(stats.tests[0].classification, "stable_fail")

    def test_duration_p95_nearest_rank(self) -> None:
        runs = [[CaseResult("t", PASSED, float(seconds))] for seconds in range(20, 0, -1)]
        runs.append([CaseResult("t", SKIPPED, 999.0)])
        stats = aggregate_runs(runs).tests[0]
        self.assertEqual(stats.duration_p95, 19.0)
        single = aggregate_runs([[CaseResult("u", PASSED, 0.25)]]).tests[0]
        self.assertEqual(single.duration_p95, 0.25)

    def test_ranking_by_flakiness_then_failures(self) -> None:
        runs = [
            [CaseResult("b_flaky", PASSED, 0), CaseResult("a_flaky", FAILED, 0), CaseResult("fail", FAILED, 0),
             CaseResult("pass", PASSED, 0), CaseResult("regress", PASSED, 0)],
            [CaseResult("b_flaky", FAILED, 0), CaseResult("a_flaky", PASSED, 0), CaseResult("fail", FAILED, 0),
             CaseResult("pass", PASSED, 0), CaseResult("regress", PASSED, 0)],
            [CaseResult("b_flaky", PASSED, 0), CaseResult("a_flaky", FAILED, 0), CaseResult("fail", FAILED, 0),
             CaseResult("pass", PASSED, 0), CaseResult("regress", FAILED, 0)],
        ]
        order = [stats.test_id for stats in aggregate_runs(runs).tests]
        self.assertEqual(order, ["a_flaky", "b_flaky", "regress", "fail", "pass"])

    def test_empty_runs(self) -> None:
        report = analyze_junit_runs([])
        self.assertEqual((report.run_count, report.tests, report.skipped_only), (0, (), ()))
        report = analyze_junit_runs(["<testsuites/>", "<testsuites/>"])
        self.assertEqual(report.run_count, 2)
        self.assertEqual(report.tests, ())


class RenderTests(unittest.TestCase):
    RUNS = [
        _junit(_case("ok", PASS, "0.5"), _case("flip|pipe"), _case("gone", SKIP)),
        _junit(_case("ok", PASS, "1.5"), _case("flip|pipe", FAIL), _case("gone", SKIP)),
        _junit(_case("ok", PASS, "1.0"), _case("flip|pipe"), _case("gone", SKIP)),
    ]

    def test_json_is_sorted_and_deterministic(self) -> None:
        report = analyze_junit_runs(self.RUNS)
        text = render_json(report)
        self.assertEqual(text, render_json(analyze_junit_runs(self.RUNS)))
        self.assertTrue(text.endswith("\n"))
        data = json.loads(text)
        self.assertEqual(text, json.dumps(data, indent=2, sort_keys=True) + "\n")
        self.assertEqual(data["run_count"], 3)
        self.assertEqual(
            data["summary"], {"flaky": 1, "newly_regressed": 0, "stable_fail": 0, "stable_pass": 1}
        )
        self.assertEqual([t["test_id"] for t in data["tests"]], ["pkg.mod::flip|pipe", "pkg.mod::ok"])
        flaky = data["tests"][0]
        self.assertEqual(flaky["pass_rate"], 0.666667)
        self.assertEqual(flaky["pass_rate_fraction"], "2/3")
        self.assertEqual(data["tests"][1]["duration_p95"], 1.5)
        self.assertEqual(data["skipped_only"], ["pkg.mod::gone"])

    def test_markdown_table(self) -> None:
        text = render_markdown(analyze_junit_runs(self.RUNS))
        lines = text.splitlines()
        self.assertEqual(lines[0], "# Flaky test triage (3 runs)")
        self.assertEqual(lines[4], "| 1 | pkg.mod::flip\\|pipe | flaky | 2/3 | 1 | 1.00 | 0.100 |")
        self.assertEqual(lines[5], "| 2 | pkg.mod::ok | stable_pass | 3/3 | 0 | 0.00 | 1.500 |")
        self.assertIn("- pkg.mod::gone", lines)

    def test_markdown_empty_report(self) -> None:
        text = render_markdown(analyze_junit_runs(["<testsuites/>"]))
        self.assertIn("_no executed tests_", text)


if __name__ == "__main__":
    unittest.main()
