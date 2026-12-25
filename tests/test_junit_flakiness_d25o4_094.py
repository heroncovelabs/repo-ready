import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d25o4_094 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    JUnitParseError,
    analyze_runs,
    classify,
    parse_junit_xml,
    percentile_95,
    render_json,
    render_markdown,
)


def _case(name: str, outcome: str, time: str = "1.0") -> str:
    body = {
        PASSED: "",
        FAILED: "<failure message='boom'/>",
        SKIPPED: "<skipped/>",
        "error": "<error message='crash'/>",
    }[outcome]
    return f'<testcase classname="pkg.mod" name="{name}" time="{time}">{body}</testcase>'


def _run(*cases: str) -> str:
    return "<testsuites><testsuite name='s'>" + "".join(cases) + "</testsuite></testsuites>"


class ParseTests(unittest.TestCase):
    def test_parses_outcomes_and_durations(self) -> None:
        results = parse_junit_xml(
            _run(
                _case("a", PASSED, "0.5"),
                _case("b", FAILED),
                _case("c", "error"),
                _case("d", SKIPPED),
            )
        )
        self.assertEqual(results["pkg.mod::a"].outcome, PASSED)
        self.assertEqual(results["pkg.mod::a"].duration, 0.5)
        self.assertEqual(results["pkg.mod::b"].outcome, FAILED)
        self.assertEqual(results["pkg.mod::c"].outcome, FAILED)
        self.assertEqual(results["pkg.mod::d"].outcome, SKIPPED)

    def test_bare_testsuite_root_and_bytes_input(self) -> None:
        data = b'<?xml version="1.0"?><testsuite><testcase name="t" time="2"/></testsuite>'
        self.assertEqual(parse_junit_xml(data)["t"].duration, 2.0)

    def test_empty_suites_yield_no_results(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), {})
        self.assertEqual(parse_junit_xml("<testsuites><testsuite name='e'/></testsuites>"), {})

    def test_duplicate_case_keeps_worst_outcome(self) -> None:
        results = parse_junit_xml(_run(_case("a", PASSED, "1"), _case("a", FAILED, "2")))
        self.assertEqual(results["pkg.mod::a"].outcome, FAILED)
        self.assertEqual(results["pkg.mod::a"].duration, 3.0)

    def test_rejects_entity_declarations(self) -> None:
        payload = (
            '<?xml version="1.0"?>'
            '<!DOCTYPE lolz [<!ENTITY lol "lol"><!ENTITY lol2 "&lol;&lol;">]>'
            "<testsuites><testsuite><testcase name='&lol2;'/></testsuite></testsuites>"
        )
        with self.assertRaises(JUnitParseError):
            parse_junit_xml(payload)
        with self.assertRaises(JUnitParseError):
            parse_junit_xml(payload.encode())

    def test_rejects_external_entity_and_lowercase_doctype(self) -> None:
        payload = (
            '<!doctype x [<!entity xxe SYSTEM "file:///etc/passwd">]>'
            "<testsuites><testsuite><testcase name='&xxe;'/></testsuite></testsuites>"
        )
        with self.assertRaises(JUnitParseError):
            parse_junit_xml(payload)

    def test_rejects_malformed_xml_and_bad_time(self) -> None:
        with self.assertRaises(JUnitParseError):
            parse_junit_xml("<testsuites><testsuite>")
        with self.assertRaises(JUnitParseError):
            parse_junit_xml(_run(_case("a", PASSED, "fast")))
        with self.assertRaises(JUnitParseError):
            parse_junit_xml("<report/>")


class ClassifyTests(unittest.TestCase):
    def test_transitions(self) -> None:
        self.assertEqual(classify([PASSED, PASSED]), STABLE_PASS)
        self.assertEqual(classify([FAILED, FAILED]), STABLE_FAIL)
        self.assertEqual(classify([PASSED, FAILED]), NEWLY_REGRESSED)
        self.assertEqual(classify([PASSED, PASSED, FAILED, FAILED]), NEWLY_REGRESSED)
        self.assertEqual(classify([FAILED, PASSED]), FLAKY)
        self.assertEqual(classify([PASSED, FAILED, PASSED]), FLAKY)
        self.assertEqual(classify([PASSED, FAILED, PASSED, FAILED]), FLAKY)

    def test_empty_outcomes_raise(self) -> None:
        with self.assertRaises(ValueError):
            classify([])

    def test_percentile_nearest_rank(self) -> None:
        self.assertEqual(percentile_95([]), 0.0)
        self.assertEqual(percentile_95([3.0]), 3.0)
        self.assertEqual(percentile_95([float(n) for n in range(1, 21)]), 19.0)
        self.assertEqual(percentile_95([float(n) for n in range(21, 0, -1)]), 20.0)


class AnalyzeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.runs = [
            parse_junit_xml(
                _run(
                    _case("stable", PASSED, "1"),
                    _case("broken", FAILED, "2"),
                    _case("flaky", PASSED, "1"),
                    _case("regress", PASSED, "1"),
                    _case("skip", SKIPPED),
                )
            ),
            parse_junit_xml(
                _run(
                    _case("stable", PASSED, "3"),
                    _case("broken", FAILED, "2"),
                    _case("flaky", FAILED, "4"),
                    _case("regress", PASSED, "1"),
                    _case("skip", SKIPPED),
                )
            ),
            parse_junit_xml(
                _run(
                    _case("stable", SKIPPED),
                    _case("broken", FAILED, "2"),
                    _case("flaky", PASSED, "2"),
                    _case("regress", FAILED, "5"),
                )
            ),
        ]
        self.report = analyze_runs(self.runs)
        self.by_id = {t.test_id: t for t in self.report.tests}

    def test_multi_run_classification(self) -> None:
        self.assertEqual(self.by_id["pkg.mod::stable"].classification, STABLE_PASS)
        self.assertEqual(self.by_id["pkg.mod::broken"].classification, STABLE_FAIL)
        self.assertEqual(self.by_id["pkg.mod::flaky"].classification, FLAKY)
        self.assertEqual(self.by_id["pkg.mod::regress"].classification, NEWLY_REGRESSED)

    def test_exact_pass_rates_and_p95(self) -> None:
        flaky = self.by_id["pkg.mod::flaky"]
        self.assertEqual(flaky.pass_rate, Fraction(2, 3))
        self.assertEqual(flaky.flips, 2)
        self.assertEqual(flaky.duration_p95, 4.0)
        self.assertEqual(flaky.history, "PFP")

    def test_skipped_runs_are_ignored(self) -> None:
        stable = self.by_id["pkg.mod::stable"]
        self.assertEqual((stable.passed, stable.skipped, stable.executed), (2, 1, 2))
        self.assertEqual(stable.pass_rate, Fraction(1))
        self.assertEqual(stable.duration_p95, 3.0)
        self.assertEqual(stable.history, "PPS")
        self.assertEqual(self.report.skipped_only, ("pkg.mod::skip",))

    def test_absent_runs_are_ignored(self) -> None:
        late = parse_junit_xml(_run(_case("late", FAILED)))
        report = analyze_runs([{}, parse_junit_xml(_run(_case("late", PASSED))), late])
        self.assertEqual(report.tests[0].classification, NEWLY_REGRESSED)
        self.assertEqual(report.tests[0].history, "-PF")

    def test_ranking_by_flips_then_failures(self) -> None:
        self.assertEqual(
            [t.test_id for t in self.report.tests],
            ["pkg.mod::flaky", "pkg.mod::regress", "pkg.mod::broken", "pkg.mod::stable"],
        )

    def test_empty_runs(self) -> None:
        report = analyze_runs([parse_junit_xml("<testsuites/>")])
        self.assertEqual(report.tests, ())
        self.assertEqual(json.loads(render_json(report)), {"skipped_only": [], "tests": []})
        self.assertIn("_no executed tests_", render_markdown(report))


class RenderTests(unittest.TestCase):
    def setUp(self) -> None:
        runs = [
            parse_junit_xml(_run(_case("b", PASSED), _case("a", FAILED), _case("s", SKIPPED))),
            parse_junit_xml(_run(_case("a", PASSED), _case("b", FAILED))),
        ]
        self.report = analyze_runs(runs)
        self.reversed_report = analyze_runs([dict(reversed(list(r.items()))) for r in runs])

    def test_json_is_deterministic_and_sorted(self) -> None:
        output = render_json(self.report)
        self.assertEqual(output, render_json(self.reversed_report))
        payload = json.loads(output)
        self.assertEqual([t["test_id"] for t in payload["tests"]], ["pkg.mod::a", "pkg.mod::b"])
        self.assertEqual(payload["tests"][0]["pass_rate_exact"], "1/2")
        self.assertEqual(payload["tests"][0]["pass_rate"], 0.5)
        self.assertEqual(payload["skipped_only"], ["pkg.mod::s"])
        self.assertEqual(output, json.dumps(payload, indent=2, sort_keys=True) + "\n")

    def test_markdown_table(self) -> None:
        output = render_markdown(self.report)
        self.assertEqual(output, render_markdown(self.reversed_report))
        lines = output.splitlines()
        self.assertTrue(lines[0].startswith("| Rank | Test | Classification"))
        self.assertIn("| 1 | `pkg.mod::a` | flaky | 1 | 1 | 1/2 (50.0%) | 1.000 | `FP` |", lines)
        self.assertIn("| 2 | `pkg.mod::b` | newly_regressed |", lines[3])
        self.assertEqual(lines[-1], "Skipped in every run: `pkg.mod::s`")


if __name__ == "__main__":
    unittest.main()
