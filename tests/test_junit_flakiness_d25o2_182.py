import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d25o2_182 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    TestResult,
    analyze_junit_runs,
    parse_junit_run,
    to_json,
    to_markdown,
)


def _case(name: str, outcome: str, time: str = "1.0") -> str:
    body = {
        PASSED: "",
        FAILED: '<failure message="boom">trace</failure>',
        SKIPPED: "<skipped/>",
    }[outcome]
    return f'<testcase classname="pkg.T" name="{name}" time="{time}">{body}</testcase>'


def _run(*cases: str) -> str:
    return f'<testsuites><testsuite name="s">{"".join(cases)}</testsuite></testsuites>'


def _by_id(report):
    return {test.test_id: test for test in report.tests}


class ParseJunitRunTest(unittest.TestCase):
    def test_parses_outcomes_and_durations(self) -> None:
        xml = _run(
            _case("ok", PASSED, "0.5"),
            _case("bad", FAILED),
            '<testcase classname="pkg.T" name="err"><error/></testcase>',
            _case("skip", SKIPPED),
        )
        self.assertEqual(
            parse_junit_run(xml),
            (
                TestResult("pkg.T.ok", PASSED, 0.5),
                TestResult("pkg.T.bad", FAILED, 1.0),
                TestResult("pkg.T.err", FAILED, 0.0),
                TestResult("pkg.T.skip", SKIPPED, 1.0),
            ),
        )

    def test_single_testsuite_root_and_namespaces(self) -> None:
        xml = '<testsuite xmlns="urn:x"><testcase name="a"/></testsuite>'
        self.assertEqual(parse_junit_run(xml), (TestResult("a", PASSED, 0.0),))

    def test_empty_suites_yield_no_results(self) -> None:
        self.assertEqual(parse_junit_run("<testsuites/>"), ())
        self.assertEqual(parse_junit_run('<testsuite name="s" tests="0"></testsuite>'), ())

    def test_rejects_doctype_and_entities(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE t [<!ENTITY x "boom">]><testsuites>&x;</testsuites>',
            '<!DOCTYPE testsuites SYSTEM "file:///etc/passwd"><testsuites/>',
            "<testsuites><!-- x --></testsuites><!ENTITY y 'z'>",
            '<!doctype testsuites><testsuites/>',
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaisesRegex(ValueError, "DOCTYPE or ENTITY"):
                    parse_junit_run(payload)

    def test_rejects_malformed_empty_and_foreign_documents(self) -> None:
        for payload in ["", "   ", "<testsuites>", "<html/>"]:
            with self.subTest(payload=payload):
                with self.assertRaises(ValueError):
                    parse_junit_run(payload)
        with self.assertRaises(TypeError):
            parse_junit_run(b"<testsuites/>")

    def test_rejects_invalid_time(self) -> None:
        with self.assertRaisesRegex(ValueError, "invalid time"):
            parse_junit_run(_run(_case("a", PASSED, "-1")))
        with self.assertRaisesRegex(ValueError, "invalid time"):
            parse_junit_run(_run(_case("a", PASSED, "soon")))


class AggregateRunsTest(unittest.TestCase):
    def test_multi_run_transitions(self) -> None:
        histories = {
            "always_ok": [PASSED, PASSED, PASSED, PASSED],
            "always_bad": [FAILED, FAILED, FAILED, FAILED],
            "regressed": [PASSED, PASSED, FAILED, FAILED],
            "flips": [PASSED, FAILED, PASSED, FAILED],
            "recovered": [FAILED, FAILED, PASSED, PASSED],
        }
        runs = [
            _run(*(_case(name, history[i]) for name, history in histories.items()))
            for i in range(4)
        ]
        tests = _by_id(analyze_junit_runs(runs))

        expected = {
            "always_ok": (STABLE_PASS, Fraction(1), 0),
            "always_bad": (STABLE_FAIL, Fraction(0), 0),
            "regressed": (NEWLY_REGRESSED, Fraction(1, 2), 1),
            "flips": (FLAKY, Fraction(1, 2), 3),
            "recovered": (FLAKY, Fraction(1, 2), 1),
        }
        for name, (classification, pass_rate, flips) in expected.items():
            with self.subTest(name=name):
                test = tests[f"pkg.T.{name}"]
                self.assertEqual(test.classification, classification)
                self.assertEqual(test.pass_rate, pass_rate)
                self.assertEqual(test.flips, flips)

    def test_regression_in_latest_run_only(self) -> None:
        runs = [_run(_case("a", PASSED)), _run(_case("a", PASSED)), _run(_case("a", FAILED))]
        test = _by_id(analyze_junit_runs(runs))["pkg.T.a"]
        self.assertEqual(test.classification, NEWLY_REGRESSED)
        self.assertEqual(test.pass_rate, Fraction(2, 3))

    def test_skipped_runs_are_ignored(self) -> None:
        runs = [
            _run(_case("a", PASSED), _case("never", SKIPPED)),
            _run(_case("a", SKIPPED), _case("never", SKIPPED)),
            _run(_case("a", PASSED)),
        ]
        report = analyze_junit_runs(runs)
        test = _by_id(report)["pkg.T.a"]
        self.assertEqual(test.classification, STABLE_PASS)
        self.assertEqual((test.passes, test.failures, test.skips), (2, 0, 1))
        self.assertEqual(report.always_skipped, ("pkg.T.never",))

    def test_skip_between_pass_and_fail_still_regresses(self) -> None:
        runs = [_run(_case("a", PASSED)), _run(_case("a", SKIPPED)), _run(_case("a", FAILED))]
        test = _by_id(analyze_junit_runs(runs))["pkg.T.a"]
        self.assertEqual(test.classification, NEWLY_REGRESSED)
        self.assertEqual(test.flips, 1)

    def test_empty_runs(self) -> None:
        report = analyze_junit_runs(["<testsuites/>", "<testsuite/>"])
        self.assertEqual((report.tests, report.always_skipped), ((), ()))
        self.assertEqual(analyze_junit_runs([]).tests, ())

    def test_duration_p95_nearest_rank(self) -> None:
        runs = [_run(_case("a", PASSED, str(t))) for t in range(1, 21)]
        runs.append(_run(_case("a", SKIPPED, "999")))
        test = _by_id(analyze_junit_runs(runs))["pkg.T.a"]
        self.assertEqual(test.duration_p95, 19.0)

    def test_repeated_case_within_run_failure_wins(self) -> None:
        runs = [_run(_case("a", PASSED, "1"), _case("a", FAILED, "2"))]
        test = _by_id(analyze_junit_runs(runs))["pkg.T.a"]
        self.assertEqual((test.classification, test.duration_p95), (STABLE_FAIL, 3.0))


class RenderTest(unittest.TestCase):
    RUNS = [
        _run(_case("z_flaky", PASSED), _case("b_fail", FAILED), _case("a_ok", PASSED),
             _case("a_fail", FAILED)),
        _run(_case("z_flaky", FAILED), _case("b_fail", FAILED), _case("a_ok", PASSED),
             _case("a_fail", FAILED)),
        _run(_case("z_flaky", PASSED), _case("b_fail", FAILED), _case("a_ok", PASSED)),
    ]

    def test_ranked_by_flips_then_failures_then_id(self) -> None:
        report = analyze_junit_runs(self.RUNS)
        self.assertEqual(
            [test.test_id for test in report.tests],
            ["pkg.T.z_flaky", "pkg.T.b_fail", "pkg.T.a_fail", "pkg.T.a_ok"],
        )

    def test_json_is_deterministic_and_sorted(self) -> None:
        rendered = to_json(analyze_junit_runs(self.RUNS))
        self.assertEqual(rendered, to_json(analyze_junit_runs(list(self.RUNS))))
        payload = json.loads(rendered)
        self.assertEqual(rendered, json.dumps(payload, indent=2, sort_keys=True) + "\n")
        first = payload["tests"][0]
        self.assertEqual(first["test_id"], "pkg.T.z_flaky")
        self.assertEqual(first["classification"], FLAKY)
        self.assertEqual(first["pass_rate"], "2/3")
        self.assertEqual(first["pass_rate_float"], 0.666667)
        self.assertEqual(first["rank"], 1)
        self.assertNotIn("boom", rendered)

    def test_markdown_table(self) -> None:
        markdown = to_markdown(analyze_junit_runs(self.RUNS))
        lines = markdown.splitlines()
        self.assertTrue(lines[0].startswith("| Rank | Test | Classification |"))
        self.assertEqual(
            lines[2],
            "| 1 | `pkg.T.z_flaky` | flaky | 2/3 (66.67%) | 2 | 1 | 0 | 2 | 1.000 |",
        )
        self.assertEqual(len(lines), 6)

    def test_markdown_escapes_pipes_and_lists_skipped(self) -> None:
        runs = [_run(_case("a|b", PASSED), _case("s", SKIPPED))]
        markdown = to_markdown(analyze_junit_runs(runs))
        self.assertIn("`pkg.T.a\\|b`", markdown)
        self.assertIn("Always skipped: `pkg.T.s`", markdown)


if __name__ == "__main__":
    unittest.main()
