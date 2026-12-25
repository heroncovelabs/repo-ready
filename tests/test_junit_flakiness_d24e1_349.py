import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d24e1_349 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    analyze_runs,
    parse_junit_run,
    render_json,
    render_markdown,
)


def _case(name, outcome="pass", time="0.1"):
    body = {
        "pass": "",
        "fail": "<failure message='boom'>trace</failure>",
        "error": "<error/>",
        "skip": "<skipped/>",
    }[outcome]
    time_attr = f' time="{time}"' if time is not None else ""
    return f'<testcase classname="pkg.Mod" name="{name}"{time_attr}>{body}</testcase>'


def _run(*cases):
    return f'<testsuites><testsuite name="s">{"".join(cases)}</testsuite></testsuites>'


def _by_id(report):
    return {test.identifier: test for test in report.tests}


class ParseJunitRunTest(unittest.TestCase):
    def test_statuses_and_durations(self):
        results = parse_junit_run(
            _run(
                _case("a"),
                _case("b", "fail"),
                _case("c", "error"),
                _case("d", "skip", time=None),
            )
        )
        self.assertEqual(
            {key: result.status for key, result in results.items()},
            {
                "pkg.Mod.a": PASSED,
                "pkg.Mod.b": FAILED,
                "pkg.Mod.c": FAILED,
                "pkg.Mod.d": SKIPPED,
            },
        )
        self.assertEqual(results["pkg.Mod.a"].duration, 0.1)
        self.assertIsNone(results["pkg.Mod.d"].duration)

    def test_bare_testsuite_root_and_namespaces(self):
        xml = (
            '<testsuite xmlns="urn:x"><testcase name="t" time="2"/></testsuite>'
        )
        self.assertEqual(parse_junit_run(xml)["t"].status, PASSED)

    def test_duplicate_case_keeps_worst_status(self):
        results = parse_junit_run(
            _run(_case("a", time="1"), _case("a", "fail", time="3"))
        )
        self.assertEqual(results["pkg.Mod.a"].status, FAILED)
        self.assertEqual(results["pkg.Mod.a"].duration, 3.0)

    def test_empty_inputs(self):
        self.assertEqual(parse_junit_run(""), {})
        self.assertEqual(parse_junit_run("<testsuites/>"), {})
        self.assertEqual(parse_junit_run('<testsuite name="e" tests="0"/>'), {})

    def test_rejects_doctype_and_entity_payloads(self):
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE x [<!ENTITY a "b">]><testsuites/>',
            '<!doctype testsuites><testsuites/>',
            '<!-- c --><!DOCTYPE x SYSTEM "file:///etc/passwd"><testsuites/>',
            '<testsuites><!ENTITY a "b"></testsuites>',
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaisesRegex(ValueError, "DOCTYPE or ENTITY"):
                    parse_junit_run(payload)

    def test_rejects_malformed_and_invalid_input(self):
        with self.assertRaisesRegex(ValueError, "malformed"):
            parse_junit_run("<testsuites>")
        with self.assertRaisesRegex(ValueError, "root"):
            parse_junit_run("<html/>")
        with self.assertRaisesRegex(ValueError, "time"):
            parse_junit_run(_run(_case("a", time="soon")))
        with self.assertRaisesRegex(ValueError, "time"):
            parse_junit_run(_run(_case("a", time="-1")))
        with self.assertRaises(TypeError):
            parse_junit_run(b"<testsuites/>")


class AnalyzeRunsTest(unittest.TestCase):
    def test_multi_run_transitions(self):
        runs = [
            _run(_case("steady"), _case("broken", "fail"), _case("regress"), _case("flip")),
            _run(_case("steady"), _case("broken", "fail"), _case("regress"), _case("flip", "fail")),
            _run(_case("steady"), _case("broken", "fail"), _case("regress", "fail"), _case("flip")),
            _run(_case("steady"), _case("broken", "fail"), _case("regress", "fail"), _case("flip", "fail")),
        ]
        tests = _by_id(analyze_runs(runs))
        self.assertEqual(tests["pkg.Mod.steady"].classification, STABLE_PASS)
        self.assertEqual(tests["pkg.Mod.broken"].classification, STABLE_FAIL)
        self.assertEqual(tests["pkg.Mod.regress"].classification, NEWLY_REGRESSED)
        self.assertEqual(tests["pkg.Mod.flip"].classification, FLAKY)
        self.assertEqual(tests["pkg.Mod.flip"].transitions, 3)
        self.assertEqual(tests["pkg.Mod.regress"].transitions, 1)
        self.assertEqual(tests["pkg.Mod.flip"].history, "PFPF")

    def test_recovered_test_is_flaky_not_regressed(self):
        runs = [_run(_case("t", "fail")), _run(_case("t"))]
        self.assertEqual(analyze_runs(runs).tests[0].classification, FLAKY)

    def test_exact_pass_rate_and_p95(self):
        runs = [_run(_case("t", time=str(i))) for i in range(1, 20)]
        runs.append(_run(_case("t", "fail", time="100")))
        runs.append(_run(_case("t", time="50")))
        test = analyze_runs(runs).tests[0]
        self.assertEqual(test.pass_rate, Fraction(20, 21))
        # Nearest rank: ceil(0.95 * 21) = 20th of the sorted durations.
        self.assertEqual(test.duration_p95, 50.0)

    def test_skipped_runs_are_excluded_from_rates(self):
        runs = [
            _run(_case("t"), _case("never", "skip")),
            _run(_case("t", "skip", time="99"), _case("never", "skip")),
            _run(_case("t", "fail", time="0.5")),
        ]
        report = analyze_runs(runs)
        test = _by_id(report)["pkg.Mod.t"]
        self.assertEqual(test.classification, NEWLY_REGRESSED)
        self.assertEqual((test.passes, test.failures, test.skips), (1, 1, 1))
        self.assertEqual(test.pass_rate, Fraction(1, 2))
        self.assertEqual(test.duration_p95, 0.5)
        self.assertEqual(test.history, "PSF")
        self.assertEqual(report.never_executed, ("pkg.Mod.never",))

    def test_empty_suites(self):
        report = analyze_runs([_run(), "<testsuites/>", ""])
        self.assertEqual(report.run_count, 3)
        self.assertEqual(report.tests, ())
        self.assertIn("_no executed tests_", render_markdown(report))
        self.assertEqual(json.loads(render_json(report))["tests"], [])
        self.assertEqual(analyze_runs([]).tests, ())

    def test_ranking_by_flakiness_then_failures(self):
        runs = [
            _run(_case("a"), _case("b", "fail"), _case("c", "fail"), _case("d")),
            _run(_case("a"), _case("b", "fail"), _case("c"), _case("d", "fail")),
            _run(_case("a"), _case("b", "fail"), _case("c", "fail"), _case("d")),
        ]
        ranked = [test.identifier for test in analyze_runs(runs).tests]
        self.assertEqual(
            ranked, ["pkg.Mod.c", "pkg.Mod.d", "pkg.Mod.b", "pkg.Mod.a"]
        )


class RenderTest(unittest.TestCase):
    RUNS = [
        _run(_case("z|pipe"), _case("a", "fail", time="1.25")),
        _run(_case("z|pipe", "fail"), _case("a", time="2")),
        _run(_case("z|pipe")),
    ]

    def test_json_is_deterministic_and_exact(self):
        first = render_json(analyze_runs(self.RUNS))
        self.assertEqual(first, render_json(analyze_runs(list(self.RUNS))))
        payload = json.loads(first)
        self.assertEqual(list(payload), sorted(payload))
        self.assertEqual(
            payload["tests"][0],
            {
                "classification": FLAKY,
                "duration_p95": 0.1,
                "failures": 1,
                "history": "PFP",
                "identifier": "pkg.Mod.z|pipe",
                "pass_rate": "2/3",
                "passes": 2,
                "skips": 0,
                "transitions": 2,
            },
        )
        self.assertEqual(payload["tests"][1]["history"], "FP-")

    def test_markdown_table(self):
        markdown = render_markdown(analyze_runs(self.RUNS))
        lines = markdown.splitlines()
        self.assertEqual(lines[0], "# Flaky test triage (3 runs)")
        self.assertEqual(
            lines[4],
            "| 1 | pkg.Mod.z\\|pipe | flaky | 66.67% (2/3) | 1 | 2 | 0.100 | `PFP` |",
        )
        self.assertEqual(
            lines[5],
            "| 2 | pkg.Mod.a | flaky | 50.00% (1/2) | 1 | 1 | 2.000 | `FP-` |",
        )
        self.assertNotIn("boom", markdown)


if __name__ == "__main__":
    unittest.main()
