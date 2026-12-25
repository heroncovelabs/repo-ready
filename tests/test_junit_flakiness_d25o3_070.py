import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d25o3_070 import (
    FLAKY,
    NEWLY_REGRESSED,
    STABLE_FAIL,
    STABLE_PASS,
    CaseResult,
    aggregate_runs,
    analyze_runs,
    classify_history,
    parse_junit_run,
    percentile_95,
    render_json,
    render_markdown,
)


def junit(*cases: str) -> str:
    """Build a JUnit report from ``name:status[:time]`` specs (status p/f/e/s)."""
    body = []
    for spec in cases:
        name, status, *time = spec.split(":")
        attrs = f'classname="pkg" name="{name}" time="{time[0] if time else "0.1"}"'
        child = {
            "p": "",
            "f": "<failure message='boom'>token=hunter2</failure>",
            "e": "<error type='RuntimeError'/>",
            "s": "<skipped/>",
        }[status]
        body.append(f"<testcase {attrs}>{child}</testcase>")
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        f'<testsuites><testsuite name="unit">{"".join(body)}</testsuite></testsuites>'
    )


class TestParseJunitRun(unittest.TestCase):
    def test_statuses_and_durations(self) -> None:
        results = parse_junit_run(junit("b:f:0.5", "a:p:1.25", "c:e", "d:s"))
        self.assertEqual(
            results,
            (
                CaseResult("pkg.a", "P", 1.25),
                CaseResult("pkg.b", "F", 0.5),
                CaseResult("pkg.c", "F", 0.1),
                CaseResult("pkg.d", "S", 0.1),
            ),
        )

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_run("<testsuites/>"), ())
        self.assertEqual(parse_junit_run('<testsuite name="x" tests="0"></testsuite>'), ())

    def test_namespaced_single_testsuite_root(self) -> None:
        text = '<testsuite xmlns="urn:x"><testcase name="t"/></testsuite>'
        self.assertEqual(parse_junit_run(text), (CaseResult("t", "P", 0.0),))

    def test_repeated_case_keeps_worst_outcome(self) -> None:
        results = parse_junit_run(junit("t:p:0.2", "t:f:0.3", "t:s:0.9"))
        self.assertEqual(results, (CaseResult("pkg.t", "F", 0.9),))

    def test_rejects_doctype_and_entity_declarations(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE t [<!ENTITY x "boom">]>'
            "<testsuites>&x;</testsuites>",
            '<!doctype testsuites SYSTEM "file:///etc/passwd"><testsuites/>',
            '<testsuites><!-- <!ENTITY hidden "x"> --></testsuites>',
            "<testsuites/>\n<! ENTITY late 'x'>",
        ]
        for payload in payloads:
            with self.subTest(payload=payload), self.assertRaises(ValueError) as ctx:
                parse_junit_run(payload)
            self.assertIn("DOCTYPE or ENTITY", str(ctx.exception))

    def test_rejects_malformed_or_foreign_documents(self) -> None:
        for text in ["", "<testsuites>", "<html/>"]:
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_junit_run(text)
        with self.assertRaises(TypeError):
            parse_junit_run(b"<testsuites/>")  # type: ignore[arg-type]

    def test_rejects_invalid_time_without_leaking_content(self) -> None:
        for time in ["fast", "-1", "nan", "inf"]:
            with self.subTest(time=time), self.assertRaises(ValueError) as ctx:
                parse_junit_run(junit(f"t:p:{time}"))
            self.assertNotIn(time, str(ctx.exception))


class TestClassification(unittest.TestCase):
    def test_classify_history(self) -> None:
        cases = {
            "PPP": STABLE_PASS,
            "FFF": STABLE_FAIL,
            "PPF": NEWLY_REGRESSED,
            "PFF": NEWLY_REGRESSED,
            "PS-F": NEWLY_REGRESSED,
            "PFP": FLAKY,
            "FFP": FLAKY,
            "FPF": FLAKY,
            "SPS": STABLE_PASS,
        }
        for history, expected in cases.items():
            with self.subTest(history=history):
                self.assertEqual(classify_history(history), expected)
        with self.assertRaises(ValueError):
            classify_history("SS-")

    def test_percentile_95_nearest_rank(self) -> None:
        self.assertEqual(percentile_95([3.0]), 3.0)
        self.assertEqual(percentile_95([1.0, 2.0, 3.0, 4.0]), 4.0)
        self.assertEqual(percentile_95([float(i) for i in range(1, 21)]), 19.0)
        self.assertEqual(percentile_95([float(i) for i in range(100, 0, -1)]), 95.0)
        with self.assertRaises(ValueError):
            percentile_95([])


class TestMultiRunAggregation(unittest.TestCase):
    def setUp(self) -> None:
        runs = [
            junit("stable:p:1.0", "regress:p:0.2", "flip:p:0.1", "broken:f", "skip:s"),
            junit("stable:p:2.0", "regress:p:0.3", "flip:f:0.4", "broken:f", "skip:s"),
            junit("stable:p:3.0", "regress:f:0.6", "flip:p:0.2", "broken:e", "skip:s"),
            junit("stable:p:4.0", "regress:f:0.5", "flip:f:0.3", "new:s"),
        ]
        self.report = analyze_runs(runs)
        self.by_id = {test.identifier: test for test in self.report.tests}

    def test_transitions_and_classification(self) -> None:
        flip = self.by_id["pkg.flip"]
        self.assertEqual(flip.history, "PFPF")
        self.assertEqual(flip.classification, FLAKY)
        self.assertEqual(flip.transitions, 3)
        self.assertEqual(flip.flakiness, Fraction(1))
        self.assertEqual(flip.pass_rate, Fraction(1, 2))

        regress = self.by_id["pkg.regress"]
        self.assertEqual(regress.classification, NEWLY_REGRESSED)
        self.assertEqual(regress.flakiness, Fraction(1, 3))
        self.assertEqual(regress.duration_p95, 0.6)

        self.assertEqual(self.by_id["pkg.stable"].classification, STABLE_PASS)
        self.assertEqual(self.by_id["pkg.stable"].duration_p95, 4.0)
        self.assertEqual(self.by_id["pkg.broken"].history, "FFF-")
        self.assertEqual(self.by_id["pkg.broken"].classification, STABLE_FAIL)
        self.assertEqual(self.by_id["pkg.broken"].pass_rate, Fraction(0))

    def test_skipped_tests_excluded_from_rates(self) -> None:
        self.assertEqual(self.report.never_executed, ("pkg.new", "pkg.skip"))
        self.assertNotIn("pkg.skip", self.by_id)
        report = aggregate_runs(
            [parse_junit_run(junit("t:s:9.0")), parse_junit_run(junit("t:p:1.0"))]
        )
        (test,) = report.tests
        self.assertEqual((test.history, test.skipped, test.executed), ("SP", 1, 1))
        self.assertEqual(test.pass_rate, Fraction(1))
        self.assertEqual(test.duration_p95, 1.0)

    def test_ranking_by_flakiness_then_failures(self) -> None:
        self.assertEqual(
            [test.identifier for test in self.report.tests],
            ["pkg.flip", "pkg.regress", "pkg.broken", "pkg.stable"],
        )

    def test_empty_runs(self) -> None:
        report = analyze_runs(["<testsuites/>", "<testsuite/>"])
        self.assertEqual((report.run_count, report.tests, report.never_executed), (2, (), ()))
        self.assertEqual(json.loads(render_json(report))["tests"], [])
        self.assertIn("_no executed tests_", render_markdown(report))
        self.assertEqual(analyze_runs([]).run_count, 0)


class TestRendering(unittest.TestCase):
    def setUp(self) -> None:
        self.runs = [junit("a:p:0.1", "b|x:p", "z:s"), junit("a:f:0.2", "b|x:p", "z:s")]

    def test_json_is_deterministic_and_exact(self) -> None:
        text = render_json(analyze_runs(self.runs))
        self.assertEqual(text, render_json(analyze_runs(list(self.runs))))
        data = json.loads(text)
        self.assertEqual(list(data), sorted(data))
        self.assertEqual(data["never_executed"], ["pkg.z"])
        self.assertEqual(
            data["tests"][0],
            {
                "classification": NEWLY_REGRESSED,
                "duration_p95": 0.2,
                "failed": 1,
                "flakiness": "1/1",
                "history": "PF",
                "identifier": "pkg.a",
                "pass_rate": "1/2",
                "passed": 1,
                "skipped": 0,
            },
        )
        self.assertEqual(data["tests"][1]["flakiness"], "0/1")
        self.assertNotIn("hunter2", text)

    def test_markdown_table(self) -> None:
        lines = render_markdown(analyze_runs(self.runs)).splitlines()
        self.assertEqual(lines[0], "## Flaky test triage (2 runs)")
        self.assertEqual(
            lines[4],
            "| 1 | `pkg.a` | newly_regressed | `PF` | 100.00% | 1 | 50.00% (1/2) | 0.200 |",
        )
        self.assertIn("`pkg.b\\|x`", lines[5])
        self.assertEqual(lines[-1], "- `pkg.z`")


if __name__ == "__main__":
    unittest.main()
