import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d24a6_149 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    TestResult,
    aggregate_runs,
    analyze_junit_runs,
    parse_junit_xml,
    render_json,
    render_markdown,
)


def _run(*cases: str) -> str:
    """Build a JUnit document from ``name:status[:time]`` specs."""
    body = []
    for spec in cases:
        name, status, *time = spec.split(":")
        time_attr = f' time="{time[0]}"' if time else ""
        child = {"pass": "", "fail": "<failure/>", "error": "<error/>", "skip": "<skipped/>"}[
            status
        ]
        body.append(f'<testcase classname="pkg" name="{name}"{time_attr}>{child}</testcase>')
    return f'<testsuites><testsuite name="unit">{"".join(body)}</testsuite></testsuites>'


class ParseJunitXmlTests(unittest.TestCase):
    def test_parses_statuses_and_durations(self) -> None:
        results = parse_junit_xml(
            _run("a:pass:0.5", "b:fail:1.25", "c:error", "d:skip")
        )
        self.assertEqual(
            results,
            (
                TestResult("pkg.a", PASSED, 0.5),
                TestResult("pkg.b", FAILED, 1.25),
                TestResult("pkg.c", FAILED, None),
                TestResult("pkg.d", SKIPPED, None),
            ),
        )

    def test_empty_suites_yield_no_results(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), ())
        self.assertEqual(parse_junit_xml('<testsuite name="x" tests="0"></testsuite>'), ())

    def test_rejects_doctype_and_entity_payloads(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE t [<!ENTITY x "boom">]><testsuites>&x;</testsuites>',
            '<!DOCTYPE testsuites SYSTEM "file:///etc/passwd"><testsuites/>',
            "<testsuites><!ENTITY x 'y'></testsuites>",
            "<!-- c --><!doctype testsuites><testsuites/>",
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaisesRegex(ValueError, "DOCTYPE or ENTITY"):
                    parse_junit_xml(payload)

    def test_undefined_entity_reference_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "malformed"):
            parse_junit_xml("<testsuites>&xxe;</testsuites>")

    def test_rejects_malformed_and_foreign_documents(self) -> None:
        for text in ("", "<testsuites>", "<html/>"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_junit_xml(text)
        with self.assertRaises(ValueError):
            parse_junit_xml(_run("a:pass:-1"))
        with self.assertRaises(TypeError):
            parse_junit_xml(b"<testsuites/>")  # type: ignore[arg-type]


class AggregateRunsTests(unittest.TestCase):
    def _by_id(self, *runs: str) -> dict:
        report = analyze_junit_runs(list(runs))
        return {test.identifier: test for test in report.tests}

    def test_multi_run_transitions(self) -> None:
        tests = self._by_id(
            _run("steady:pass", "broken:fail", "regress:pass", "flip:pass", "heal:fail"),
            _run("steady:pass", "broken:fail", "regress:pass", "flip:fail", "heal:pass"),
            _run("steady:pass", "broken:fail", "regress:fail", "flip:pass", "heal:pass"),
            _run("steady:pass", "broken:fail", "regress:fail", "flip:fail", "heal:pass"),
        )
        self.assertEqual(tests["pkg.steady"].classification, STABLE_PASS)
        self.assertEqual(tests["pkg.broken"].classification, STABLE_FAIL)
        self.assertEqual(tests["pkg.regress"].classification, NEWLY_REGRESSED)
        self.assertEqual(tests["pkg.flip"].classification, FLAKY)
        self.assertEqual(tests["pkg.heal"].classification, FLAKY)
        self.assertEqual(tests["pkg.flip"].flips, 3)
        self.assertEqual(tests["pkg.regress"].flips, 1)
        self.assertEqual(tests["pkg.flip"].pass_rate, Fraction(1, 2))
        self.assertEqual(tests["pkg.heal"].pass_rate, Fraction(3, 4))
        self.assertEqual(tests["pkg.broken"].pass_rate, Fraction(0))

    def test_skipped_and_absent_runs_are_ignored(self) -> None:
        report = analyze_junit_runs(
            [
                _run("a:pass", "never:skip"),
                _run("a:skip", "never:skip"),
                _run("a:fail", "late:fail"),
            ]
        )
        tests = {test.identifier: test for test in report.tests}
        self.assertEqual(tests["pkg.a"].classification, NEWLY_REGRESSED)
        self.assertEqual(tests["pkg.a"].outcomes, (PASSED, SKIPPED, FAILED))
        self.assertEqual(tests["pkg.a"].pass_rate, Fraction(1, 2))
        self.assertEqual(tests["pkg.late"].outcomes, ("absent", "absent", FAILED))
        self.assertEqual(tests["pkg.late"].classification, STABLE_FAIL)
        self.assertEqual(report.never_executed, ("pkg.never",))

    def test_duplicate_case_in_one_run_keeps_failure(self) -> None:
        tests = self._by_id(_run("a:pass", "a:fail"))
        self.assertEqual(tests["pkg.a"].outcomes, (FAILED,))

    def test_duration_p95_nearest_rank(self) -> None:
        runs = [_run(f"a:pass:{t}") for t in range(1, 21)]
        tests = self._by_id(*runs)
        self.assertEqual(tests["pkg.a"].duration_p95, 19.0)
        tests = self._by_id(_run("a:pass:0.3"), _run("a:pass"), _run("a:fail:0.1"))
        self.assertEqual(tests["pkg.a"].duration_p95, 0.3)
        self.assertIsNone(self._by_id(_run("a:pass"))["pkg.a"].duration_p95)

    def test_no_runs_and_empty_suites(self) -> None:
        for report in (aggregate_runs([]), analyze_junit_runs(["<testsuites/>"] * 2)):
            self.assertEqual(report.tests, ())
            self.assertEqual(report.never_executed, ())

    def test_ranked_by_flips_then_failures(self) -> None:
        report = analyze_junit_runs(
            [
                _run("z:pass", "b:fail", "c:pass", "a:fail", "y:pass"),
                _run("z:pass", "b:fail", "c:fail", "a:pass", "y:fail"),
                _run("z:pass", "b:fail", "c:pass", "a:fail", "y:fail"),
            ]
        )
        self.assertEqual(
            [test.identifier for test in report.tests],
            ["pkg.a", "pkg.c", "pkg.y", "pkg.b", "pkg.z"],
        )


class RenderTests(unittest.TestCase):
    RUNS = [
        _run("ok:pass:0.1", "flip|pipe:pass:0.2", "off:skip"),
        _run("ok:pass:0.1", "flip|pipe:fail:0.4", "off:skip"),
        _run("ok:pass:0.1", "flip|pipe:pass:0.3", "off:skip"),
    ]

    def test_json_is_sorted_and_deterministic(self) -> None:
        report = analyze_junit_runs(self.RUNS)
        text = render_json(report)
        self.assertEqual(text, render_json(analyze_junit_runs(list(self.RUNS))))
        data = json.loads(text)
        self.assertEqual(text, json.dumps(data, indent=2, sort_keys=True) + "\n")
        self.assertEqual(data["run_count"], 3)
        self.assertEqual(
            data["summary"],
            {FLAKY: 1, NEWLY_REGRESSED: 0, STABLE_FAIL: 0, STABLE_PASS: 1},
        )
        self.assertEqual(data["never_executed"], ["pkg.off"])
        first = data["tests"][0]
        self.assertEqual(first["identifier"], "pkg.flip|pipe")
        self.assertEqual(first["rank"], 1)
        self.assertEqual(first["pass_rate"], "2/3")
        self.assertEqual(first["flips"], 2)
        self.assertEqual(first["duration_p95"], 0.4)

    def test_markdown_table(self) -> None:
        markdown = render_markdown(analyze_junit_runs(self.RUNS))
        self.assertEqual(
            markdown,
            "# Flaky test triage (3 runs)\n"
            "\n"
            "| Rank | Test | Classification | Pass rate | Failures | Flips | p95 (s) |\n"
            "| ---: | --- | --- | ---: | ---: | ---: | ---: |\n"
            "| 1 | pkg.flip\\|pipe | flaky | 66.67% (2/3) | 1 | 2 | 0.400 |\n"
            "| 2 | pkg.ok | stable_pass | 100.00% (3/3) | 0 | 0 | 0.100 |\n"
            "\n"
            "Never executed: pkg.off\n",
        )

    def test_markdown_empty_report(self) -> None:
        markdown = render_markdown(aggregate_runs([]))
        self.assertIn("| - | _no executed tests_ | - | - | - | - | - |", markdown)


if __name__ == "__main__":
    unittest.main()
