import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d24e1_361 import (
    ABSENT,
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    CaseResult,
    analyze_junit_runs,
    parse_junit_run,
    render_json,
    render_markdown,
)


def case(name: str, outcome: str = PASSED, time: str = "1.0") -> str:
    children = {
        PASSED: "",
        FAILED: "<failure message='boom'/>",
        SKIPPED: "<skipped/>",
    }[outcome]
    return f'<testcase classname="pkg" name="{name}" time="{time}">{children}</testcase>'


def run(*cases: str) -> str:
    return f"<testsuites><testsuite name='s'>{''.join(cases)}</testsuite></testsuites>"


class TestParseJunitRun(unittest.TestCase):
    def test_parses_statuses_and_durations_sorted(self) -> None:
        results = parse_junit_run(
            run(case("b", FAILED, "2.5"), case("a", SKIPPED), case("c", PASSED, ""))
        )
        self.assertEqual(
            results,
            (
                CaseResult("pkg.a", SKIPPED, 1.0),
                CaseResult("pkg.b", FAILED, 2.5),
                CaseResult("pkg.c", PASSED, None),
            ),
        )

    def test_error_counts_as_failure_and_namespaces_ignored(self) -> None:
        xml = (
            '<testsuite xmlns="urn:x"><testcase name="t"><error/></testcase>'
            "</testsuite>"
        )
        self.assertEqual(parse_junit_run(xml), (CaseResult("t", FAILED, None),))

    def test_repeated_case_keeps_worst_outcome(self) -> None:
        results = parse_junit_run(run(case("t", PASSED, "3"), case("t", FAILED, "1")))
        self.assertEqual(results, (CaseResult("pkg.t", FAILED, 3.0),))

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_run("<testsuites/>"), ())
        self.assertEqual(parse_junit_run('<testsuite tests="0"></testsuite>'), ())

    def test_rejects_doctype_and_entity_payloads(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE t [<!ENTITY x "y">]><testsuites>&x;</testsuites>',
            '<!DOCTYPE testsuites SYSTEM "file:///etc/passwd"><testsuites/>',
            "<testsuites><!-- <!ENTITY x 'y'> --></testsuites>",
            "<!doctype testsuites><testsuites/>",
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaisesRegex(ValueError, "DOCTYPE or ENTITY"):
                    parse_junit_run(payload)

    def test_rejects_malformed_and_unexpected_root(self) -> None:
        for payload in ["", "<testsuites>", "<html/>"]:
            with self.subTest(payload=payload):
                with self.assertRaises(ValueError):
                    parse_junit_run(payload)

    def test_rejects_invalid_time(self) -> None:
        for time in ["abc", "-1", "nan", "inf"]:
            with self.subTest(time=time):
                with self.assertRaisesRegex(ValueError, "invalid time"):
                    parse_junit_run(run(case("t", PASSED, time)))

    def test_rejects_non_str(self) -> None:
        with self.assertRaises(TypeError):
            parse_junit_run(b"<testsuites/>")  # type: ignore[arg-type]


class TestClassification(unittest.TestCase):
    def analyze(self, *outcomes: str):
        report = analyze_junit_runs([run(case("t", outcome)) for outcome in outcomes])
        return report.tests[0]

    def test_multi_run_transitions(self) -> None:
        expectations = {
            (PASSED, PASSED, PASSED): STABLE_PASS,
            (FAILED, FAILED): STABLE_FAIL,
            (PASSED, PASSED, FAILED): NEWLY_REGRESSED,
            (PASSED, FAILED, FAILED): NEWLY_REGRESSED,
            (PASSED, FAILED, PASSED): FLAKY,
            (FAILED, PASSED): FLAKY,
            (PASSED, FAILED, PASSED, FAILED): FLAKY,
        }
        for outcomes, expected in expectations.items():
            with self.subTest(outcomes=outcomes):
                self.assertEqual(self.analyze(*outcomes).classification, expected)

    def test_flips_counts_and_exact_pass_rate(self) -> None:
        result = self.analyze(PASSED, FAILED, PASSED)
        self.assertEqual(result.flips, 2)
        self.assertEqual((result.passes, result.failures, result.executed), (2, 1, 3))
        self.assertEqual(result.pass_rate, Fraction(2, 3))

    def test_skipped_runs_are_ignored_for_classification(self) -> None:
        result = self.analyze(PASSED, SKIPPED, FAILED, SKIPPED)
        self.assertEqual(result.classification, NEWLY_REGRESSED)
        self.assertEqual(result.skips, 2)
        self.assertEqual(result.pass_rate, Fraction(1, 2))
        self.assertEqual(result.history, (PASSED, SKIPPED, FAILED, SKIPPED))

    def test_skipped_in_every_run_is_listed_separately(self) -> None:
        report = analyze_junit_runs(
            [run(case("s", SKIPPED), case("t")), run(case("s", SKIPPED))]
        )
        self.assertEqual([t.test_id for t in report.tests], ["pkg.t"])
        self.assertEqual(report.tests[0].history, (PASSED, ABSENT))
        self.assertEqual(report.skipped_only, ("pkg.s",))

    def test_duration_p95_nearest_rank_excludes_skips(self) -> None:
        runs = [run(case("t", PASSED, str(i))) for i in range(1, 21)]
        runs.append(run(case("t", SKIPPED, "999")))
        result = analyze_junit_runs(runs).tests[0]
        self.assertEqual(result.duration_p95, 19.0)
        self.assertIsNone(
            analyze_junit_runs([run(case("t", PASSED, ""))]).tests[0].duration_p95
        )

    def test_empty_inputs(self) -> None:
        for runs in ([], ["<testsuites/>", "<testsuite/>"]):
            with self.subTest(runs=runs):
                report = analyze_junit_runs(runs)
                self.assertEqual((report.tests, report.skipped_only), ((), ()))
                self.assertEqual(report.run_count, len(runs))


class TestRendering(unittest.TestCase):
    def setUp(self) -> None:
        self.run_cases = [
            [case("stable"), case("broken", FAILED), case("flaky"), case("new")],
            [case("stable"), case("broken", FAILED), case("flaky", FAILED), case("new")],
            [case("stable"), case("broken", FAILED), case("flaky"), case("new", FAILED)],
        ]
        self.runs = [run(*cases) for cases in self.run_cases]

    def test_ranking_by_flips_then_failures_then_id(self) -> None:
        report = analyze_junit_runs(self.runs)
        self.assertEqual(
            [t.test_id for t in report.tests],
            ["pkg.flaky", "pkg.new", "pkg.broken", "pkg.stable"],
        )

    def test_json_is_deterministic_and_sorted(self) -> None:
        first = render_json(analyze_junit_runs(self.runs))
        shuffled = [run(*reversed(cases)) for cases in self.run_cases]
        self.assertEqual(first, render_json(analyze_junit_runs(shuffled)))
        data = json.loads(first)
        self.assertEqual(first, json.dumps(data, indent=2, sort_keys=True) + "\n")
        flaky = data["tests"][0]
        self.assertEqual(flaky["test_id"], "pkg.flaky")
        self.assertEqual(flaky["classification"], FLAKY)
        self.assertEqual(flaky["pass_rate"], "2/3")
        self.assertEqual(flaky["rank"], 1)
        self.assertEqual(flaky["history"], [PASSED, FAILED, PASSED])

    def test_markdown_table(self) -> None:
        markdown = render_markdown(analyze_junit_runs(self.runs))
        lines = markdown.splitlines()
        self.assertEqual(lines[0], "## Flaky test triage (3 runs)")
        self.assertEqual(
            lines[4],
            "| 1 | pkg.flaky | flaky | 66.67% (2/3) | 1 | 2 | 1.000 | `PFP` |",
        )
        self.assertEqual(len(lines), 8)

    def test_markdown_empty_and_skipped_only(self) -> None:
        markdown = render_markdown(analyze_junit_runs([run(case("a|b", SKIPPED))]))
        self.assertIn("_no executed tests_", markdown)
        self.assertIn("Skipped in every run:", markdown)
        self.assertIn("- pkg.a\\|b", markdown)


if __name__ == "__main__":
    unittest.main()
