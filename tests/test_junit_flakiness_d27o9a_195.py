import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d27o9a_195 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    RunOutcome,
    aggregate_runs,
    analyze_junit_runs,
    parse_junit_run,
    render_json,
    render_markdown,
)


def junit(*cases: str) -> str:
    """Wrap ``<testcase>`` snippets in a minimal JUnit report."""
    body = "".join(cases)
    return f'<?xml version="1.0"?><testsuites><testsuite name="s">{body}</testsuite></testsuites>'


def case(name: str, status: str = PASSED, time: str = "1.0") -> str:
    child = {PASSED: "", FAILED: "<failure message='boom'/>", SKIPPED: "<skipped/>"}[status]
    return f'<testcase classname="pkg.T" name="{name}" time="{time}">{child}</testcase>'


class ParseJunitRunTest(unittest.TestCase):
    def test_parses_statuses_and_durations(self) -> None:
        xml = junit(
            case("a"),
            case("b", FAILED, "2.5"),
            case("c", SKIPPED, "0"),
            '<testcase classname="pkg.T" name="d"><error/></testcase>',
        )
        self.assertEqual(
            parse_junit_run(xml),
            {
                "pkg.T.a": RunOutcome(PASSED, 1.0),
                "pkg.T.b": RunOutcome(FAILED, 2.5),
                "pkg.T.c": RunOutcome(SKIPPED, 0.0),
                "pkg.T.d": RunOutcome(FAILED, 0.0),
            },
        )

    def test_single_testsuite_root_and_namespaces(self) -> None:
        xml = '<testsuite xmlns="urn:x"><testcase name="only" time="0.5"/></testsuite>'
        self.assertEqual(parse_junit_run(xml), {"only": RunOutcome(PASSED, 0.5)})

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_run("<testsuites/>"), {})
        self.assertEqual(parse_junit_run('<testsuites><testsuite name="e"/></testsuites>'), {})

    def test_retries_within_run_merge_to_failure(self) -> None:
        xml = junit(case("a", FAILED, "1.0"), case("a", PASSED, "2.0"))
        self.assertEqual(parse_junit_run(xml), {"pkg.T.a": RunOutcome(FAILED, 3.0)})

    def test_rejects_entity_and_doctype_payloads(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE t [<!ENTITY x "y">]><testsuites>&x;</testsuites>',
            '<!doctype testsuites SYSTEM "file:///etc/passwd"><testsuites/>',
            "<testsuites><!-- <!ENTITY sneaky 'z'> --></testsuites>",
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaisesRegex(ValueError, "DOCTYPE or ENTITY"):
                    parse_junit_run(payload)

    def test_rejects_malformed_and_unexpected_input(self) -> None:
        with self.assertRaisesRegex(ValueError, "malformed"):
            parse_junit_run("<testsuites>")
        with self.assertRaisesRegex(ValueError, "malformed"):
            parse_junit_run("")
        with self.assertRaisesRegex(ValueError, "root"):
            parse_junit_run("<report/>")
        with self.assertRaisesRegex(ValueError, "time"):
            parse_junit_run(junit(case("a", time="-1")))
        with self.assertRaises(TypeError):
            parse_junit_run(b"<testsuites/>")  # type: ignore[arg-type]


class AggregateRunsTest(unittest.TestCase):
    def classify(self, *statuses: str) -> str:
        runs = [{"t": RunOutcome(status, 1.0)} for status in statuses]
        return aggregate_runs(runs).tests[0].classification

    def test_multi_run_transitions(self) -> None:
        self.assertEqual(self.classify(PASSED, PASSED, PASSED), STABLE_PASS)
        self.assertEqual(self.classify(FAILED, FAILED), STABLE_FAIL)
        self.assertEqual(self.classify(PASSED, PASSED, FAILED), NEWLY_REGRESSED)
        self.assertEqual(self.classify(PASSED, FAILED, FAILED), NEWLY_REGRESSED)
        self.assertEqual(self.classify(PASSED, FAILED, PASSED), FLAKY)
        self.assertEqual(self.classify(FAILED, PASSED), FLAKY)
        self.assertEqual(self.classify(PASSED, FAILED, PASSED, FAILED), FLAKY)

    def test_skipped_runs_are_ignored_for_classification(self) -> None:
        self.assertEqual(self.classify(PASSED, SKIPPED, FAILED), NEWLY_REGRESSED)
        self.assertEqual(self.classify(SKIPPED, PASSED, SKIPPED), STABLE_PASS)
        runs = [{"t": RunOutcome(SKIPPED, 0.0)}, {"t": RunOutcome(PASSED, 2.0)}]
        stats = aggregate_runs(runs).tests[0]
        self.assertEqual((stats.passed, stats.failed, stats.skipped), (1, 0, 1))
        self.assertEqual(stats.duration_p95, 2.0)

    def test_skipped_everywhere_is_listed_separately(self) -> None:
        runs = [{"s": RunOutcome(SKIPPED, 0.0)}, {"s": RunOutcome(SKIPPED, 0.0)}]
        report = aggregate_runs(runs)
        self.assertEqual(report.tests, ())
        self.assertEqual(report.skipped_only, ("s",))

    def test_exact_pass_rate_and_p95(self) -> None:
        durations = [float(n) for n in range(1, 21)]
        statuses = [FAILED if n % 3 == 0 else PASSED for n in range(1, 21)]
        runs = [{"t": RunOutcome(s, d)} for s, d in zip(statuses, durations)]
        stats = aggregate_runs(runs).tests[0]
        self.assertEqual(stats.pass_rate, Fraction(14, 20))
        self.assertEqual(stats.duration_p95, 19.0)  # nearest rank: ceil(0.95 * 20) = 19
        single = aggregate_runs([{"t": RunOutcome(PASSED, 4.0)}]).tests[0]
        self.assertEqual(single.duration_p95, 4.0)

    def test_test_absent_from_some_runs(self) -> None:
        runs = [{"a": RunOutcome(PASSED, 1.0)}, {}, {"a": RunOutcome(FAILED, 1.0)}]
        stats = aggregate_runs(runs).tests[0]
        self.assertEqual((stats.classification, stats.executed), (NEWLY_REGRESSED, 2))

    def test_no_runs(self) -> None:
        report = aggregate_runs([])
        self.assertEqual((report.run_count, report.tests, report.skipped_only), (0, (), ()))

    def test_ranking_by_flips_then_failures_then_id(self) -> None:
        sequences = {
            "stable": [PASSED, PASSED, PASSED, PASSED],
            "broken": [FAILED, FAILED, FAILED, FAILED],
            "regressed": [PASSED, PASSED, FAILED, FAILED],
            "flaky_b": [PASSED, FAILED, PASSED, FAILED],
            "flaky_a": [FAILED, PASSED, FAILED, PASSED],
            "flaky_c": [PASSED, FAILED, FAILED, PASSED],
        }
        runs = [
            {test_id: RunOutcome(seq[i], 1.0) for test_id, seq in sequences.items()}
            for i in range(4)
        ]
        order = [stats.test_id for stats in aggregate_runs(runs).tests]
        self.assertEqual(order, ["flaky_a", "flaky_b", "flaky_c", "regressed", "broken", "stable"])


class RenderTest(unittest.TestCase):
    RUNS = [
        junit(case("a"), case("b", FAILED, "3.0"), case("c", SKIPPED)),
        junit(case("a"), case("b", PASSED, "1.0"), case("c", SKIPPED)),
        junit(case("a", FAILED), case("b", FAILED, "2.0"), case("c", SKIPPED)),
    ]

    def test_json_is_deterministic_and_sorted(self) -> None:
        report = analyze_junit_runs(self.RUNS)
        rendered = render_json(report)
        self.assertEqual(rendered, render_json(analyze_junit_runs(list(self.RUNS))))
        data = json.loads(rendered)
        self.assertEqual(rendered, json.dumps(data, indent=2, sort_keys=True) + "\n")
        self.assertEqual(data["run_count"], 3)
        self.assertEqual(data["skipped_only"], ["pkg.T.c"])
        self.assertEqual(
            data["summary"],
            {FLAKY: 1, NEWLY_REGRESSED: 1, STABLE_FAIL: 0, STABLE_PASS: 0},
        )
        first, second = data["tests"]
        self.assertEqual(
            first,
            {
                "rank": 1,
                "test_id": "pkg.T.b",
                "classification": FLAKY,
                "passed": 1,
                "failed": 2,
                "skipped": 0,
                "executed": 3,
                "pass_rate": "1/3",
                "pass_rate_percent": 33.33,
                "flips": 2,
                "duration_p95": 3.0,
            },
        )
        self.assertEqual((second["test_id"], second["classification"]), ("pkg.T.a", NEWLY_REGRESSED))

    def test_markdown_table(self) -> None:
        markdown = render_markdown(analyze_junit_runs(self.RUNS))
        lines = markdown.splitlines()
        self.assertEqual(lines[0], "## Flaky test triage (3 runs)")
        self.assertEqual(lines[4], "| 1 | `pkg.T.b` | flaky | 1/3 (33.33%) | 2 | 2 | 3.000 |")
        self.assertEqual(
            lines[5], "| 2 | `pkg.T.a` | newly_regressed | 2/3 (66.67%) | 1 | 1 | 1.000 |"
        )
        self.assertIn("- `pkg.T.c`", lines)

    def test_markdown_empty_and_escaping(self) -> None:
        empty = render_markdown(analyze_junit_runs(["<testsuites/>"]))
        self.assertIn("_no executed tests_", empty)
        runs = [{"a|b": RunOutcome(PASSED, 0.0)}]
        self.assertIn("`a\\|b`", render_markdown(aggregate_runs(runs)))


if __name__ == "__main__":
    unittest.main()
