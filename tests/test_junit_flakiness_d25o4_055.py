import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d25o4_055 import (
    FAILED,
    PASSED,
    SKIPPED,
    UnsafeXMLError,
    classify_runs,
    parse_junit_run,
    render_json,
    render_markdown,
)


def run_xml(*cases: tuple[str, str, float]) -> str:
    """Build a JUnit report from ``(name, status, time)`` tuples."""
    bodies = {
        PASSED: "",
        FAILED: "<failure message='boom'/>",
        SKIPPED: "<skipped/>",
    }
    testcases = "".join(
        f'<testcase classname="pkg" name="{name}" time="{time}">{bodies[status]}</testcase>'
        for name, status, time in cases
    )
    return f'<?xml version="1.0"?><testsuites><testsuite name="unit">{testcases}</testsuite></testsuites>'


class ParseTests(unittest.TestCase):
    def test_parses_statuses_and_durations(self) -> None:
        results = parse_junit_run(
            run_xml(("a", PASSED, 0.5), ("b", FAILED, 1.0), ("c", SKIPPED, 0))
        )
        self.assertEqual(
            {key: (r.status, r.duration) for key, r in results.items()},
            {
                "pkg.a": (PASSED, 0.5),
                "pkg.b": (FAILED, 1.0),
                "pkg.c": (SKIPPED, 0.0),
            },
        )

    def test_error_counts_as_failure_and_retry_failure_wins(self) -> None:
        xml = (
            "<testsuite>"
            '<testcase classname="pkg" name="a"/>'
            '<testcase classname="pkg" name="a"><error/></testcase>'
            "</testsuite>"
        )
        self.assertEqual(parse_junit_run(xml)["pkg.a"].status, FAILED)

    def test_empty_suites_yield_no_results(self) -> None:
        self.assertEqual(parse_junit_run("<testsuites/>"), {})
        self.assertEqual(
            parse_junit_run('<testsuites><testsuite name="x" tests="0"/></testsuites>'),
            {},
        )

    def test_rejects_entity_payloads(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE t [<!ENTITY x "boom">]><testsuites>&x;</testsuites>',
            '<!DOCTYPE testsuites SYSTEM "file:///etc/passwd"><testsuites/>',
            '<testsuites><!-- --><!entity x "y"></testsuites>',
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaises(UnsafeXMLError):
                    parse_junit_run(payload)

    def test_rejects_malformed_and_non_junit_documents(self) -> None:
        for text in ["", "<testsuites>", "<html/>"]:
            with self.subTest(text=text):
                with self.assertRaises(ValueError):
                    parse_junit_run(text)

    def test_rejects_invalid_time(self) -> None:
        with self.assertRaises(ValueError):
            parse_junit_run('<testsuite><testcase name="a" time="-1"/></testsuite>')


class ClassifyTests(unittest.TestCase):
    def classify(self, *histories: str) -> dict[str, object]:
        """Classify one test ``pkg.t`` across runs given as status strings."""
        runs = [run_xml(("t", status, 1.0)) for status in histories]
        (item,) = classify_runs(runs)
        return item.to_dict()

    def test_multi_run_transitions(self) -> None:
        cases = {
            (PASSED, PASSED, PASSED): ("stable_pass", 0),
            (FAILED, FAILED): ("stable_fail", 0),
            (PASSED, PASSED, FAILED, FAILED): ("newly_regressed", 1),
            (PASSED, FAILED, PASSED): ("flaky", 2),
            (FAILED, PASSED): ("flaky", 1),
            (PASSED, FAILED, PASSED, FAILED): ("flaky", 3),
        }
        for history, (classification, flips) in cases.items():
            with self.subTest(history=history):
                item = self.classify(*history)
                self.assertEqual(item["classification"], classification)
                self.assertEqual(item["flips"], flips)

    def test_skipped_runs_are_excluded_from_pass_rate(self) -> None:
        item = self.classify(PASSED, SKIPPED, FAILED, PASSED)
        self.assertEqual(item["classification"], "flaky")
        self.assertEqual(item["skipped"], 1)
        self.assertEqual(item["pass_rate"], "2/3")
        self.assertEqual(item["history"], "PSFP")

    def test_skip_does_not_mask_regression(self) -> None:
        item = self.classify(PASSED, SKIPPED, FAILED)
        self.assertEqual(item["classification"], "newly_regressed")

    def test_never_executed_test(self) -> None:
        item = self.classify(SKIPPED, SKIPPED)
        self.assertEqual(item["classification"], "skipped")
        self.assertIsNone(item["pass_rate"])
        self.assertIsNone(item["duration_p95"])

    def test_absent_runs_and_empty_suites(self) -> None:
        report = classify_runs(
            ["<testsuites/>", run_xml(("t", PASSED, 1.0)), "<testsuites/>"]
        )
        self.assertEqual(report[0].outcomes, (None, PASSED, None))
        self.assertEqual(report[0].classification, "stable_pass")
        self.assertEqual(classify_runs(["<testsuites/>"]), [])
        self.assertEqual(classify_runs([]), [])

    def test_exact_pass_rate_and_p95(self) -> None:
        runs = [run_xml(("t", PASSED, float(i))) for i in range(1, 21)]
        runs.append(run_xml(("t", FAILED, 100.0)))
        (item,) = classify_runs(runs)
        self.assertEqual(item.pass_rate, Fraction(20, 21))
        # Nearest rank: ceil(0.95 * 21) = 20, the 20th smallest of [1..20, 100].
        self.assertEqual(item.duration_p95, 20.0)


class RenderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.runs = [
            run_xml(("stable", PASSED, 0.1), ("broken", FAILED, 0.2), ("flaky", PASSED, 0.3), ("new", PASSED, 1)),
            run_xml(("stable", PASSED, 0.1), ("broken", FAILED, 0.2), ("flaky", FAILED, 0.3), ("new", FAILED, 2)),
            run_xml(("stable", PASSED, 0.1), ("broken", FAILED, 0.2), ("flaky", PASSED, 0.3), ("new", FAILED, 3)),
        ]

    def test_ranked_by_flips_then_failures_then_name(self) -> None:
        report = classify_runs(self.runs)
        self.assertEqual(
            [item.identifier for item in report],
            ["pkg.flaky", "pkg.new", "pkg.broken", "pkg.stable"],
        )

    def test_json_is_deterministic_and_sorted(self) -> None:
        first = render_json(classify_runs(self.runs))
        second = render_json(classify_runs(list(self.runs)))
        self.assertEqual(first, second)
        data = json.loads(first)
        self.assertEqual(list(data[0]), sorted(data[0]))
        self.assertEqual(
            data[1],
            {
                "classification": "newly_regressed",
                "duration_p95": 3.0,
                "failed": 2,
                "flips": 1,
                "history": "PFF",
                "identifier": "pkg.new",
                "pass_rate": "1/3",
                "passed": 1,
                "skipped": 0,
            },
        )

    def test_markdown_table(self) -> None:
        markdown = render_markdown(classify_runs(self.runs))
        lines = markdown.splitlines()
        self.assertTrue(lines[0].startswith("| Rank | Test | Classification"))
        self.assertEqual(len(lines), 6)
        self.assertEqual(
            lines[2],
            "| 1 | `pkg.flaky` | flaky | 2 | 1 | 2 | 0 | 2/3 (66.67%) | 0.300 | `PFP` |",
        )
        self.assertIn("| 4 | `pkg.stable` | stable_pass |", lines[5])

    def test_markdown_escapes_pipes(self) -> None:
        report = classify_runs(['<testsuite><testcase name="a|b"/></testsuite>'])
        self.assertIn("`a\\|b`", render_markdown(report))


if __name__ == "__main__":
    unittest.main()
