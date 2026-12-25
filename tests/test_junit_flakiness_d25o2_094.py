import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d25o2_094 import (
    FAILED,
    FLAKY,
    NEVER_RUN,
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


def case(name: str, outcome: str = PASSED, time: str = "1.0") -> str:
    body = {PASSED: "", FAILED: "<failure message='boom'/>", SKIPPED: "<skipped/>"}
    return f'<testcase classname="pkg" name="{name}" time="{time}">{body[outcome]}</testcase>'


def report(*cases: str) -> str:
    return f'<testsuites><testsuite name="s">{"".join(cases)}</testsuite></testsuites>'


def by_id(entries):
    return {entry.identifier: entry for entry in entries}


class TestParse(unittest.TestCase):
    def test_outcomes_and_durations(self) -> None:
        xml = report(
            case("a"),
            case("b", FAILED, "2.5"),
            case("c", SKIPPED),
            '<testcase classname="pkg" name="d"><error/></testcase>',
        )
        self.assertEqual(
            parse_junit_xml(xml),
            [
                TestResult("pkg.a", PASSED, 1.0),
                TestResult("pkg.b", FAILED, 2.5),
                TestResult("pkg.c", SKIPPED, 1.0),
                TestResult("pkg.d", FAILED, None),
            ],
        )

    def test_single_testsuite_root(self) -> None:
        xml = f"<testsuite>{case('a')}</testsuite>"
        self.assertEqual(parse_junit_xml(xml), [TestResult("pkg.a", PASSED, 1.0)])

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), [])
        self.assertEqual(parse_junit_xml('<testsuite tests="0"></testsuite>'), [])
        self.assertEqual(analyze_junit_runs([]), [])
        self.assertEqual(analyze_junit_runs(["<testsuites/>"] * 2), [])

    def test_rejects_doctype_and_entities(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE t [<!ENTITY x "y">]><testsuites>&x;</testsuites>',
            '<!DOCTYPE testsuites SYSTEM "file:///etc/passwd"><testsuites/>',
            "<testsuites><!ENTITY x 'y'></testsuites>",
            "<!doctype testsuites><testsuites/>",
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaises(ValueError) as ctx:
                    parse_junit_xml(payload)
                self.assertNotIn("passwd", str(ctx.exception))

    def test_rejects_malformed_and_invalid_input(self) -> None:
        for payload in ["", "<testsuites>", "<html/>", report(case("a", time="x"))]:
            with self.subTest(payload=payload):
                with self.assertRaises(ValueError):
                    parse_junit_xml(payload)
        with self.assertRaises(TypeError):
            parse_junit_xml(b"<testsuites/>")  # type: ignore[arg-type]


class TestAggregate(unittest.TestCase):
    def test_multi_run_transitions(self) -> None:
        runs = [
            report(case("steady"), case("broken", FAILED), case("flip"), case("regress")),
            report(case("steady"), case("broken", FAILED), case("flip", FAILED), case("regress")),
            report(case("steady"), case("broken", FAILED), case("flip"), case("regress", FAILED)),
            report(case("steady"), case("broken", FAILED), case("flip", FAILED), case("regress", FAILED)),
        ]
        entries = by_id(analyze_junit_runs(runs))

        self.assertEqual(entries["pkg.steady"].classification, STABLE_PASS)
        self.assertEqual(entries["pkg.steady"].pass_rate, Fraction(1))
        self.assertEqual(entries["pkg.broken"].classification, STABLE_FAIL)
        self.assertEqual(entries["pkg.broken"].pass_rate, Fraction(0))
        self.assertEqual(entries["pkg.flip"].classification, FLAKY)
        self.assertEqual(entries["pkg.flip"].transitions, 3)
        self.assertEqual(entries["pkg.flip"].history, "PFPF")
        self.assertEqual(entries["pkg.regress"].classification, NEWLY_REGRESSED)
        self.assertEqual(entries["pkg.regress"].transitions, 1)
        self.assertEqual(entries["pkg.regress"].pass_rate, Fraction(1, 2))

    def test_recovery_after_failure_is_flaky(self) -> None:
        runs = [report(case("t", FAILED)), report(case("t"))]
        self.assertEqual(analyze_junit_runs(runs)[0].classification, FLAKY)

    def test_skipped_and_absent_runs_are_ignored(self) -> None:
        runs = [
            report(case("t"), case("never", SKIPPED)),
            report(case("t", SKIPPED, "0"), case("never", SKIPPED)),
            report(case("never", SKIPPED)),
            report(case("t", FAILED), case("never", SKIPPED)),
        ]
        entries = by_id(analyze_junit_runs(runs))
        t = entries["pkg.t"]
        self.assertEqual(t.history, "PS-F")
        self.assertEqual((t.passed, t.failed, t.skipped), (1, 1, 1))
        self.assertEqual(t.classification, NEWLY_REGRESSED)
        self.assertEqual(t.pass_rate, Fraction(1, 2))
        self.assertEqual(t.duration_p95, 1.0)

        never = entries["pkg.never"]
        self.assertEqual(never.classification, NEVER_RUN)
        self.assertIsNone(never.pass_rate)
        self.assertIsNone(never.duration_p95)
        self.assertEqual(never.skipped, 4)

    def test_duplicate_case_in_run_keeps_failure(self) -> None:
        runs = [[TestResult("t", PASSED, 1.0), TestResult("t", FAILED, 2.0)]]
        entry = aggregate_runs(runs)[0]
        self.assertEqual(entry.classification, STABLE_FAIL)
        self.assertEqual(entry.duration_p95, 2.0)

    def test_duration_p95_nearest_rank(self) -> None:
        runs = [[TestResult("t", PASSED, float(seconds))] for seconds in range(20, 0, -1)]
        self.assertEqual(aggregate_runs(runs)[0].duration_p95, 19.0)
        runs.append([TestResult("t", PASSED, 100.0)])
        self.assertEqual(aggregate_runs(runs)[0].duration_p95, 20.0)


class TestRender(unittest.TestCase):
    def setUp(self) -> None:
        self.runs = [
            report(case("b|pipe", FAILED), case("ok"), case("flip"), case("broken", FAILED)),
            report(case("b|pipe", FAILED), case("ok"), case("flip", FAILED), case("broken", FAILED)),
            report(case("b|pipe"), case("ok"), case("flip"), case("broken", FAILED)),
        ]

    def test_ranking_by_flakiness_then_failures(self) -> None:
        ranked = [entry.identifier for entry in analyze_junit_runs(self.runs)]
        self.assertEqual(ranked, ["pkg.flip", "pkg.b|pipe", "pkg.broken", "pkg.ok"])

    def test_json_is_deterministic_and_sorted(self) -> None:
        first = render_json(analyze_junit_runs(self.runs))
        second = render_json(analyze_junit_runs(list(self.runs)))
        self.assertEqual(first, second)
        payload = json.loads(first)
        flip = payload["tests"][0]
        self.assertEqual(list(flip), sorted(flip))
        self.assertEqual(flip["pass_rate"], "2/3")
        self.assertEqual(flip["classification"], FLAKY)
        self.assertEqual(flip["duration_p95"], 1.0)

    def test_markdown_table(self) -> None:
        lines = render_markdown(analyze_junit_runs(self.runs)).splitlines()
        self.assertTrue(lines[0].startswith("| Rank | Test | Classification"))
        self.assertEqual(
            lines[2], "| 1 | pkg.flip | flaky | `PFP` | 2 | 1 | 2/3 | 1.000 |"
        )
        self.assertIn("pkg.b\\|pipe", lines[3])
        self.assertEqual(len(lines), 6)

    def test_markdown_empty_report(self) -> None:
        self.assertEqual(len(render_markdown([]).splitlines()), 2)
        self.assertEqual(json.loads(render_json([])), {"tests": []})


if __name__ == "__main__":
    unittest.main()
