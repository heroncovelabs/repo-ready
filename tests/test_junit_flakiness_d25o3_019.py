import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d25o3_019 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    analyze_junit_runs,
    parse_junit_run,
    render_json,
    render_markdown,
)

PASS = '<testcase classname="pkg" name="{name}" time="{time}"/>'
FAIL = '<testcase classname="pkg" name="{name}" time="{time}"><failure/></testcase>'
ERROR = '<testcase classname="pkg" name="{name}" time="{time}"><error/></testcase>'
SKIP = '<testcase classname="pkg" name="{name}"><skipped/></testcase>'


def run(*cases: str) -> str:
    return "<testsuites><testsuite name='s'>" + "".join(cases) + "</testsuite></testsuites>"


def case(template: str, name: str, time: str = "1.0") -> str:
    return template.format(name=name, time=time)


class TestParsing(unittest.TestCase):
    def test_statuses_and_durations(self) -> None:
        outcomes = parse_junit_run(
            run(
                case(PASS, "b", "0.5"),
                case(FAIL, "a"),
                case(ERROR, "c"),
                case(SKIP, "d"),
            )
        )
        self.assertEqual(list(outcomes), ["pkg.a", "pkg.b", "pkg.c", "pkg.d"])
        self.assertEqual(outcomes["pkg.a"].status, FAILED)
        self.assertEqual(outcomes["pkg.b"].status, PASSED)
        self.assertEqual(outcomes["pkg.b"].duration, 0.5)
        self.assertEqual(outcomes["pkg.c"].status, FAILED)
        self.assertEqual(outcomes["pkg.d"].status, SKIPPED)
        self.assertIsNone(outcomes["pkg.d"].duration)

    def test_single_testsuite_root_and_duplicates(self) -> None:
        xml = "<testsuite>" + case(PASS, "a", "2") + case(FAIL, "a", "3") + "</testsuite>"
        outcome = parse_junit_run(xml)["pkg.a"]
        self.assertEqual((outcome.status, outcome.duration), (FAILED, 3.0))

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_run("<testsuites/>"), {})
        self.assertEqual(parse_junit_run("<testsuites><testsuite/></testsuites>"), {})
        report = analyze_junit_runs(["<testsuites/>", "<testsuite></testsuite>"])
        self.assertEqual(report.tests, ())
        self.assertEqual(report.skipped_only, ())
        self.assertEqual(json.loads(render_json(report)), {"skipped_only": [], "tests": []})

    def test_rejects_entity_and_doctype(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE t [<!ENTITY x "boom">]><testsuites>&x;</testsuites>',
            '<!DOCTYPE testsuites SYSTEM "file:///etc/passwd"><testsuites/>',
            "<testsuites><!ENTITY x 'y'></testsuites>",
            b"<!doctype testsuites><testsuites/>",
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaisesRegex(ValueError, "DOCTYPE or ENTITY"):
                    parse_junit_run(payload)
        with self.assertRaises(ValueError):
            analyze_junit_runs([run(case(PASS, "a")), payloads[0]])

    def test_rejects_malformed_input(self) -> None:
        for payload in ["", "<testsuites>", "<report/>", run(case(PASS, "a", "-1"))]:
            with self.subTest(payload=payload):
                with self.assertRaises(ValueError):
                    parse_junit_run(payload)
        with self.assertRaises(TypeError):
            parse_junit_run(None)  # type: ignore[arg-type]


class TestClassification(unittest.TestCase):
    def setUp(self) -> None:
        self.report = analyze_junit_runs(
            [
                run(case(PASS, "stable"), case(FAIL, "broken"), case(PASS, "flaky"),
                    case(PASS, "regressed"), case(SKIP, "ignored"), case(FAIL, "recovered")),
                run(case(PASS, "stable"), case(FAIL, "broken"), case(FAIL, "flaky"),
                    case(PASS, "regressed"), case(SKIP, "ignored"), case(PASS, "recovered")),
                run(case(PASS, "stable"), case(FAIL, "broken"), case(PASS, "flaky"),
                    case(FAIL, "regressed"), case(SKIP, "ignored"), case(PASS, "recovered")),
            ]
        )
        self.by_id = {stats.test_id: stats for stats in self.report.tests}

    def test_multi_run_transitions(self) -> None:
        classes = {test_id: s.classification for test_id, s in self.by_id.items()}
        self.assertEqual(
            classes,
            {
                "pkg.stable": STABLE_PASS,
                "pkg.broken": STABLE_FAIL,
                "pkg.flaky": FLAKY,
                "pkg.regressed": NEWLY_REGRESSED,
                "pkg.recovered": FLAKY,
            },
        )
        self.assertEqual(self.by_id["pkg.flaky"].outcomes, (PASSED, FAILED, PASSED))
        self.assertEqual(self.by_id["pkg.flaky"].flakiness, Fraction(1))
        self.assertEqual(self.by_id["pkg.regressed"].flakiness, Fraction(1, 2))

    def test_exact_pass_rates(self) -> None:
        self.assertEqual(self.by_id["pkg.flaky"].pass_rate, Fraction(2, 3))
        self.assertEqual(self.by_id["pkg.regressed"].pass_rate, Fraction(2, 3))
        self.assertEqual(self.by_id["pkg.broken"].pass_rate, Fraction(0))
        self.assertEqual(self.by_id["pkg.stable"].pass_rate, Fraction(1))

    def test_skipped_tests(self) -> None:
        self.assertEqual(self.report.skipped_only, ("pkg.ignored",))
        self.assertNotIn("pkg.ignored", self.by_id)

        report = analyze_junit_runs(
            [run(case(PASS, "a")), run(case(SKIP, "a")), run(case(FAIL, "a"))]
        )
        (stats,) = report.tests
        self.assertEqual(stats.outcomes, (PASSED, SKIPPED, FAILED))
        self.assertEqual((stats.passes, stats.failures, stats.skips), (1, 1, 1))
        self.assertEqual(stats.pass_rate, Fraction(1, 2))
        self.assertEqual(stats.classification, NEWLY_REGRESSED)

    def test_ranking_by_flakiness_then_failures(self) -> None:
        self.assertEqual(
            [stats.test_id for stats in self.report.tests],
            ["pkg.flaky", "pkg.recovered", "pkg.regressed", "pkg.broken", "pkg.stable"],
        )

    def test_duration_p95_nearest_rank(self) -> None:
        runs = [run(case(PASS, "a", str(t))) for t in range(1, 21)]
        runs.append(run(case(SKIP, "a")))
        (stats,) = analyze_junit_runs(runs).tests
        self.assertEqual(stats.duration_p95, 19.0)

        (untimed,) = analyze_junit_runs([run('<testcase name="t"/>')]).tests
        self.assertIsNone(untimed.duration_p95)


class TestRendering(unittest.TestCase):
    def setUp(self) -> None:
        self.runs = [
            run(case(PASS, "b|pipe", "0.25"), case(PASS, "a")),
            run(case(FAIL, "b|pipe", "0.75"), case(PASS, "a")),
        ]

    def test_json_is_deterministic_and_exact(self) -> None:
        first = render_json(analyze_junit_runs(self.runs))
        self.assertEqual(first, render_json(analyze_junit_runs(list(self.runs))))
        payload = json.loads(first)
        self.assertEqual([t["test_id"] for t in payload["tests"]], ["pkg.b|pipe", "pkg.a"])
        top = payload["tests"][0]
        self.assertEqual(top["classification"], NEWLY_REGRESSED)
        self.assertEqual(top["pass_rate"], "1/2")
        self.assertEqual(top["duration_p95"], 0.75)
        self.assertEqual(list(top), sorted(top))

    def test_markdown_table(self) -> None:
        markdown = render_markdown(analyze_junit_runs(self.runs))
        lines = markdown.splitlines()
        self.assertTrue(lines[0].startswith("| Rank | Test | Classification"))
        self.assertEqual(
            lines[2],
            "| 1 | pkg.b\\|pipe | newly_regressed | 1 | 1 | 1/2 (50.00%) | 0.750 |",
        )
        self.assertEqual(
            lines[3], "| 2 | pkg.a | stable_pass | 0 | 0 | 1 (100.00%) | 1.000 |"
        )

    def test_markdown_lists_skipped_only(self) -> None:
        markdown = render_markdown(analyze_junit_runs([run(case(SKIP, "s"))]))
        self.assertTrue(markdown.endswith("Skipped in every run: pkg.s\n"))


if __name__ == "__main__":
    unittest.main()
