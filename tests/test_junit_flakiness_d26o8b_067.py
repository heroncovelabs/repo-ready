import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d26o8b_067 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    JunitParseError,
    classify_runs,
    parse_junit_xml,
    report_to_json,
    report_to_markdown,
)


def _suite(*cases: str) -> str:
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<testsuites><testsuite name="s">' + "".join(cases) + "</testsuite></testsuites>"
    )


def _case(name: str, status: str = PASSED, time: str = "0.1") -> str:
    body = {PASSED: "", FAILED: "<failure message='boom'/>", SKIPPED: "<skipped/>"}
    return f'<testcase classname="pkg.T" name="{name}" time="{time}">{body[status]}</testcase>'


def _runs(*statuses_per_run: dict[str, str]) -> list:
    return [
        parse_junit_xml(_suite(*(_case(n, s) for n, s in run.items())))
        for run in statuses_per_run
    ]


class ParseTests(unittest.TestCase):
    def test_parses_outcomes_and_durations(self) -> None:
        results = parse_junit_xml(
            _suite(
                _case("a", PASSED, "1.5"),
                _case("b", FAILED),
                "<testcase classname='pkg.T' name='c'><error/></testcase>",
                _case("d", SKIPPED),
            )
        )
        self.assertEqual(
            [(r.test_id, r.outcome) for r in results],
            [
                ("pkg.T.a", PASSED),
                ("pkg.T.b", FAILED),
                ("pkg.T.c", FAILED),
                ("pkg.T.d", SKIPPED),
            ],
        )
        self.assertEqual(results[0].duration, 1.5)
        self.assertEqual(results[2].duration, 0.0)

    def test_accepts_bare_testsuite_root_and_bytes(self) -> None:
        results = parse_junit_xml(b'<testsuite><testcase name="x"/></testsuite>')
        self.assertEqual([r.test_id for r in results], ["x"])

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), [])
        self.assertEqual(parse_junit_xml('<testsuite tests="0"></testsuite>'), [])

    def test_rejects_entity_payloads(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE t [<!ENTITY x "boom">]>'
            "<testsuites>&x;</testsuites>",
            '<!DOCTYPE testsuites SYSTEM "file:///etc/passwd"><testsuites/>',
            '<testsuites><!ENTITY x "y"></testsuites>',
            "<!-- c --><!doctype testsuites><testsuites/>",
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaises(JunitParseError):
                    parse_junit_xml(payload)

    def test_rejects_malformed_documents(self) -> None:
        for payload in [
            "<testsuites>",
            "<html/>",
            '<testsuite><testcase name="x" time="abc"/></testsuite>',
            '<testsuite><testcase name="x" time="-1"/></testsuite>',
            b"\xff\xfe<testsuites/>",
        ]:
            with self.subTest(payload=payload):
                with self.assertRaises(JunitParseError):
                    parse_junit_xml(payload)


class ClassifyTests(unittest.TestCase):
    def _by_id(self, report) -> dict:
        return {s.test_id: s for s in report.tests}

    def test_multi_run_transitions(self) -> None:
        report = classify_runs(
            _runs(
                {"ok": PASSED, "bad": FAILED, "reg": PASSED, "flip": PASSED, "fix": FAILED},
                {"ok": PASSED, "bad": FAILED, "reg": PASSED, "flip": FAILED, "fix": PASSED},
                {"ok": PASSED, "bad": FAILED, "reg": FAILED, "flip": PASSED, "fix": PASSED},
            )
        )
        stats = self._by_id(report)
        self.assertEqual(report.run_count, 3)
        self.assertEqual(stats["pkg.T.ok"].classification, STABLE_PASS)
        self.assertEqual(stats["pkg.T.bad"].classification, STABLE_FAIL)
        self.assertEqual(stats["pkg.T.reg"].classification, NEWLY_REGRESSED)
        self.assertEqual(stats["pkg.T.flip"].classification, FLAKY)
        self.assertEqual(stats["pkg.T.fix"].classification, FLAKY)
        self.assertEqual(stats["pkg.T.flip"].transitions, 2)
        self.assertEqual(stats["pkg.T.flip"].flakiness, Fraction(1))
        self.assertEqual(stats["pkg.T.reg"].pass_rate, Fraction(2, 3))
        self.assertEqual(stats["pkg.T.ok"].pass_rate, Fraction(1))
        self.assertEqual(stats["pkg.T.bad"].pass_rate, Fraction(0))

    def test_ranking_by_flakiness_then_failures(self) -> None:
        report = classify_runs(
            _runs(
                {"a": PASSED, "b": FAILED, "c": FAILED, "d": PASSED},
                {"a": FAILED, "b": PASSED, "c": FAILED, "d": PASSED},
                {"a": PASSED, "b": FAILED, "c": FAILED, "d": PASSED},
                {"a": PASSED, "b": FAILED, "c": FAILED, "d": PASSED},
            )
        )
        # a and b both have 2/3 flakiness; b failed more often.
        self.assertEqual(
            [s.test_id for s in report.tests],
            ["pkg.T.b", "pkg.T.a", "pkg.T.c", "pkg.T.d"],
        )

    def test_skipped_runs_are_excluded(self) -> None:
        report = classify_runs(
            _runs(
                {"s": PASSED, "never": SKIPPED},
                {"s": SKIPPED, "never": SKIPPED},
                {"s": FAILED},
            )
        )
        stats = self._by_id(report)
        self.assertEqual(stats["pkg.T.s"].classification, NEWLY_REGRESSED)
        self.assertEqual(stats["pkg.T.s"].skips, 1)
        self.assertEqual(stats["pkg.T.s"].pass_rate, Fraction(1, 2))
        self.assertEqual(stats["pkg.T.s"].transitions, 1)
        self.assertNotIn("pkg.T.never", stats)
        self.assertEqual(report.skipped_only, ("pkg.T.never",))

    def test_duration_p95_nearest_rank(self) -> None:
        runs = [
            parse_junit_xml(_suite(_case("t", PASSED, str(t))))
            for t in range(1, 21)
        ]
        runs.append(parse_junit_xml(_suite(_case("t", SKIPPED, "999"))))
        stats = classify_runs(runs).tests[0]
        self.assertEqual(stats.duration_p95, 19.0)

    def test_duplicate_case_in_run_keeps_worst_outcome(self) -> None:
        run = parse_junit_xml(_suite(_case("t", PASSED), _case("t", FAILED)))
        stats = classify_runs([run]).tests[0]
        self.assertEqual((stats.passes, stats.failures), (0, 1))

    def test_empty_runs(self) -> None:
        report = classify_runs([parse_junit_xml("<testsuites/>")])
        self.assertEqual(report.tests, ())
        self.assertEqual(json.loads(report_to_json(report))["tests"], [])
        self.assertIn("_no executed tests_", report_to_markdown(report))


class RenderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.runs = _runs(
            {"z": PASSED, "a|b": PASSED, "skip": SKIPPED},
            {"z": FAILED, "a|b": PASSED},
        )

    def test_json_is_deterministic_and_exact(self) -> None:
        text = report_to_json(classify_runs(self.runs))
        self.assertEqual(text, report_to_json(classify_runs(list(self.runs))))
        payload = json.loads(text)
        self.assertEqual(list(payload), sorted(payload))
        first = payload["tests"][0]
        self.assertEqual(first["test_id"], "pkg.T.z")
        self.assertEqual(first["rank"], 1)
        self.assertEqual(first["classification"], NEWLY_REGRESSED)
        self.assertEqual(first["pass_rate"], "1/2")
        self.assertEqual(first["flakiness"], "1/1")
        self.assertEqual(payload["skipped_only"], ["pkg.T.skip"])

    def test_markdown_table(self) -> None:
        markdown = report_to_markdown(classify_runs(self.runs))
        lines = markdown.splitlines()
        self.assertEqual(lines[0], "# Flaky test triage (2 runs)")
        self.assertIn(
            "| 1 | `pkg.T.z` | newly_regressed | 1/2 (50.0%) | 1 | 1/1 | 0 | 0.100 |",
            lines,
        )
        self.assertIn("`pkg.T.a\\|b`", markdown)
        self.assertIn("- `pkg.T.skip`", lines)


if __name__ == "__main__":
    unittest.main()
