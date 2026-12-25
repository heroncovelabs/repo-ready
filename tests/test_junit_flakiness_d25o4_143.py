import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d25o4_143 import (
    ABSENT,
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    CaseResult,
    classify_runs,
    parse_run,
    to_json,
    to_markdown,
)


def junit(*cases: str) -> str:
    """Wrap ``<testcase>`` snippets in a minimal JUnit document."""
    body = "\n".join(cases)
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        f'<testsuites><testsuite name="unit">{body}</testsuite></testsuites>'
    )


def ok(name: str, time: str = "0.1") -> str:
    return f'<testcase classname="pkg" name="{name}" time="{time}"/>'


def fail(name: str, time: str = "0.1") -> str:
    return (
        f'<testcase classname="pkg" name="{name}" time="{time}">'
        '<failure message="boom">token=hunter2</failure></testcase>'
    )


def skip(name: str) -> str:
    return f'<testcase classname="pkg" name="{name}"><skipped/></testcase>'


class ParseRunTests(unittest.TestCase):
    def test_parses_outcomes_and_durations(self) -> None:
        xml = junit(
            ok("a", "0.5"),
            fail("b"),
            '<testcase classname="pkg" name="c"><error type="E"/></testcase>',
            skip("d"),
        )
        self.assertEqual(
            parse_run(xml),
            {
                "pkg.a": CaseResult(PASSED, 0.5),
                "pkg.b": CaseResult(FAILED, 0.1),
                "pkg.c": CaseResult(FAILED, None),
                "pkg.d": CaseResult(SKIPPED, None),
            },
        )

    def test_bare_testsuite_and_namespaces(self) -> None:
        xml = '<testsuite xmlns="urn:x"><testcase name="t"/></testsuite>'
        self.assertEqual(parse_run(xml), {"t": CaseResult(PASSED, None)})

    def test_duplicate_case_in_run_keeps_worst_outcome(self) -> None:
        xml = junit(ok("a", "0.2"), fail("a", "0.4"))
        self.assertEqual(parse_run(xml), {"pkg.a": CaseResult(FAILED, 0.4)})

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_run("<testsuites/>"), {})
        self.assertEqual(parse_run(junit()), {})

    def test_rejects_doctype_and_entities(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE t [<!ENTITY x "y">]>'
            "<testsuites>&x;</testsuites>",
            '<!DOCTYPE testsuites SYSTEM "file:///etc/passwd"><testsuites/>',
            "<testsuites><!ENTITY x 'y'></testsuites>",
            "<testsuites>&undefined;</testsuites>",
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaises(ValueError) as ctx:
                    parse_run(payload)
                self.assertNotIn("passwd", str(ctx.exception))

    def test_rejects_malformed_and_unexpected_input(self) -> None:
        for payload in ["", "<testsuites>", "<html/>", junit(ok("a", "abc"))]:
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                parse_run(payload)
        with self.assertRaises(TypeError):
            parse_run(b"<testsuites/>")  # type: ignore[arg-type]


class ClassifyRunsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.runs = [
            junit(ok("stable"), fail("broken"), ok("regress"), ok("flaky"), fail("fixed"), skip("never")),
            junit(ok("stable"), fail("broken"), ok("regress"), fail("flaky"), ok("fixed"), skip("never")),
            junit(ok("stable"), fail("broken"), fail("regress"), ok("flaky"), ok("fixed"), skip("never")),
            junit(ok("stable"), fail("broken"), fail("regress"), fail("flaky"), ok("fixed")),
        ]
        self.report = classify_runs(self.runs)
        self.by_id = {entry.test_id: entry for entry in self.report.tests}

    def test_multi_run_transitions(self) -> None:
        classes = {test_id: entry.classification for test_id, entry in self.by_id.items()}
        self.assertEqual(
            classes,
            {
                "pkg.stable": STABLE_PASS,
                "pkg.broken": STABLE_FAIL,
                "pkg.regress": NEWLY_REGRESSED,
                "pkg.flaky": FLAKY,
                "pkg.fixed": FLAKY,
            },
        )
        self.assertEqual(self.by_id["pkg.flaky"].flips, 3)
        self.assertEqual(self.by_id["pkg.regress"].flips, 1)

    def test_exact_pass_rates(self) -> None:
        self.assertEqual(self.by_id["pkg.flaky"].pass_rate, Fraction(1, 2))
        self.assertEqual(self.by_id["pkg.fixed"].pass_rate, Fraction(3, 4))
        self.assertEqual(self.by_id["pkg.broken"].pass_rate, Fraction(0))

    def test_ranking_by_flakiness_then_failures(self) -> None:
        ranked = [entry.test_id for entry in self.report.tests]
        self.assertEqual(
            ranked, ["pkg.flaky", "pkg.regress", "pkg.fixed", "pkg.broken", "pkg.stable"]
        )

    def test_skipped_runs_are_excluded(self) -> None:
        runs = [junit(ok("t")), junit(skip("t")), junit(fail("t")), junit()]
        entry = classify_runs(runs).tests[0]
        self.assertEqual(entry.outcomes, (PASSED, SKIPPED, FAILED, ABSENT))
        self.assertEqual(entry.classification, NEWLY_REGRESSED)
        self.assertEqual((entry.passed, entry.failed, entry.skipped), (1, 1, 1))
        self.assertEqual(entry.pass_rate, Fraction(1, 2))
        self.assertEqual(self.report.never_executed, ("pkg.never",))

    def test_duration_p95_nearest_rank(self) -> None:
        runs = [junit(ok("t", str(i))) for i in range(1, 21)] + [junit(skip("t"))]
        self.assertEqual(classify_runs(runs).tests[0].duration_p95, 19.0)
        self.assertEqual(self.by_id["pkg.stable"].duration_p95, 0.1)

    def test_empty_runs(self) -> None:
        for runs in ([], [junit(), "<testsuites/>"]):
            with self.subTest(runs=runs):
                report = classify_runs(runs)
                self.assertEqual(report.tests, ())
                self.assertEqual(report.never_executed, ())
                self.assertIn("_no executed tests_", to_markdown(report))


class RenderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.runs = [junit(ok("a"), fail("b|c")), junit(fail("a"), fail("b|c"))]

    def test_json_is_deterministic_and_sorted(self) -> None:
        first = to_json(classify_runs(self.runs))
        self.assertEqual(first, to_json(classify_runs(list(self.runs))))
        data = json.loads(first)
        self.assertEqual(list(data), sorted(data))
        self.assertEqual(data["run_count"], 2)
        self.assertEqual(
            data["summary"],
            {FLAKY: 0, NEWLY_REGRESSED: 1, STABLE_FAIL: 1, STABLE_PASS: 0},
        )
        self.assertEqual([t["test_id"] for t in data["tests"]], ["pkg.a", "pkg.b|c"])
        self.assertEqual(data["tests"][0]["pass_rate"], 0.5)
        self.assertNotIn("hunter2", first)

    def test_markdown_table(self) -> None:
        markdown = to_markdown(classify_runs(self.runs))
        lines = markdown.splitlines()
        self.assertEqual(lines[0], "# Flaky test triage (2 runs)")
        self.assertEqual(
            lines[4], "| 1 | pkg.a | newly_regressed | 50.00% (1/2) | 1 | 1 | 0 | 1 | 0.100 |"
        )
        self.assertEqual(
            lines[5], "| 2 | pkg.b\\|c | stable_fail | 0.00% (0/2) | 0 | 2 | 0 | 0 | 0.100 |"
        )


if __name__ == "__main__":
    unittest.main()
