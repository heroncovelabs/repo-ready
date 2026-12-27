import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d27o9a_095 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    JUnitFlakinessError,
    classify_runs,
    parse_junit_run,
    render_json,
    render_markdown,
)


def _case(name: str, outcome: str, time: str = "1.0") -> str:
    body = {
        PASSED: "",
        FAILED: '<failure message="boom"/>',
        SKIPPED: "<skipped/>",
        "error": '<error message="crash"/>',
    }[outcome]
    return f'<testcase classname="pkg.T" name="{name}" time="{time}">{body}</testcase>'


def _report(*cases: str) -> str:
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        f'<testsuites><testsuite name="s">{"".join(cases)}</testsuite></testsuites>'
    )


def _runs(table: dict[str, str]) -> list:
    """Build runs from {test name: outcome letters per run}; '-' means absent."""
    letters = {"P": PASSED, "F": FAILED, "S": SKIPPED}
    width = max(len(history) for history in table.values())
    runs = []
    for index in range(width):
        cases = [
            _case(name, letters[history[index]], time=str(index + 1))
            for name, history in table.items()
            if history[index] != "-"
        ]
        runs.append(parse_junit_run(_report(*cases), f"run-{index + 1}"))
    return runs


class ParseTest(unittest.TestCase):
    def test_parses_statuses_and_durations(self) -> None:
        run = parse_junit_run(
            _report(
                _case("a", PASSED, "0.5"),
                _case("b", FAILED),
                _case("c", "error"),
                _case("d", SKIPPED),
            ),
            "r1",
        )
        self.assertEqual(run.run_id, "r1")
        statuses = {name: case.status for name, case in run.cases.items()}
        self.assertEqual(
            statuses,
            {"pkg.T.a": PASSED, "pkg.T.b": FAILED, "pkg.T.c": FAILED, "pkg.T.d": SKIPPED},
        )
        self.assertEqual(run.cases["pkg.T.a"].duration, 0.5)

    def test_single_testsuite_root_and_bytes(self) -> None:
        document = b'<testsuite><testcase name="solo"/></testsuite>'
        run = parse_junit_run(document, "r1")
        self.assertEqual(run.cases["solo"].status, PASSED)
        self.assertEqual(run.cases["solo"].duration, 0.0)

    def test_duplicate_case_keeps_worst_outcome(self) -> None:
        run = parse_junit_run(
            _report(_case("a", FAILED, "1"), _case("a", PASSED, "2")), "r1"
        )
        self.assertEqual(run.cases["pkg.T.a"].status, FAILED)
        self.assertEqual(run.cases["pkg.T.a"].duration, 3.0)

    def test_empty_suites(self) -> None:
        for document in ("<testsuites/>", '<testsuite name="s" tests="0"/>'):
            self.assertEqual(parse_junit_run(document, "r").cases, {})
        report = classify_runs([parse_junit_run("<testsuites/>", "r")])
        self.assertEqual(report.tests, ())
        self.assertEqual(json.loads(render_json(report))["tests"], [])
        self.assertIn("_no executed tests_", render_markdown(report))

    def test_rejects_entity_payloads(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE lolz [<!ENTITY lol "lol">]>'
            "<testsuites><testsuite name='&lol;'/></testsuites>",
            '<!DOCTYPE testsuites SYSTEM "file:///etc/passwd"><testsuites/>',
            '<!-- c --><!doctype testsuites><testsuites/>',
            '<testsuites><!ENTITY x "y"></testsuites>',
            b'<!DOCTYPE t [<!ENTITY x "y">]><testsuites/>',
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaisesRegex(JUnitFlakinessError, "DOCTYPE/ENTITY"):
                    parse_junit_run(payload, "r")

    def test_rejects_malformed_input(self) -> None:
        bad = [
            "<testsuites>",
            "<html/>",
            '<testsuite><testcase name="a" time="slow"/></testsuite>',
            '<testsuite><testcase name="a" time="-1"/></testsuite>',
            '<testsuite><testcase classname="x"/></testsuite>',
            b"\xff\xfe<testsuites/>",
        ]
        for document in bad:
            with self.subTest(document=document):
                with self.assertRaises(JUnitFlakinessError):
                    parse_junit_run(document, "r")


class ClassifyTest(unittest.TestCase):
    def test_multi_run_transitions(self) -> None:
        report = classify_runs(
            _runs(
                {
                    "always_pass": "PPPP",
                    "always_fail": "FFFF",
                    "regressed": "PPFF",
                    "recovered": "FFPP",
                    "flip_flop": "PFPF",
                    "late_fail": "PPPF",
                }
            )
        )
        by_name = {test.identifier: test for test in report.tests}
        self.assertEqual(
            {name: test.classification for name, test in by_name.items()},
            {
                "pkg.T.always_pass": STABLE_PASS,
                "pkg.T.always_fail": STABLE_FAIL,
                "pkg.T.regressed": NEWLY_REGRESSED,
                "pkg.T.recovered": FLAKY,
                "pkg.T.flip_flop": FLAKY,
                "pkg.T.late_fail": NEWLY_REGRESSED,
            },
        )
        self.assertEqual(by_name["pkg.T.flip_flop"].transitions, 3)
        self.assertEqual(by_name["pkg.T.late_fail"].pass_rate, Fraction(3, 4))
        self.assertEqual(report.counts()[FLAKY], 2)
        self.assertEqual(
            [test.identifier for test in report.tests],
            [
                "pkg.T.flip_flop",
                "pkg.T.recovered",
                "pkg.T.regressed",
                "pkg.T.late_fail",
                "pkg.T.always_fail",
                "pkg.T.always_pass",
            ],
        )

    def test_skipped_runs_are_ignored_for_classification(self) -> None:
        report = classify_runs(
            _runs({"gap": "PSFS", "never_run": "SS-S", "absent": "P--F"})
        )
        by_name = {test.identifier: test for test in report.tests}
        self.assertEqual(by_name["pkg.T.gap"].classification, NEWLY_REGRESSED)
        self.assertEqual(by_name["pkg.T.gap"].skips, 2)
        self.assertEqual(by_name["pkg.T.gap"].pass_rate, Fraction(1, 2))
        self.assertEqual(by_name["pkg.T.absent"].classification, NEWLY_REGRESSED)
        self.assertEqual(report.skipped_only, ("pkg.T.never_run",))
        self.assertNotIn("pkg.T.never_run", by_name)
        self.assertEqual(by_name["pkg.T.absent"].to_dict()["history"], "P--F")

    def test_duration_p95_nearest_rank(self) -> None:
        cases = [_case("t", PASSED, str(seconds)) for seconds in range(1, 21)]
        runs = [parse_junit_run(_report(case), f"r{i}") for i, case in enumerate(cases)]
        runs.append(parse_junit_run(_report(_case("t", SKIPPED, "999")), "skip"))
        (test,) = classify_runs(runs).tests
        self.assertEqual(test.duration_p95, 19.0)

        (single,) = classify_runs(runs[:1]).tests
        self.assertEqual(single.duration_p95, 1.0)


class RenderTest(unittest.TestCase):
    def setUp(self) -> None:
        self.runs = _runs({"b|pipe": "PFP", "a": "PPF", "c": "PPP", "s": "SSS"})

    def test_json_is_sorted_and_deterministic(self) -> None:
        rendered = render_json(classify_runs(self.runs))
        self.assertEqual(rendered, render_json(classify_runs(list(self.runs))))
        payload = json.loads(rendered)
        self.assertEqual(list(payload), sorted(payload))
        self.assertEqual(payload["runs"], ["run-1", "run-2", "run-3"])
        self.assertEqual(payload["skipped_only"], ["pkg.T.s"])
        self.assertEqual(
            payload["counts"],
            {FLAKY: 1, NEWLY_REGRESSED: 1, STABLE_FAIL: 0, STABLE_PASS: 1},
        )
        first = payload["tests"][0]
        self.assertEqual(first["identifier"], "pkg.T.b|pipe")
        self.assertEqual(first["pass_rate"], "2/3")
        self.assertEqual(first["history"], "PFP")
        self.assertEqual(
            [test["identifier"] for test in payload["tests"]],
            ["pkg.T.b|pipe", "pkg.T.a", "pkg.T.c"],
        )

    def test_markdown_table_ranked(self) -> None:
        markdown = render_markdown(classify_runs(self.runs))
        rows = [line for line in markdown.splitlines() if line.startswith("| ")]
        self.assertIn("Rank | Test", rows[0])
        self.assertTrue(rows[2].startswith("| 1 | pkg.T.b\\|pipe | flaky | 2/3 (66.67%)"))
        self.assertTrue(rows[3].startswith("| 2 | pkg.T.a | newly_regressed"))
        self.assertIn("| 3 | pkg.T.c | stable_pass | 1 (100.00%)", rows[4])
        self.assertIn("- pkg.T.s", markdown)
        self.assertIn("Runs (oldest first): run-1, run-2, run-3", markdown)


if __name__ == "__main__":
    unittest.main()
