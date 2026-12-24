import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_m23_d01 import (
    FAILED,
    PASSED,
    SKIPPED,
    CaseResult,
    JUnitParseError,
    analyze_documents,
    analyze_runs,
    parse_junit_xml,
    render_json,
    render_markdown,
)


def _suite(*cases: str) -> str:
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<testsuites><testsuite name="s">' + "".join(cases) + "</testsuite></testsuites>"
    )


def _case(name: str, outcome: str = PASSED, time: str = "0.1") -> str:
    body = {PASSED: "", FAILED: "<failure message='boom'/>", SKIPPED: "<skipped/>"}[outcome]
    return f'<testcase classname="pkg.T" name="{name}" time="{time}">{body}</testcase>'


class TestParse(unittest.TestCase):
    def test_outcomes_and_durations(self) -> None:
        xml = _suite(
            _case("a"),
            _case("b", FAILED, "1.5"),
            _case("c", SKIPPED),
            '<testcase name="d"><error/></testcase>',
        )
        self.assertEqual(
            parse_junit_xml(xml.encode()),
            [
                CaseResult("pkg.T::a", PASSED, 0.1),
                CaseResult("pkg.T::b", FAILED, 1.5),
                CaseResult("pkg.T::c", SKIPPED, 0.1),
                CaseResult("d", FAILED, 0.0),
            ],
        )

    def test_single_testsuite_root(self) -> None:
        xml = f'<testsuite name="s">{_case("a")}</testsuite>'
        self.assertEqual(parse_junit_xml(xml), [CaseResult("pkg.T::a", PASSED, 0.1)])

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), [])
        self.assertEqual(parse_junit_xml('<testsuite name="s" tests="0"></testsuite>'), [])
        report = analyze_documents(["<testsuites/>", "<testsuites></testsuites>"])
        self.assertEqual(report.run_count, 2)
        self.assertEqual(report.tests, ())
        self.assertIn("_no executed tests_", render_markdown(report))

    def test_rejects_entity_payloads(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE x [<!ENTITY a "aaaa">]>'
            "<testsuites>&a;</testsuites>",
            '<!DOCTYPE testsuites SYSTEM "file:///etc/passwd"><testsuites/>',
            '<testsuites><!ENTITY a "b"></testsuites>',
            "<!doctype testsuites><testsuites/>",
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaisesRegex(JUnitParseError, "not allowed"):
                    parse_junit_xml(payload)
                with self.assertRaises(JUnitParseError):
                    parse_junit_xml(payload.encode())

    def test_rejects_malformed_input(self) -> None:
        for bad in [
            "<testsuites>",
            "<report/>",
            b"\xff\xfe<testsuites/>",
            _suite('<testcase classname="x"/>'),
            _suite(_case("a", time="soon")),
            _suite(_case("a", time="-1")),
            _suite(_case("a", time="nan")),
        ]:
            with self.subTest(bad=bad):
                with self.assertRaises(JUnitParseError):
                    parse_junit_xml(bad)


class TestAnalyze(unittest.TestCase):
    def _report(self, histories: dict[str, str]):
        symbols = {"P": PASSED, "F": FAILED, "S": SKIPPED}
        run_count = max(len(h) for h in histories.values())
        runs = []
        for index in range(run_count):
            cases = [
                _case(name, symbols[history[index]], str(index + 1))
                for name, history in histories.items()
                if index < len(history) and history[index] != "-"
            ]
            runs.append(_suite(*cases))
        return analyze_documents(runs)

    def test_multi_run_transitions(self) -> None:
        report = self._report(
            {
                "always_pass": "PPPP",
                "always_fail": "FFFF",
                "regressed": "PPFF",
                "fixed": "FFPP",
                "flapping": "PFPF",
                "late_flip": "PPPF",
            }
        )
        by_id = {s.test_id.split("::")[1]: s for s in report.tests}
        self.assertEqual(by_id["always_pass"].classification, "stable_pass")
        self.assertEqual(by_id["always_fail"].classification, "stable_fail")
        self.assertEqual(by_id["regressed"].classification, "newly_regressed")
        self.assertEqual(by_id["late_flip"].classification, "newly_regressed")
        self.assertEqual(by_id["fixed"].classification, "flaky")
        self.assertEqual(by_id["flapping"].classification, "flaky")

        flapping = by_id["flapping"]
        self.assertEqual(flapping.pass_rate, Fraction(1, 2))
        self.assertEqual(flapping.flakiness, Fraction(1))
        self.assertEqual(by_id["late_flip"].pass_rate, Fraction(3, 4))
        self.assertEqual(by_id["late_flip"].flakiness, Fraction(1, 3))

        ranked = [s.test_id.split("::")[1] for s in report.tests]
        self.assertEqual(
            ranked,
            ["flapping", "fixed", "regressed", "late_flip", "always_fail", "always_pass"],
        )

    def test_skipped_and_absent_runs_are_ignored(self) -> None:
        report = self._report({"sometimes": "PS-F", "never": "SSS", "other": "PPP"})
        by_id = {s.test_id.split("::")[1]: s for s in report.tests}
        sometimes = by_id["sometimes"]
        self.assertEqual(sometimes.classification, "newly_regressed")
        self.assertEqual(sometimes.history, "PS-F")
        self.assertEqual((sometimes.passes, sometimes.failures, sometimes.skips), (1, 1, 1))
        self.assertEqual(sometimes.pass_rate, Fraction(1, 2))
        self.assertEqual(report.skipped_only, ("pkg.T::never",))
        self.assertNotIn("never", by_id)

    def test_duration_p95_nearest_rank(self) -> None:
        runs = [[CaseResult("t", PASSED, float(d))] for d in range(20, 0, -1)]
        self.assertEqual(analyze_runs(runs).tests[0].duration_p95, 19.0)
        runs.append([CaseResult("t", SKIPPED, 999.0)])
        self.assertEqual(analyze_runs(runs).tests[0].duration_p95, 19.0)
        self.assertEqual(
            analyze_runs([[CaseResult("t", PASSED, 2.5)]]).tests[0].duration_p95, 2.5
        )

    def test_duplicate_cases_in_one_run_keep_worst_outcome(self) -> None:
        run = [CaseResult("t", PASSED, 1.0), CaseResult("t", FAILED, 2.0)]
        stats = analyze_runs([run]).tests[0]
        self.assertEqual((stats.classification, stats.duration_p95), ("stable_fail", 3.0))


class TestRender(unittest.TestCase):
    def setUp(self) -> None:
        runs = [
            [CaseResult("b|x", PASSED, 0.5), CaseResult("a", PASSED, 1.0)],
            [CaseResult("b|x", FAILED, 0.25), CaseResult("a", PASSED, 2.0)],
            [CaseResult("b|x", PASSED, 0.75), CaseResult("s", SKIPPED, 0.0)],
        ]
        self.report = analyze_runs(runs)

    def test_json_is_sorted_and_exact(self) -> None:
        text = render_json(self.report)
        self.assertEqual(text, render_json(self.report))
        data = json.loads(text)
        self.assertEqual(list(data), sorted(data))
        self.assertEqual(data["run_count"], 3)
        self.assertEqual(data["skipped_only"], ["s"])
        self.assertEqual(
            data["summary"],
            {"flaky": 1, "newly_regressed": 0, "stable_fail": 0, "stable_pass": 1},
        )
        self.assertEqual([t["test_id"] for t in data["tests"]], ["b|x", "a"])
        self.assertEqual(data["tests"][0]["pass_rate"], "2/3")
        self.assertEqual(data["tests"][0]["flakiness"], "1")
        self.assertEqual(data["tests"][0]["history"], "PFP")
        self.assertEqual(data["tests"][1]["history"], "PP-")

    def test_markdown_table(self) -> None:
        lines = render_markdown(self.report).splitlines()
        self.assertEqual(lines[0], "# Flaky test triage (3 runs)")
        self.assertEqual(
            lines[4], "| 1 | `b\\|x` | flaky | 1.00 | 1 | 66.67% | 0.750 | `PFP` |"
        )
        self.assertEqual(
            lines[5], "| 2 | `a` | stable_pass | 0.00 | 0 | 100.00% | 2.000 | `PP-` |"
        )
        self.assertEqual(lines[-1], "- `s`")


if __name__ == "__main__":
    unittest.main()
