import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d25o5_182 import (
    FAIL,
    FLAKY,
    NEWLY_REGRESSED,
    PASS,
    SKIP,
    STABLE_FAIL,
    STABLE_PASS,
    CaseResult,
    JUnitParseError,
    classify_runs,
    parse_junit_run,
    render_json,
    render_markdown,
)


def junit(*cases: str) -> str:
    body = "\n".join(cases)
    return f'<?xml version="1.0"?>\n<testsuites><testsuite name="unit">{body}</testsuite></testsuites>'


def case(name: str, outcome: str = PASS, time: str = "0.1") -> str:
    inner = {PASS: "", FAIL: "<failure message='boom'/>", SKIP: "<skipped/>"}[outcome]
    return f'<testcase classname="pkg.t" name="{name}" time="{time}">{inner}</testcase>'


class TestParseJUnitRun(unittest.TestCase):
    def test_parses_outcomes_and_durations(self) -> None:
        xml = junit(
            case("ok", PASS, "0.25"),
            case("bad", FAIL),
            '<testcase classname="pkg.t" name="err"><error type="E"/></testcase>',
            case("skip", SKIP),
        )
        self.assertEqual(
            parse_junit_run(xml),
            [
                CaseResult("pkg.t::ok", PASS, 0.25),
                CaseResult("pkg.t::bad", FAIL, 0.1),
                CaseResult("pkg.t::err", FAIL, 0.0),
                CaseResult("pkg.t::skip", SKIP, 0.1),
            ],
        )

    def test_accepts_bare_testsuite_root_and_bytes(self) -> None:
        xml = b'<testsuite name="x"><testcase name="solo" time="1"/></testsuite>'
        self.assertEqual(parse_junit_run(xml), [CaseResult("solo", PASS, 1.0)])

    def test_empty_suites_yield_no_results(self) -> None:
        self.assertEqual(parse_junit_run("<testsuites/>"), [])
        self.assertEqual(parse_junit_run(junit()), [])

    def test_rejects_entity_payload(self) -> None:
        payload = (
            '<?xml version="1.0"?>\n'
            '<!DOCTYPE lolz [<!ENTITY lol "lol"><!ENTITY lol2 "&lol;&lol;">]>\n'
            '<testsuites><testsuite><testcase name="&lol2;"/></testsuite></testsuites>'
        )
        with self.assertRaisesRegex(JUnitParseError, "DOCTYPE and ENTITY"):
            parse_junit_run(payload)
        with self.assertRaises(JUnitParseError):
            parse_junit_run(payload.encode("utf-8"))

    def test_rejects_external_entity_and_lowercase_doctype(self) -> None:
        payload = '<!doctype x SYSTEM "file:///etc/passwd"><testsuites/>'
        with self.assertRaises(JUnitParseError):
            parse_junit_run(payload)

    def test_rejects_malformed_xml_root_and_time(self) -> None:
        with self.assertRaises(JUnitParseError):
            parse_junit_run("<testsuites><testsuite>")
        with self.assertRaises(JUnitParseError):
            parse_junit_run("<report/>")
        with self.assertRaises(JUnitParseError):
            parse_junit_run(junit(case("t", PASS, "fast")))


class TestClassifyRuns(unittest.TestCase):
    def runs(self, *outcome_rows: dict[str, str]) -> list[list[CaseResult]]:
        return [parse_junit_run(junit(*(case(n, o) for n, o in row.items()))) for row in outcome_rows]

    def by_id(self, report):
        return {entry.test_id.split("::")[-1]: entry for entry in report.tests}

    def test_multi_run_transitions(self) -> None:
        report = classify_runs(
            self.runs(
                {"steady": PASS, "broken": FAIL, "regressed": PASS, "flip": PASS, "fixed": FAIL},
                {"steady": PASS, "broken": FAIL, "regressed": PASS, "flip": FAIL, "fixed": PASS},
                {"steady": PASS, "broken": FAIL, "regressed": FAIL, "flip": PASS, "fixed": PASS},
            )
        )
        entries = self.by_id(report)
        self.assertEqual(entries["steady"].classification, STABLE_PASS)
        self.assertEqual(entries["broken"].classification, STABLE_FAIL)
        self.assertEqual(entries["regressed"].classification, NEWLY_REGRESSED)
        self.assertEqual(entries["flip"].classification, FLAKY)
        self.assertEqual(entries["fixed"].classification, FLAKY)
        self.assertEqual(entries["flip"].flips, 2)
        self.assertEqual(entries["regressed"].pass_rate, Fraction(2, 3))
        self.assertEqual(entries["broken"].pass_rate, Fraction(0))
        self.assertEqual(report.run_count, 3)

    def test_regression_followed_by_recovery_is_flaky(self) -> None:
        report = classify_runs(self.runs({"t": PASS}, {"t": FAIL}, {"t": FAIL}, {"t": PASS}))
        self.assertEqual(report.tests[0].classification, FLAKY)

    def test_skipped_runs_are_ignored_and_all_skipped_listed(self) -> None:
        report = classify_runs(
            self.runs(
                {"mostly": PASS, "never": SKIP},
                {"mostly": SKIP, "never": SKIP},
                {"mostly": FAIL, "never": SKIP},
            )
        )
        entry = self.by_id(report)["mostly"]
        self.assertEqual(entry.outcomes, (PASS, FAIL))
        self.assertEqual(entry.pass_rate, Fraction(1, 2))
        self.assertEqual(entry.classification, NEWLY_REGRESSED)
        self.assertEqual(report.skipped, ("pkg.t::never",))

    def test_duration_p95_uses_nearest_rank(self) -> None:
        runs = [[CaseResult("t", PASS, float(i))] for i in range(1, 21)]
        runs.append([CaseResult("t", SKIP, 999.0)])
        self.assertEqual(classify_runs(runs).tests[0].duration_p95, 19.0)
        self.assertEqual(classify_runs([[CaseResult("t", PASS, 0.5)]]).tests[0].duration_p95, 0.5)

    def test_duplicate_cases_in_one_run_fail_wins(self) -> None:
        report = classify_runs([[CaseResult("t", PASS, 1.0), CaseResult("t", FAIL, 2.0)]])
        self.assertEqual(report.tests[0].outcomes, (FAIL,))
        self.assertEqual(report.tests[0].duration_p95, 2.0)

    def test_ranking_by_flips_then_failures_then_id(self) -> None:
        report = classify_runs(
            self.runs(
                {"a": PASS, "b": FAIL, "c": PASS, "d": FAIL},
                {"a": PASS, "b": FAIL, "c": FAIL, "d": PASS},
                {"a": PASS, "b": FAIL, "c": PASS, "d": FAIL},
            )
        )
        self.assertEqual([e.test_id for e in report.tests], ["pkg.t::d", "pkg.t::c", "pkg.t::b", "pkg.t::a"])

    def test_empty_runs(self) -> None:
        report = classify_runs([])
        self.assertEqual((report.run_count, report.tests, report.skipped), (0, (), ()))
        report = classify_runs([parse_junit_run("<testsuites/>")])
        self.assertEqual((report.run_count, report.tests), (1, ()))


class TestRendering(unittest.TestCase):
    def setUp(self) -> None:
        self.runs = [
            [CaseResult("pkg::flip", PASS, 0.2), CaseResult("pkg::ok", PASS, 0.1)],
            [CaseResult("pkg::ok", PASS, 0.1), CaseResult("pkg::flip", FAIL, 0.4)],
            [CaseResult("pkg::flip", PASS, 0.3), CaseResult("pkg::ok", PASS, 0.1)],
        ]

    def test_json_is_deterministic_and_sorted(self) -> None:
        first = render_json(classify_runs(self.runs))
        second = render_json(classify_runs([list(reversed(run)) for run in self.runs]))
        self.assertEqual(first, second)
        data = json.loads(first)
        self.assertEqual(list(data), ["run_count", "skipped", "tests"])
        self.assertEqual([t["test_id"] for t in data["tests"]], ["pkg::flip", "pkg::ok"])
        flip = data["tests"][0]
        self.assertEqual(flip["pass_rate"], "2/3")
        self.assertEqual(flip["pass_rate_percent"], 66.67)
        self.assertEqual(flip["classification"], FLAKY)
        self.assertEqual(flip["duration_p95"], 0.4)
        self.assertEqual(list(flip), sorted(flip))

    def test_markdown_table(self) -> None:
        runs = self.runs + [[CaseResult("pkg::a|b", SKIP, 0.0)]]
        markdown = render_markdown(classify_runs(runs))
        lines = markdown.splitlines()
        self.assertEqual(lines[0], "## Flaky test triage (4 runs)")
        self.assertIn("| 1 | `pkg::flip` | flaky | 2/3 | 1 | 2 | 0.400 |", lines)
        self.assertIn("| 2 | `pkg::ok` | stable_pass | 3/3 | 0 | 0 | 0.100 |", lines)
        self.assertIn("- `pkg::a\\|b`", lines)

    def test_markdown_empty(self) -> None:
        self.assertIn("No executed tests found.", render_markdown(classify_runs([])))


if __name__ == "__main__":
    unittest.main()
