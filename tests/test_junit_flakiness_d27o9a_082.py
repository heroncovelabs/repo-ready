import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d27o9a_082 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    CaseResult,
    analyze_junit_runs,
    classify_runs,
    duration_p95,
    parse_junit_run,
    render_json,
    render_markdown,
)


def junit(*cases: str) -> str:
    """Wrap ``(name, outcome, time)`` testcase snippets in a testsuites doc."""
    body = "".join(cases)
    return f'<?xml version="1.0"?><testsuites><testsuite name="s">{body}</testsuite></testsuites>'


def case(name: str, outcome: str = PASSED, time: str = "1.0") -> str:
    child = {PASSED: "", FAILED: "<failure message='boom'/>", SKIPPED: "<skipped/>"}[outcome]
    return f'<testcase classname="pkg.T" name="{name}" time="{time}">{child}</testcase>'


class ParseJunitRunTests(unittest.TestCase):
    def test_parses_statuses_and_durations(self) -> None:
        xml = junit(
            case("ok", PASSED, "0.5"),
            case("bad", FAILED, "2"),
            case("skip", SKIPPED, ""),
            '<testcase name="err"><error/></testcase>',
        )
        self.assertEqual(
            parse_junit_run(xml),
            {
                "pkg.T.ok": CaseResult(PASSED, 0.5),
                "pkg.T.bad": CaseResult(FAILED, 2.0),
                "pkg.T.skip": CaseResult(SKIPPED, 0.0),
                "err": CaseResult(FAILED, 0.0),
            },
        )

    def test_single_testsuite_root_and_namespaces(self) -> None:
        xml = '<testsuite xmlns="urn:x"><testcase name="a" time="3"/></testsuite>'
        self.assertEqual(parse_junit_run(xml), {"a": CaseResult(PASSED, 3.0)})

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_run("<testsuites/>"), {})
        self.assertEqual(parse_junit_run('<testsuite tests="0"></testsuite>'), {})

    def test_duplicate_case_keeps_worst_outcome(self) -> None:
        xml = junit(case("a", PASSED, "1"), case("a", FAILED, "0.2"), case("a", SKIPPED))
        self.assertEqual(parse_junit_run(xml), {"pkg.T.a": CaseResult(FAILED, 1.0)})

    def test_rejects_entity_payloads(self) -> None:
        payloads = [
            '<!DOCTYPE t [<!ENTITY x "boom">]><testsuites>&x;</testsuites>',
            '<?xml version="1.0"?>\n<!doctype testsuites SYSTEM "file:///etc/passwd">'
            "<testsuites/>",
            '<testsuites><!ENTITY x "y"></testsuites>',
            '<!DOCTYPE l [<!ENTITY a "a"><!ENTITY b "&a;&a;">]><testsuites>&b;</testsuites>',
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaisesRegex(ValueError, "DOCTYPE or ENTITY"):
                    parse_junit_run(payload)

    def test_rejects_invalid_documents(self) -> None:
        for payload in ["", "<testsuites>", "<report/>", "<testsuite><testcase/></testsuite>",
                        '<testsuite><testcase name="a" time="-1"/></testsuite>',
                        '<testsuite><testcase name="a" time="nan"/></testsuite>']:
            with self.subTest(payload=payload):
                with self.assertRaises(ValueError):
                    parse_junit_run(payload)

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            parse_junit_run(b"<testsuites/>")  # type: ignore[arg-type]


class ClassifyRunsTests(unittest.TestCase):
    def history(self, *statuses: str) -> list[dict[str, CaseResult]]:
        return [{"t": CaseResult(status, 1.0)} for status in statuses]

    def classify_one(self, *statuses: str):
        report = classify_runs(self.history(*statuses))
        self.assertEqual(len(report.tests), 1)
        return report.tests[0]

    def test_multi_run_transitions(self) -> None:
        expectations = {
            (PASSED, PASSED, PASSED): STABLE_PASS,
            (FAILED, FAILED): STABLE_FAIL,
            (PASSED, PASSED, FAILED): NEWLY_REGRESSED,
            (PASSED, FAILED, FAILED): NEWLY_REGRESSED,
            (PASSED, FAILED, PASSED): FLAKY,
            (FAILED, PASSED): FLAKY,
            (FAILED, PASSED, FAILED): FLAKY,
        }
        for statuses, expected in expectations.items():
            with self.subTest(statuses=statuses):
                self.assertEqual(self.classify_one(*statuses).classification, expected)

    def test_exact_rates_and_counts(self) -> None:
        test = self.classify_one(PASSED, FAILED, PASSED, PASSED)
        self.assertEqual(test.pass_rate, Fraction(3, 4))
        self.assertEqual(test.flips, 2)
        self.assertEqual(test.flip_rate, Fraction(2, 3))
        self.assertEqual((test.passes, test.failures, test.skips), (3, 1, 0))

        third = self.classify_one(PASSED, PASSED, FAILED)
        self.assertEqual(third.pass_rate, Fraction(2, 3))

    def test_skipped_runs_are_not_executions(self) -> None:
        test = self.classify_one(PASSED, SKIPPED, PASSED, SKIPPED, FAILED)
        self.assertEqual(test.classification, NEWLY_REGRESSED)
        self.assertEqual(test.outcomes, (PASSED, SKIPPED, PASSED, SKIPPED, FAILED))
        self.assertEqual(test.skips, 2)
        self.assertEqual(test.pass_rate, Fraction(2, 3))
        self.assertEqual(test.flip_rate, Fraction(1, 2))

    def test_skipped_only_tests_are_listed_separately(self) -> None:
        report = classify_runs(
            [{"s": CaseResult(SKIPPED, 0.0), "p": CaseResult(PASSED, 1.0)},
             {"s": CaseResult(SKIPPED, 0.0)}]
        )
        self.assertEqual([t.test_id for t in report.tests], ["p"])
        self.assertEqual(report.skipped_only, ("s",))

    def test_empty_inputs(self) -> None:
        report = classify_runs([])
        self.assertEqual((report.run_count, report.tests, report.skipped_only), (0, (), ()))
        report = analyze_junit_runs(["<testsuites/>", "<testsuite/>"])
        self.assertEqual(report.run_count, 2)
        self.assertEqual(report.tests, ())

    def test_duration_p95_nearest_rank(self) -> None:
        self.assertEqual(duration_p95([]), 0.0)
        self.assertEqual(duration_p95([4.0]), 4.0)
        self.assertEqual(duration_p95([float(n) for n in range(20, 0, -1)]), 19.0)
        self.assertEqual(duration_p95([float(n) for n in range(1, 22)]), 20.0)
        runs = [{"t": CaseResult(PASSED, d)} for d in (1.0, 9.0, 2.0)]
        runs.append({"t": CaseResult(SKIPPED, 100.0)})
        self.assertEqual(classify_runs(runs).tests[0].duration_p95, 9.0)

    def test_ranking_by_flip_rate_then_failures_then_id(self) -> None:
        runs = analyze_junit_runs(
            [
                junit(case("flaky"), case("regress"), case("broken", FAILED), case("ok"),
                      case("b_fail", FAILED)),
                junit(case("flaky", FAILED), case("regress"), case("broken", FAILED),
                      case("ok"), case("b_fail", FAILED)),
                junit(case("flaky"), case("regress", FAILED), case("broken", FAILED),
                      case("ok"), case("b_fail", FAILED)),
            ]
        )
        self.assertEqual(
            [(t.test_id, t.classification) for t in runs.tests],
            [
                ("pkg.T.flaky", FLAKY),
                ("pkg.T.regress", NEWLY_REGRESSED),
                ("pkg.T.b_fail", STABLE_FAIL),
                ("pkg.T.broken", STABLE_FAIL),
                ("pkg.T.ok", STABLE_PASS),
            ],
        )


class RenderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.runs = [
            junit(case("a|b"), case("z", SKIPPED), case("c", PASSED, "0.25")),
            junit(case("a|b", FAILED), case("z", SKIPPED), case("c", FAILED, "0.75")),
            junit(case("a|b"), case("z", SKIPPED)),
        ]

    def test_json_is_deterministic_and_sorted(self) -> None:
        report = analyze_junit_runs(self.runs)
        text = render_json(report)
        self.assertEqual(text, render_json(analyze_junit_runs(self.runs)))
        data = json.loads(text)
        self.assertEqual(list(data), sorted(data))
        self.assertEqual(data["run_count"], 3)
        self.assertEqual(
            data["summary"],
            {FLAKY: 1, NEWLY_REGRESSED: 1, STABLE_FAIL: 0, STABLE_PASS: 0},
        )
        self.assertEqual(data["skipped_only"], ["pkg.T.z"])
        self.assertEqual(
            data["tests"][0],
            {
                "classification": FLAKY,
                "duration_p95": 1.0,
                "failures": 1,
                "flip_rate": "1/1",
                "flips": 2,
                "outcomes": [PASSED, FAILED, PASSED],
                "pass_rate": "2/3",
                "passes": 2,
                "skips": 0,
                "test_id": "pkg.T.a|b",
            },
        )
        self.assertEqual(data["tests"][1]["test_id"], "pkg.T.c")
        self.assertEqual(data["tests"][1]["duration_p95"], 0.75)

    def test_markdown_table(self) -> None:
        markdown = render_markdown(analyze_junit_runs(self.runs))
        self.assertEqual(
            markdown,
            "# Test flakiness triage (3 runs)\n"
            "\n"
            "| Rank | Test | Classification | Pass rate | Failures | Flip rate | p95 (s) |\n"
            "| ---: | --- | --- | ---: | ---: | ---: | ---: |\n"
            "| 1 | pkg.T.a\\|b | flaky | 2/3 | 1 | 1/1 | 1.000 |\n"
            "| 2 | pkg.T.c | newly_regressed | 1/2 | 1 | 1/1 | 0.750 |\n"
            "\n"
            "Skipped in every run:\n"
            "\n"
            "- pkg.T.z\n",
        )

    def test_markdown_for_empty_report(self) -> None:
        markdown = render_markdown(classify_runs([]))
        self.assertIn("| - | _no executed tests_ | - | - | - | - | - |", markdown)
        self.assertNotIn("Skipped in every run", markdown)


if __name__ == "__main__":
    unittest.main()
