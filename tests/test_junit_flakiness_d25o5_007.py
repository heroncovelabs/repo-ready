import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d25o5_007 import (
    ABSENT,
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
    parse_junit_run,
    render_json,
    render_markdown,
)


def run_xml(*cases: str) -> str:
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<testsuites><testsuite name="suite">' + "".join(cases) + "</testsuite></testsuites>"
    )


def case(name: str, status: str = PASSED, time: str = "0.1") -> str:
    body = {PASSED: "", FAILED: "<failure message='boom'/>", SKIPPED: "<skipped/>"}[status]
    return f'<testcase classname="pkg.Mod" name="{name}" time="{time}">{body}</testcase>'


def results(*statuses: str, identifier: str = "t") -> list[list[CaseResult]]:
    return [
        [] if status == ABSENT else [CaseResult(identifier, status, 1.0)]
        for status in statuses
    ]


class TestParseJunitRun(unittest.TestCase):
    def test_statuses_and_durations(self) -> None:
        parsed = parse_junit_run(
            run_xml(
                case("ok", PASSED, "0.5"),
                case("bad", FAILED, "1.25"),
                case("skip", SKIPPED, ""),
                '<testcase classname="pkg.Mod" name="err"><error/></testcase>',
            )
        )
        self.assertEqual(
            parsed,
            (
                CaseResult("pkg.Mod.ok", PASSED, 0.5),
                CaseResult("pkg.Mod.bad", FAILED, 1.25),
                CaseResult("pkg.Mod.skip", SKIPPED, 0.0),
                CaseResult("pkg.Mod.err", FAILED, 0.0),
            ),
        )

    def test_single_testsuite_root_and_namespaces(self) -> None:
        parsed = parse_junit_run(
            '<testsuite xmlns="urn:x"><testcase name="a"><skipped/></testcase></testsuite>'
        )
        self.assertEqual(parsed, (CaseResult("a", SKIPPED, 0.0),))

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_run("<testsuites/>"), ())
        self.assertEqual(parse_junit_run('<testsuite name="s" tests="0"></testsuite>'), ())
        self.assertEqual(analyze_junit_runs(["<testsuites/>", "<testsuites/>"]), ())

    def test_rejects_internal_entity(self) -> None:
        payload = (
            '<?xml version="1.0"?>'
            '<!DOCTYPE testsuites [<!ENTITY boom "x">]>'
            "<testsuites><testsuite><testcase name='&boom;'/></testsuite></testsuites>"
        )
        with self.assertRaisesRegex(ValueError, "DOCTYPE or ENTITY"):
            parse_junit_run(payload)

    def test_rejects_external_entity_and_billion_laughs(self) -> None:
        external = (
            '<!DOCTYPE t [<!ENTITY xxe SYSTEM "file:///etc/passwd">]>'
            "<testsuites>&xxe;</testsuites>"
        )
        laughs = (
            '<!doctype lolz [<!entity lol "lol"><!entity lol2 "&lol;&lol;">]>'
            "<testsuites>&lol2;</testsuites>"
        )
        for payload in (external, laughs):
            with self.subTest(payload=payload):
                with self.assertRaises(ValueError) as ctx:
                    parse_junit_run(payload)
                self.assertNotIn("passwd", str(ctx.exception))

    def test_rejects_undefined_entity_reference(self) -> None:
        with self.assertRaisesRegex(ValueError, "malformed"):
            parse_junit_run("<testsuites><testcase name='&undefined;'/></testsuites>")

    def test_rejects_malformed_and_foreign_documents(self) -> None:
        for payload in ("", "<testsuites>", "<html/>"):
            with self.subTest(payload=payload):
                with self.assertRaises(ValueError):
                    parse_junit_run(payload)

    def test_rejects_invalid_time(self) -> None:
        for time in ("abc", "-1", "nan", "inf"):
            with self.subTest(time=time):
                with self.assertRaisesRegex(ValueError, "time"):
                    parse_junit_run(run_xml(case("a", PASSED, time)))

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            parse_junit_run(b"<testsuites/>")  # type: ignore[arg-type]


class TestClassifyRuns(unittest.TestCase):
    def classify(self, *statuses: str):
        (result,) = classify_runs(results(*statuses))
        return result

    def test_multi_run_transitions(self) -> None:
        cases = {
            (PASSED, PASSED, PASSED): (STABLE_PASS, 0),
            (FAILED, FAILED): (STABLE_FAIL, 0),
            (PASSED, PASSED, FAILED): (NEWLY_REGRESSED, 1),
            (PASSED, FAILED, FAILED): (NEWLY_REGRESSED, 1),
            (FAILED, PASSED): (FLAKY, 1),
            (PASSED, FAILED, PASSED): (FLAKY, 2),
            (FAILED, PASSED, FAILED): (FLAKY, 2),
        }
        for statuses, (classification, flips) in cases.items():
            with self.subTest(statuses=statuses):
                result = self.classify(*statuses)
                self.assertEqual(result.classification, classification)
                self.assertEqual(result.flips, flips)
                self.assertEqual(result.history, statuses)

    def test_exact_pass_rate(self) -> None:
        result = self.classify(PASSED, FAILED, PASSED)
        self.assertEqual(result.pass_rate, Fraction(2, 3))
        self.assertEqual((result.passed, result.failed, result.executed), (2, 1, 3))

    def test_skipped_and_absent_runs_are_ignored(self) -> None:
        result = self.classify(PASSED, SKIPPED, ABSENT, FAILED, SKIPPED)
        self.assertEqual(result.classification, NEWLY_REGRESSED)
        self.assertEqual(result.pass_rate, Fraction(1, 2))
        self.assertEqual(result.skipped, 2)
        self.assertEqual(result.history, (PASSED, SKIPPED, ABSENT, FAILED, SKIPPED))

    def test_skips_between_passes_stay_stable(self) -> None:
        self.assertEqual(self.classify(PASSED, SKIPPED, PASSED).classification, STABLE_PASS)

    def test_never_executed_tests_are_omitted(self) -> None:
        self.assertEqual(classify_runs(results(SKIPPED, ABSENT, SKIPPED)), ())
        self.assertEqual(classify_runs([]), ())

    def test_duplicate_cases_in_one_run_fail_closed(self) -> None:
        runs = [[CaseResult("t", PASSED, 1.0), CaseResult("t", FAILED, 3.0)]]
        (result,) = classify_runs(runs)
        self.assertEqual(result.history, (FAILED,))
        self.assertEqual(result.duration_p95, 3.0)

    def test_duration_p95_nearest_rank(self) -> None:
        runs = [[CaseResult("t", PASSED, float(seconds))] for seconds in range(20, 0, -1)]
        (result,) = classify_runs(runs)
        self.assertEqual(result.duration_p95, 19.0)
        skipped_slow = [[CaseResult("t", PASSED, 1.0)], [CaseResult("t", SKIPPED, 99.0)]]
        self.assertEqual(classify_runs(skipped_slow)[0].duration_p95, 1.0)

    def test_ranked_by_flips_then_failures_then_name(self) -> None:
        runs = [
            [CaseResult(name, status, 0.0) for name, status in run]
            for run in (
                [("b", PASSED), ("a", PASSED), ("flaky", PASSED), ("broken", FAILED)],
                [("b", FAILED), ("a", FAILED), ("flaky", FAILED), ("broken", FAILED)],
                [("b", FAILED), ("a", PASSED), ("flaky", PASSED), ("broken", FAILED)],
            )
        ]
        ranked = [result.identifier for result in classify_runs(runs)]
        self.assertEqual(ranked, ["a", "flaky", "b", "broken"])


class TestRendering(unittest.TestCase):
    def setUp(self) -> None:
        self.results = analyze_junit_runs(
            [
                run_xml(case("x|y", PASSED, "2"), case("steady", PASSED, "1")),
                run_xml(case("x|y", FAILED, "4"), case("steady", SKIPPED)),
                run_xml(case("x|y", PASSED, "3"), case("steady", PASSED, "1.5")),
            ]
        )

    def test_json_is_deterministic_and_ranked(self) -> None:
        rendered = render_json(self.results)
        self.assertEqual(rendered, render_json(reversed(self.results)))
        data = json.loads(rendered)
        self.assertEqual(
            data["tests"][0],
            {
                "classification": FLAKY,
                "duration_p95": 4.0,
                "executed": 3,
                "failed": 1,
                "flips": 2,
                "history": "PFP",
                "pass_rate": "2/3",
                "passed": 2,
                "rank": 1,
                "skipped": 0,
                "test": "pkg.Mod.x|y",
            },
        )
        self.assertEqual(data["tests"][1]["history"], "PSP")
        self.assertEqual(data["tests"][1]["classification"], STABLE_PASS)
        self.assertEqual(rendered, json.dumps(data, indent=2, sort_keys=True) + "\n")

    def test_markdown_table(self) -> None:
        self.assertEqual(
            render_markdown(self.results),
            "| Rank | Test | Classification | Pass rate | Failures | Flips | Skipped "
            "| p95 (s) | History |\n"
            "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |\n"
            "| 1 | pkg.Mod.x\\|y | flaky | 66.7% (2/3) | 1 | 2 | 0 | 4.000 | `PFP` |\n"
            "| 2 | pkg.Mod.steady | stable_pass | 100.0% (2/2) | 0 | 0 | 1 | 1.500 | `PSP` |\n",
        )

    def test_empty_report(self) -> None:
        self.assertEqual(json.loads(render_json(())), {"tests": []})
        self.assertEqual(len(render_markdown(()).splitlines()), 2)


if __name__ == "__main__":
    unittest.main()
