import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d26o8a_067 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    CaseResult,
    JUnitXMLError,
    aggregate_runs,
    parse_junit_xml,
    to_json,
    to_markdown,
)


def report(*cases: str) -> str:
    body = "".join(cases)
    return f'<testsuites><testsuite name="unit">{body}</testsuite></testsuites>'


def case(name: str, outcome: str = PASSED, time: str = "0.1") -> str:
    child = {PASSED: "", FAILED: '<failure message="boom"/>', SKIPPED: "<skipped/>"}[outcome]
    return f'<testcase classname="pkg.mod" name="{name}" time="{time}">{child}</testcase>'


def summaries_for(*runs: str):
    return {s.test_id: s for s in aggregate_runs([parse_junit_xml(r) for r in runs])}


class TestParsing(unittest.TestCase):
    def test_outcomes_and_ids(self) -> None:
        xml = report(
            case("ok", time="1.5"),
            case("bad", FAILED),
            case("skip", SKIPPED),
            '<testcase name="err"><error type="E"/></testcase>',
        )
        self.assertEqual(
            parse_junit_xml(xml),
            [
                CaseResult("pkg.mod::ok", PASSED, 1.5),
                CaseResult("pkg.mod::bad", FAILED, 0.1),
                CaseResult("pkg.mod::skip", SKIPPED, 0.1),
                CaseResult("err", FAILED, 0.0),
            ],
        )

    def test_bare_testsuite_root_and_bytes(self) -> None:
        xml = f'<testsuite name="s">{case("ok")}</testsuite>'.encode()
        self.assertEqual(parse_junit_xml(xml), [CaseResult("pkg.mod::ok", PASSED, 0.1)])

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), [])
        self.assertEqual(parse_junit_xml('<testsuite name="s" tests="0"></testsuite>'), [])
        self.assertEqual(aggregate_runs([]), [])
        self.assertEqual(aggregate_runs([[], []]), [])

    def test_rejects_entity_payloads(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE lolz [<!ENTITY lol "lol">]>'
            "<testsuites>&lol;</testsuites>",
            '<!doctype testsuites SYSTEM "file:///etc/passwd"><testsuites/>',
            '<!ENTITY x "y"><testsuites/>',
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaises(JUnitXMLError):
                    parse_junit_xml(payload)
                with self.assertRaises(JUnitXMLError):
                    parse_junit_xml(payload.encode())

    def test_rejects_malformed_and_foreign_documents(self) -> None:
        for document in ["<testsuites>", "<html/>", b"\xff\xfe<testsuites/>"]:
            with self.subTest(document=document):
                with self.assertRaises(JUnitXMLError):
                    parse_junit_xml(document)

    def test_rejects_invalid_time(self) -> None:
        with self.assertRaises(JUnitXMLError):
            parse_junit_xml(report(case("ok", time="fast")))


class TestClassification(unittest.TestCase):
    def test_multi_run_transitions(self) -> None:
        runs = [
            report(case("steady"), case("broken", FAILED), case("regress"), case("flip")),
            report(case("steady"), case("broken", FAILED), case("regress"), case("flip", FAILED)),
            report(case("steady"), case("broken", FAILED), case("regress", FAILED), case("flip")),
            report(case("steady"), case("broken", FAILED), case("regress", FAILED), case("flip")),
        ]
        result = summaries_for(*runs)
        self.assertEqual(result["pkg.mod::steady"].classification, STABLE_PASS)
        self.assertEqual(result["pkg.mod::broken"].classification, STABLE_FAIL)
        self.assertEqual(result["pkg.mod::regress"].classification, NEWLY_REGRESSED)
        self.assertEqual(result["pkg.mod::flip"].classification, FLAKY)
        self.assertEqual(result["pkg.mod::flip"].flips, 2)
        self.assertEqual(result["pkg.mod::regress"].pass_rate, Fraction(1, 2))
        self.assertEqual(result["pkg.mod::flip"].pass_rate, Fraction(3, 4))

    def test_recovery_after_failure_is_flaky(self) -> None:
        result = summaries_for(report(case("t", FAILED)), report(case("t")))
        self.assertEqual(result["pkg.mod::t"].classification, FLAKY)

    def test_skipped_runs_are_ignored(self) -> None:
        result = summaries_for(
            report(case("t"), case("never", SKIPPED)),
            report(case("t", SKIPPED, time="9.0"), case("never", SKIPPED)),
            report(case("t")),
        )
        self.assertNotIn("pkg.mod::never", result)
        summary = result["pkg.mod::t"]
        self.assertEqual(summary.classification, STABLE_PASS)
        self.assertEqual((summary.passed, summary.skipped, summary.executed), (2, 1, 2))
        self.assertEqual(summary.pass_rate, Fraction(1))
        self.assertEqual(summary.duration_p95_s, 0.1)

    def test_skip_between_pass_and_fail_still_regresses(self) -> None:
        result = summaries_for(
            report(case("t")), report(case("t", SKIPPED)), report(case("t", FAILED))
        )
        self.assertEqual(result["pkg.mod::t"].classification, NEWLY_REGRESSED)

    def test_rerun_failure_within_run_wins(self) -> None:
        run = report(case("t", FAILED), case("t"))
        result = summaries_for(run)
        self.assertEqual(result["pkg.mod::t"].classification, STABLE_FAIL)

    def test_duration_p95_nearest_rank(self) -> None:
        runs = [report(case("t", time=str(i))) for i in range(1, 21)]
        self.assertEqual(summaries_for(*runs)["pkg.mod::t"].duration_p95_s, 19.0)
        runs = [report(case("t", time=t)) for t in ("3", "1", "2")]
        self.assertEqual(summaries_for(*runs)["pkg.mod::t"].duration_p95_s, 3.0)


class TestReports(unittest.TestCase):
    def setUp(self) -> None:
        stable = (case("b_stable"), case("a_fail", FAILED))
        runs = [
            report(*stable, case("z_flaky"), case("y_flaky")),
            report(*stable, case("z_flaky", FAILED), case("y_flaky", FAILED)),
            report(*stable, case("z_flaky"), case("y_flaky", FAILED)),
        ]
        self.summaries = aggregate_runs([parse_junit_xml(r) for r in runs])

    def test_ranking_by_flips_then_failures_then_id(self) -> None:
        self.assertEqual(
            [s.test_id for s in self.summaries],
            ["pkg.mod::z_flaky", "pkg.mod::y_flaky", "pkg.mod::a_fail", "pkg.mod::b_stable"],
        )

    def test_json_is_sorted_and_deterministic(self) -> None:
        text = to_json(self.summaries)
        self.assertEqual(text, to_json(list(self.summaries)))
        data = json.loads(text)
        self.assertEqual(list(data[0]), sorted(data[0]))
        self.assertEqual(
            data[0],
            {
                "classification": FLAKY,
                "duration_p95_s": 0.1,
                "executed": 3,
                "failed": 1,
                "flips": 2,
                "pass_rate": 0.6667,
                "passed": 2,
                "skipped": 0,
                "test_id": "pkg.mod::z_flaky",
            },
        )

    def test_markdown_table(self) -> None:
        lines = to_markdown(self.summaries).splitlines()
        self.assertEqual(
            lines[0], "| Rank | Test | Classification | Pass rate | Failures | Flips | p95 (s) |"
        )
        self.assertEqual(len(lines), 2 + len(self.summaries))
        self.assertEqual(
            lines[2], "| 1 | `pkg.mod::z_flaky` | flaky | 2/3 (66.7%) | 1 | 2 | 0.100 |"
        )
        self.assertEqual(
            lines[5], "| 4 | `pkg.mod::b_stable` | stable_pass | 3/3 (100.0%) | 0 | 0 | 0.100 |"
        )

    def test_markdown_escapes_pipes(self) -> None:
        summaries = aggregate_runs([parse_junit_xml(report(case("a|b")))])
        self.assertIn("`pkg.mod::a\\|b`", to_markdown(summaries))


if __name__ == "__main__":
    unittest.main()
