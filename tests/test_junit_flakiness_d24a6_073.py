import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d24a6_073 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    classify_runs,
    parse_junit_run,
    to_json,
    to_markdown,
)


def _report(cases: dict[str, str], time: str = "0.5") -> str:
    """Build a JUnit report from ``{name: status}``."""
    bodies = {PASSED: "", FAILED: "<failure message='x'/>", SKIPPED: "<skipped/>"}
    testcases = "".join(
        f'<testcase classname="pkg" name="{name}" time="{time}">{bodies[status]}</testcase>'
        for name, status in cases.items()
    )
    return f"<testsuites><testsuite name='s'>{testcases}</testsuite></testsuites>"


def _classify(*runs: dict[str, str]):
    return {r.identifier: r for r in classify_runs(parse_junit_run(_report(run)) for run in runs)}


class TestParseJunitRun(unittest.TestCase):
    def test_parses_statuses_and_durations(self) -> None:
        xml = (
            "<testsuites><testsuite>"
            '<testcase classname="a" name="ok" time="1.25"/>'
            '<testcase classname="a" name="bad"><error/></testcase>'
            '<testcase classname="a" name="skip"><skipped/></testcase>'
            "</testsuite></testsuites>"
        )
        results = {r.identifier: r for r in parse_junit_run(xml)}
        self.assertEqual(results["a.ok"].status, PASSED)
        self.assertEqual(results["a.ok"].duration, 1.25)
        self.assertEqual(results["a.bad"].status, FAILED)
        self.assertEqual(results["a.bad"].duration, 0.0)
        self.assertEqual(results["a.skip"].status, SKIPPED)

    def test_empty_suites_and_input(self) -> None:
        self.assertEqual(parse_junit_run(""), ())
        self.assertEqual(parse_junit_run("<testsuites/>"), ())
        self.assertEqual(parse_junit_run("<testsuite name='empty' tests='0'></testsuite>"), ())
        self.assertEqual(classify_runs([parse_junit_run("<testsuites/>")]), ())

    def test_duplicate_case_keeps_most_severe_outcome(self) -> None:
        xml = (
            "<testsuite>"
            '<testcase classname="a" name="t" time="1"/>'
            '<testcase classname="a" name="t" time="2"><failure/></testcase>'
            "</testsuite>"
        )
        (result,) = parse_junit_run(xml)
        self.assertEqual((result.status, result.duration), (FAILED, 2.0))

    def test_rejects_doctype_and_entity_declarations(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE t [<!ENTITY x "boom">]><testsuite>&x;</testsuite>',
            '<!doctype testsuite SYSTEM "file:///etc/passwd"><testsuite/>',
            '<testsuite><!ENTITY x "y"></testsuite>',
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaisesRegex(ValueError, "DOCTYPE or ENTITY"):
                    parse_junit_run(payload)

    def test_rejects_malformed_xml_and_bad_time(self) -> None:
        with self.assertRaisesRegex(ValueError, "malformed"):
            parse_junit_run("<testsuite>")
        with self.assertRaisesRegex(ValueError, "invalid time"):
            parse_junit_run('<testsuite><testcase name="t" time="soon"/></testsuite>')
        with self.assertRaises(TypeError):
            parse_junit_run(b"<testsuite/>")  # type: ignore[arg-type]


class TestClassifyRuns(unittest.TestCase):
    def test_multi_run_transitions(self) -> None:
        records = _classify(
            {"green": PASSED, "red": FAILED, "regress": PASSED, "flip": PASSED, "fixed": FAILED},
            {"green": PASSED, "red": FAILED, "regress": PASSED, "flip": FAILED, "fixed": FAILED},
            {"green": PASSED, "red": FAILED, "regress": FAILED, "flip": PASSED, "fixed": PASSED},
            {"green": PASSED, "red": FAILED, "regress": FAILED, "flip": FAILED, "fixed": PASSED},
        )
        self.assertEqual(records["pkg.green"].classification, STABLE_PASS)
        self.assertEqual(records["pkg.red"].classification, STABLE_FAIL)
        self.assertEqual(records["pkg.regress"].classification, NEWLY_REGRESSED)
        self.assertEqual(records["pkg.flip"].classification, FLAKY)
        self.assertEqual(records["pkg.fixed"].classification, FLAKY)
        self.assertEqual(records["pkg.flip"].transitions, 3)
        self.assertEqual(records["pkg.regress"].transitions, 1)
        self.assertEqual(records["pkg.regress"].pass_rate, Fraction(1, 2))
        self.assertEqual(records["pkg.flip"].outcomes, (PASSED, FAILED, PASSED, FAILED))

    def test_skipped_runs_are_ignored(self) -> None:
        records = _classify(
            {"t": PASSED, "never": SKIPPED},
            {"t": SKIPPED, "never": SKIPPED},
            {"t": FAILED, "never": SKIPPED},
            {"t": SKIPPED},
        )
        self.assertNotIn("pkg.never", records)
        record = records["pkg.t"]
        self.assertEqual(record.classification, NEWLY_REGRESSED)
        self.assertEqual((record.passes, record.failures, record.skips), (1, 1, 2))
        self.assertEqual(record.pass_rate, Fraction(1, 2))

    def test_pass_rate_is_exact_and_p95_nearest_rank(self) -> None:
        runs = [
            parse_junit_run(_report({"t": PASSED if i % 3 else FAILED}, time=str(i)))
            for i in range(1, 21)
        ]
        (record,) = classify_runs(runs)
        self.assertEqual(record.pass_rate, Fraction(14, 20))
        self.assertEqual(record.duration_p95, 19.0)

    def test_ranking_by_transitions_then_failures_then_name(self) -> None:
        records = classify_runs(
            parse_junit_run(_report(run))
            for run in (
                {"b": FAILED, "a": FAILED, "c": PASSED, "d": PASSED, "e": PASSED},
                {"b": FAILED, "a": FAILED, "c": FAILED, "d": PASSED, "e": FAILED},
                {"b": FAILED, "a": FAILED, "c": PASSED, "d": PASSED, "e": FAILED},
            )
        )
        self.assertEqual(
            [r.identifier for r in records], ["pkg.c", "pkg.e", "pkg.a", "pkg.b", "pkg.d"]
        )


class TestRendering(unittest.TestCase):
    def setUp(self) -> None:
        self.records = classify_runs(
            parse_junit_run(_report(run))
            for run in ({"x|y": PASSED, "z": PASSED}, {"x|y": FAILED, "z": PASSED})
        )

    def test_json_is_deterministic_and_sorted(self) -> None:
        rendered = to_json(self.records)
        self.assertEqual(rendered, to_json(self.records))
        payload = json.loads(rendered)
        first = payload["tests"][0]
        self.assertEqual(list(first), sorted(first))
        self.assertEqual(first["identifier"], "pkg.x|y")
        self.assertEqual(first["classification"], NEWLY_REGRESSED)
        self.assertEqual(first["pass_rate"], "1/2")
        self.assertEqual(first["rank"], 1)
        self.assertEqual(payload["tests"][1]["pass_rate"], "1/1")

    def test_markdown_table(self) -> None:
        lines = to_markdown(self.records).splitlines()
        self.assertTrue(lines[0].startswith("| Rank | Test | Classification"))
        self.assertEqual(
            lines[2], "| 1 | pkg.x\\|y | newly_regressed | 1/2 (50.00%) | 1 | 1 | 0.500 |"
        )
        self.assertEqual(
            lines[3], "| 2 | pkg.z | stable_pass | 2/2 (100.00%) | 0 | 0 | 0.500 |"
        )
        self.assertEqual(len(lines), 4)


if __name__ == "__main__":
    unittest.main()
