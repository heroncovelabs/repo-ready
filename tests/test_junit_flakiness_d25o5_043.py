import json
import unittest

from repo_ready.junit_flakiness_d25o5_043 import (
    FLAKY,
    NEWLY_REGRESSED,
    STABLE_FAIL,
    STABLE_PASS,
    TestRunRecord,
    aggregate_runs,
    duration_p95,
    records_from_junit_xml,
    to_json,
    to_markdown,
)
from repo_ready.junit_parser import FAILED, PASSED, SKIPPED

P, F, S = PASSED, FAILED, SKIPPED


def rec(identifier: str, status: str, duration: float | None = None) -> TestRunRecord:
    return TestRunRecord(identifier, status, duration)


def run_of(statuses: dict[str, str]) -> list[TestRunRecord]:
    return [rec(name, status) for name, status in statuses.items()]


def classify(*outcomes: str) -> str:
    report = aggregate_runs([run_of({"t": o}) for o in outcomes])
    return report.tests[0].classification


class TestTransitions(unittest.TestCase):
    def test_always_passing_is_stable_pass(self) -> None:
        self.assertEqual(classify(P, P, P), STABLE_PASS)

    def test_always_failing_is_stable_fail(self) -> None:
        self.assertEqual(classify(F, F), STABLE_FAIL)

    def test_single_failing_run_is_stable_fail(self) -> None:
        self.assertEqual(classify(F), STABLE_FAIL)

    def test_pass_then_fail_is_newly_regressed(self) -> None:
        self.assertEqual(classify(P, P, F), NEWLY_REGRESSED)

    def test_fail_then_pass_is_flaky(self) -> None:
        self.assertEqual(classify(F, P), FLAKY)

    def test_pass_fail_pass_is_flaky(self) -> None:
        self.assertEqual(classify(P, F, P), FLAKY)

    def test_fail_then_pass_then_fail_is_flaky(self) -> None:
        self.assertEqual(classify(F, P, F), FLAKY)

    def test_skipped_runs_do_not_change_classification(self) -> None:
        self.assertEqual(classify(P, S, P), STABLE_PASS)
        self.assertEqual(classify(P, S, F), NEWLY_REGRESSED)
        self.assertEqual(classify(F, S, P), FLAKY)

    def test_skipped_only_test_is_not_classified(self) -> None:
        report = aggregate_runs([run_of({"s": S}), run_of({"s": S})])
        self.assertEqual(report.tests, ())
        self.assertEqual(report.skipped_only, ("s",))


class TestAggregation(unittest.TestCase):
    def test_exact_counts_pass_rate_and_failure_count(self) -> None:
        report = aggregate_runs(
            [
                run_of({"a": P, "b": F}),
                run_of({"a": F, "b": F}),
                run_of({"a": P, "b": S}),
                run_of({"a": P}),
            ]
        )
        self.assertEqual(report.run_count, 4)
        a, b = report.tests
        self.assertEqual(a.identifier, "a")
        self.assertEqual(
            (a.runs, a.passed, a.failed, a.skipped, a.failure_count),
            (4, 3, 1, 0, 1),
        )
        self.assertEqual(a.pass_rate, 0.75)
        self.assertEqual(a.classification, FLAKY)
        self.assertEqual(
            (b.runs, b.passed, b.failed, b.skipped, b.failure_count),
            (3, 0, 2, 1, 2),
        )
        self.assertEqual(b.pass_rate, 0.0)
        self.assertEqual(b.classification, STABLE_FAIL)

    def test_pass_rate_excludes_skipped(self) -> None:
        report = aggregate_runs([run_of({"a": P}), run_of({"a": S}), run_of({"a": F})])
        self.assertEqual(report.tests[0].pass_rate, 0.5)

    def test_pass_rate_is_rounded_to_six_places(self) -> None:
        runs = [run_of({"a": P if i else F}) for i in range(3)]
        self.assertEqual(aggregate_runs(runs).tests[0].pass_rate, 0.666667)

    def test_empty_input_gives_empty_report(self) -> None:
        report = aggregate_runs([])
        self.assertEqual((report.run_count, report.tests, report.skipped_only), (0, (), ()))

    def test_empty_runs_count_as_runs(self) -> None:
        report = aggregate_runs([[], run_of({"a": P}), []])
        self.assertEqual(report.run_count, 3)
        self.assertEqual(report.tests[0].runs, 1)

    def test_tests_are_sorted_by_identifier(self) -> None:
        report = aggregate_runs([run_of({"z": P, "a": P, "m": P})])
        self.assertEqual([t.identifier for t in report.tests], ["a", "m", "z"])

    def test_duplicate_test_in_one_run_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            aggregate_runs([[rec("a", P), rec("a", F)]])

    def test_malformed_records_are_rejected(self) -> None:
        bad_inputs = [
            [rec("", P)],
            [rec("   ", P)],
            [rec("a", "weird")],
            [rec("a", P, -1.0)],
            [rec("a", P, float("nan"))],
            [rec("a", P, float("inf"))],
            [rec("a", P, True)],  # type: ignore[arg-type]
            [("a", P)],  # type: ignore[list-item]
        ]
        for run in bad_inputs:
            with self.subTest(run=run), self.assertRaises(ValueError):
                aggregate_runs([run])


class TestDurations(unittest.TestCase):
    def test_p95_nearest_rank(self) -> None:
        values = [float(v) for v in range(1, 21)]  # 1..20
        self.assertEqual(duration_p95(values), 19.0)
        self.assertEqual(duration_p95([5.0]), 5.0)
        self.assertEqual(duration_p95([3.0, 1.0, 2.0]), 3.0)
        self.assertIsNone(duration_p95([]))

    def test_p95_in_report_ignores_missing_durations(self) -> None:
        report = aggregate_runs(
            [
                [rec("a", P, 0.1)],
                [rec("a", F, 0.3)],
                [rec("a", P, None)],
            ]
        )
        self.assertEqual(report.tests[0].duration_p95, 0.3)

    def test_no_durations_gives_none(self) -> None:
        report = aggregate_runs([run_of({"a": P})])
        self.assertIsNone(report.tests[0].duration_p95)


class TestJunitRecords(unittest.TestCase):
    XML = """\
        <testsuite>
          <testcase classname="C" name="ok" time="0.5"/>
          <testcase classname="C" name="bad" time="2"><failure/></testcase>
          <testcase classname="C" name="skip"><skipped/></testcase>
        </testsuite>
        """

    def test_records_carry_status_and_time(self) -> None:
        records = records_from_junit_xml(self.XML)
        self.assertEqual(
            records,
            [
                TestRunRecord("C.ok", P, 0.5),
                TestRunRecord("C.bad", F, 2.0),
                TestRunRecord("C.skip", S, None),
            ],
        )

    def test_entity_payload_is_rejected(self) -> None:
        xml = '<!DOCTYPE t [<!ENTITY e "x">]><testsuite><testcase name="&e;"/></testsuite>'
        with self.assertRaisesRegex(ValueError, "DOCTYPE"):
            records_from_junit_xml(xml)

    def test_empty_suite_gives_no_records(self) -> None:
        self.assertEqual(records_from_junit_xml("<testsuites/>"), [])
        self.assertEqual(records_from_junit_xml("   "), [])

    def test_malformed_time_becomes_none(self) -> None:
        xml = '<testsuite><testcase name="a" time="soon"/></testsuite>'
        self.assertIsNone(records_from_junit_xml(xml)[0].duration)


class TestRendering(unittest.TestCase):
    def setUp(self) -> None:
        self.report = aggregate_runs(
            [
                run_of({"stable": P, "flip": F, "reg": P, "dead": S}),
                run_of({"stable": P, "flip": P, "reg": F, "dead": S}),
                run_of({"stable": P, "flip": F, "reg": F, "dead": S}),
            ]
        )

    def test_json_is_sorted_and_parseable(self) -> None:
        text = to_json(self.report)
        data = json.loads(text)
        self.assertEqual(data["run_count"], 3)
        self.assertEqual(data["skipped_only"], ["dead"])
        self.assertEqual(
            [t["identifier"] for t in data["tests"]], ["flip", "reg", "stable"]
        )
        self.assertEqual(data["tests"][0]["classification"], FLAKY)
        self.assertEqual(data["tests"][1]["classification"], NEWLY_REGRESSED)
        self.assertEqual(text, to_json(self.report))

    def test_markdown_ranks_by_flakiness_then_failures(self) -> None:
        lines = to_markdown(self.report).splitlines()
        rows = [line for line in lines if line.startswith("| ") and line[2:3].isdigit()]
        self.assertEqual(rows[0].split("|")[1].strip(), "1")
        self.assertEqual(len(rows), 3)
        self.assertIn("flip", rows[0])
        self.assertIn("reg", rows[1])
        self.assertIn("stable", rows[2])
        self.assertIn("Skipped in every run", to_markdown(self.report))

    def test_markdown_empty_report(self) -> None:
        text = to_markdown(aggregate_runs([]))
        self.assertIn("(0 runs)", text)
        self.assertNotIn("| 1 |", text)


if __name__ == "__main__":
    unittest.main()
