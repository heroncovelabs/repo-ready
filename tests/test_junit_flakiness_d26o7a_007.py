import dataclasses
import json
import unittest

from repo_ready.junit_flakiness_d26o7a_007 import (
    FLAKY,
    NEWLY_REGRESSED,
    SKIPPED_ONLY,
    STABLE_FAIL,
    STABLE_PASS,
    RunInput,
    TestFlakiness,
    aggregate_runs,
    flakiness_score,
    nearest_rank_p95,
    report_to_json,
    report_to_markdown,
    triage_ranking,
)


def suite(*cases: str) -> str:
    return "<testsuites><testsuite name='s'>" + "".join(cases) + "</testsuite></testsuites>"


def passed(name: str, time: str | None = None) -> str:
    attr = f" time='{time}'" if time is not None else ""
    return f"<testcase classname='pkg' name='{name}'{attr}/>"


def failed(name: str) -> str:
    return f"<testcase classname='pkg' name='{name}'><failure/></testcase>"


def skipped(name: str) -> str:
    return f"<testcase classname='pkg' name='{name}'><skipped/></testcase>"


def run(label: str, *cases: str) -> RunInput:
    return RunInput(label, suite(*cases))


# Run history used by most tests (oldest first):
#   pkg.a : pass, pass, fail      -> newly_regressed, rate 2/3
#   pkg.b : fail, pass, fail      -> flaky, rate 1/3
#   pkg.c : skip, skip, skip      -> skipped, rate None
#   pkg.d : pass, pass, pass      -> stable_pass, rate 1.0
#   pkg.e : fail, fail, fail      -> stable_fail, rate 0.0
def sample_runs() -> list[RunInput]:
    return [
        run(
            "r1",
            passed("a", "0.1"),
            failed("b"),
            skipped("c"),
            passed("d"),
            failed("e"),
        ),
        run(
            "r2",
            passed("a", "0.2"),
            passed("b"),
            skipped("c"),
            passed("d"),
            failed("e"),
        ),
        run(
            "r3",
            failed("a"),
            failed("b"),
            skipped("c"),
            passed("d"),
            failed("e"),
        ),
    ]


def by_id(report, identifier: str) -> TestFlakiness:
    matches = [t for t in report.tests if t.identifier == identifier]
    assert len(matches) == 1, identifier
    return matches[0]


class TestNearestRankP95(unittest.TestCase):
    def test_empty_is_none(self) -> None:
        self.assertIsNone(nearest_rank_p95([]))

    def test_single_value(self) -> None:
        self.assertEqual(nearest_rank_p95([0.5]), 0.5)

    def test_rank_is_ceiling_of_95_percent(self) -> None:
        # n=3 -> ceil(2.85)=3 -> largest value.
        self.assertEqual(nearest_rank_p95([0.3, 0.1, 0.2]), 0.3)
        # n=20 -> ceil(19)=19 -> 19th smallest.
        self.assertEqual(nearest_rank_p95([float(i) for i in range(20, 0, -1)]), 19.0)
        # n=21 -> ceil(19.95)=20 -> 20th smallest.
        self.assertEqual(nearest_rank_p95([float(i) for i in range(1, 22)]), 20.0)


class TestFlakinessScore(unittest.TestCase):
    def make(self, passed_count: int, failed_count: int) -> TestFlakiness:
        return TestFlakiness("x", FLAKY, passed_count + failed_count,
                             passed_count, failed_count, 0, None, None, ())

    def test_even_split_is_one(self) -> None:
        self.assertEqual(flakiness_score(self.make(2, 2)), 1.0)

    def test_one_of_three_is_two_thirds(self) -> None:
        self.assertEqual(flakiness_score(self.make(1, 2)), 0.6667)

    def test_never_flipped_is_zero(self) -> None:
        self.assertEqual(flakiness_score(self.make(3, 0)), 0.0)
        self.assertEqual(flakiness_score(self.make(0, 4)), 0.0)
        self.assertEqual(flakiness_score(self.make(0, 0)), 0.0)


class TestAggregateTransitions(unittest.TestCase):
    def setUp(self) -> None:
        self.report = aggregate_runs(sample_runs())

    def test_run_labels_and_sorted_tests(self) -> None:
        self.assertEqual(self.report.run_labels, ("r1", "r2", "r3"))
        self.assertEqual(
            [t.identifier for t in self.report.tests],
            ["pkg.a", "pkg.b", "pkg.c", "pkg.d", "pkg.e"],
        )

    def test_newly_regressed(self) -> None:
        test = by_id(self.report, "pkg.a")
        self.assertEqual(test.classification, NEWLY_REGRESSED)
        self.assertEqual((test.runs_observed, test.passed, test.failed, test.skipped),
                         (3, 2, 1, 0))
        self.assertEqual(test.pass_rate, 0.6667)

    def test_flaky(self) -> None:
        test = by_id(self.report, "pkg.b")
        self.assertEqual(test.classification, FLAKY)
        self.assertEqual((test.passed, test.failed), (1, 2))
        self.assertEqual(test.pass_rate, 0.3333)

    def test_skipped_only_has_no_rate(self) -> None:
        test = by_id(self.report, "pkg.c")
        self.assertEqual(test.classification, SKIPPED_ONLY)
        self.assertEqual((test.passed, test.failed, test.skipped), (0, 0, 3))
        self.assertIsNone(test.pass_rate)

    def test_stable_pass(self) -> None:
        test = by_id(self.report, "pkg.d")
        self.assertEqual(test.classification, STABLE_PASS)
        self.assertEqual(test.pass_rate, 1.0)

    def test_stable_fail(self) -> None:
        test = by_id(self.report, "pkg.e")
        self.assertEqual(test.classification, STABLE_FAIL)
        self.assertEqual(test.pass_rate, 0.0)

    def test_fail_then_recover_is_flaky_not_regressed(self) -> None:
        report = aggregate_runs([
            run("r1", failed("x")),
            run("r2", passed("x")),
        ])
        self.assertEqual(by_id(report, "pkg.x").classification, FLAKY)

    def test_pass_then_fail_then_pass_is_flaky(self) -> None:
        report = aggregate_runs([
            run("r1", passed("x")),
            run("r2", failed("x")),
            run("r3", passed("x")),
        ])
        self.assertEqual(by_id(report, "pkg.x").classification, FLAKY)

    def test_single_failing_run_is_newly_regressed(self) -> None:
        report = aggregate_runs([run("r1", failed("x"))])
        self.assertEqual(by_id(report, "pkg.x").classification, STABLE_FAIL)

    def test_skips_do_not_break_regression_detection(self) -> None:
        report = aggregate_runs([
            run("r1", passed("x")),
            run("r2", skipped("x")),
            run("r3", failed("x")),
        ])
        test = by_id(report, "pkg.x")
        self.assertEqual(test.classification, NEWLY_REGRESSED)
        self.assertEqual((test.passed, test.failed, test.skipped), (1, 1, 1))
        self.assertEqual(test.pass_rate, 0.5)

    def test_test_missing_from_some_runs(self) -> None:
        report = aggregate_runs([
            run("r1", failed("x")),
            run("r2", failed("y")),
            run("r3", passed("x")),
        ])
        test = by_id(report, "pkg.x")
        self.assertEqual(test.runs_observed, 2)
        self.assertEqual(test.classification, FLAKY)

    def test_duration_p95_from_time_attributes(self) -> None:
        test = by_id(self.report, "pkg.a")
        self.assertEqual(test.duration_p95, 0.2)
        self.assertEqual(
            [o.duration for o in test.observations], [0.1, 0.2, None]
        )
        self.assertIsNone(by_id(self.report, "pkg.b").duration_p95)

    def test_invalid_time_is_ignored(self) -> None:
        report = aggregate_runs([
            run("r1", passed("x", "abc")),
            run("r2", passed("x", "-1")),
            run("r3", passed("x", "0.4")),
        ])
        test = by_id(report, "pkg.x")
        self.assertEqual([o.duration for o in test.observations], [None, None, 0.4])
        self.assertEqual(test.duration_p95, 0.4)

    def test_repeated_identifier_in_one_run_uses_own_duration(self) -> None:
        report = aggregate_runs([
            run("r1", passed("x", "1.0"), passed("x", "2.0")),
        ])
        test = by_id(report, "pkg.x")
        self.assertEqual(test.runs_observed, 2)
        self.assertEqual([o.duration for o in test.observations], [1.0, 2.0])

    def test_deterministic(self) -> None:
        self.assertEqual(aggregate_runs(sample_runs()), aggregate_runs(sample_runs()))

    def test_counts(self) -> None:
        self.assertEqual(self.report.count(NEWLY_REGRESSED), 1)
        self.assertEqual(self.report.count(FLAKY), 1)
        self.assertEqual(self.report.count(SKIPPED_ONLY), 1)
        self.assertEqual(self.report.count(STABLE_PASS), 1)
        self.assertEqual(self.report.count(STABLE_FAIL), 1)


class TestEmptyAndBoundaryInputs(unittest.TestCase):
    def test_empty_suite_yields_no_tests(self) -> None:
        report = aggregate_runs([RunInput("r1", "<testsuites/>")])
        self.assertEqual(report.run_labels, ("r1",))
        self.assertEqual(report.tests, ())

    def test_blank_xml_yields_no_tests(self) -> None:
        report = aggregate_runs([RunInput("r1", "   ")])
        self.assertEqual(report.tests, ())

    def test_single_run_with_no_tests_and_empty_runs_mixed(self) -> None:
        report = aggregate_runs([RunInput("r1", "<testsuites/>"), run("r2", passed("x"))])
        self.assertEqual(by_id(report, "pkg.x").classification, STABLE_PASS)

    def test_empty_runs_sequence_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            aggregate_runs([])

    def test_non_sequence_runs_rejected(self) -> None:
        with self.assertRaises(TypeError):
            aggregate_runs("r1")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            aggregate_runs(None)  # type: ignore[arg-type]

    def test_non_run_items_rejected(self) -> None:
        with self.assertRaises(TypeError):
            aggregate_runs([("r1", "<testsuite/>")])  # type: ignore[list-item]

    def test_empty_label_rejected(self) -> None:
        for label in ("", "   "):
            with self.assertRaises(ValueError):
                aggregate_runs([RunInput(label, "<testsuite/>")])

    def test_duplicate_label_rejected(self) -> None:
        with self.assertRaises(ValueError):
            aggregate_runs([RunInput("r1", "<testsuite/>"), RunInput("r1", "<testsuite/>")])

    def test_non_string_xml_rejected(self) -> None:
        with self.assertRaises(TypeError):
            aggregate_runs([RunInput("r1", b"<testsuite/>")])  # type: ignore[arg-type]

    def test_malformed_xml_rejected(self) -> None:
        with self.assertRaises(ValueError):
            aggregate_runs([RunInput("r1", "<testsuite>")])

    def test_entity_payload_rejected(self) -> None:
        payload = (
            '<!DOCTYPE t [<!ENTITY a "aaaa">]>'
            "<testsuite><testcase name='&a;'/></testsuite>"
        )
        with self.assertRaisesRegex(ValueError, "DOCTYPE"):
            aggregate_runs([RunInput("r1", payload)])


class TestTriageAndOutput(unittest.TestCase):
    def setUp(self) -> None:
        self.report = aggregate_runs(sample_runs())

    def test_triage_ranking_order(self) -> None:
        # e: 3 failures; b: 2 failures, score 0.6667; a: 1 failure.
        ranked = [t.identifier for t in triage_ranking(self.report)]
        self.assertEqual(ranked, ["pkg.e", "pkg.b", "pkg.a"])

    def test_stable_pass_and_skipped_excluded_from_triage(self) -> None:
        ranked = {t.identifier for t in triage_ranking(self.report)}
        self.assertNotIn("pkg.c", ranked)
        self.assertNotIn("pkg.d", ranked)

    def test_json_is_sorted_and_parseable(self) -> None:
        text = report_to_json(self.report)
        self.assertEqual(text, report_to_json(aggregate_runs(sample_runs())))
        payload = json.loads(text)
        self.assertEqual(payload["run_labels"], ["r1", "r2", "r3"])
        self.assertEqual(payload["counts"][NEWLY_REGRESSED], 1)
        self.assertEqual(payload["triage"], ["pkg.e", "pkg.b", "pkg.a"])
        first = payload["tests"][0]
        self.assertEqual(first["identifier"], "pkg.a")
        self.assertEqual(first["pass_rate"], 0.6667)
        self.assertEqual(first["duration_p95"], 0.2)
        self.assertEqual(list(first), sorted(first))

    def test_markdown_table_ranked(self) -> None:
        md = report_to_markdown(self.report)
        rows = [
            line for line in md.splitlines()
            if line.startswith("| ") and "Rank" not in line and "---" not in line
        ]
        self.assertEqual(len(rows), 3)
        self.assertTrue(rows[0].startswith("| 1 | pkg.e | stable_fail | 3 | 0 | 0 | 0.0000 | 0.0000 | - |"))
        self.assertTrue(rows[1].startswith("| 2 | pkg.b | flaky | 2 | 1 | 0 | 0.3333 | 0.6667 | - |"))
        self.assertTrue(rows[2].startswith("| 3 | pkg.a | newly_regressed | 1 | 2 | 0 | 0.6667 | 0.6667 | 0.2000 |"))

    def test_markdown_without_actionable_tests(self) -> None:
        report = aggregate_runs([run("r1", passed("x")), run("r2", passed("x"))])
        self.assertIn("No flaky, regressed or failing tests.", report_to_markdown(report))

    def test_report_is_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            self.report.run_labels = ()  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
