import unittest

from repo_ready.junit_flakiness_d25o1_163 import (
    FLAKY,
    NEWLY_REGRESSED,
    SKIPPED_ONLY,
    STABLE_FAIL,
    STABLE_PASS,
    aggregate_runs,
    to_json,
    to_markdown,
)


def suite(*cases: str) -> str:
    return "<testsuite>" + "".join(cases) + "</testsuite>"


def ok(name: str, time: str = "1.0") -> str:
    return f'<testcase classname="m" name="{name}" time="{time}"/>'


def fail(name: str, time: str = "1.0") -> str:
    return f'<testcase classname="m" name="{name}" time="{time}"><failure/></testcase>'


def skip(name: str) -> str:
    return f'<testcase classname="m" name="{name}"><skipped/></testcase>'


def by_id(histories, identifier):
    return next(h for h in histories if h.identifier == identifier)


class TestAggregateClassification(unittest.TestCase):
    def test_stable_pass_and_stable_fail(self) -> None:
        runs = [suite(ok("a"), fail("b")), suite(ok("a"), fail("b"))]
        histories = aggregate_runs(runs)
        a = by_id(histories, "m.a")
        b = by_id(histories, "m.b")
        self.assertEqual(a.classification, STABLE_PASS)
        self.assertEqual((a.runs, a.passed, a.failed, a.pass_rate), (2, 2, 0, 1.0))
        self.assertEqual(b.classification, STABLE_FAIL)
        self.assertEqual((b.passed, b.failed, b.pass_rate), (0, 2, 0.0))

    def test_flaky_when_mixed_outcomes(self) -> None:
        runs = [suite(ok("a")), suite(fail("a")), suite(ok("a")), suite(ok("a"))]
        a = aggregate_runs(runs)[0]
        self.assertEqual(a.classification, FLAKY)
        self.assertEqual((a.passed, a.failed), (3, 1))
        self.assertEqual(a.pass_rate, 0.75)

    def test_flaky_when_failure_then_pass(self) -> None:
        runs = [suite(fail("a")), suite(ok("a"))]
        self.assertEqual(aggregate_runs(runs)[0].classification, FLAKY)

    def test_newly_regressed_after_stable_passes(self) -> None:
        runs = [suite(ok("a")), suite(ok("a")), suite(fail("a"))]
        a = aggregate_runs(runs)[0]
        self.assertEqual(a.classification, NEWLY_REGRESSED)
        self.assertEqual(a.pass_rate, 0.666667)

    def test_single_failing_run_is_stable_fail_not_regressed(self) -> None:
        self.assertEqual(
            aggregate_runs([suite(fail("a"))])[0].classification, STABLE_FAIL
        )

    def test_single_passing_run_is_stable_pass(self) -> None:
        self.assertEqual(
            aggregate_runs([suite(ok("a"))])[0].classification, STABLE_PASS
        )

    def test_regression_that_later_recovers_is_flaky(self) -> None:
        runs = [suite(ok("a")), suite(fail("a")), suite(ok("a"))]
        self.assertEqual(aggregate_runs(runs)[0].classification, FLAKY)


class TestSkippedAndMissing(unittest.TestCase):
    def test_skipped_runs_do_not_count_as_passes(self) -> None:
        runs = [suite(skip("a")), suite(ok("a")), suite(skip("a"))]
        a = aggregate_runs(runs)[0]
        self.assertEqual((a.runs, a.passed, a.failed, a.skipped), (3, 1, 0, 2))
        self.assertEqual(a.classification, STABLE_PASS)
        self.assertEqual(a.pass_rate, 1.0)

    def test_only_skipped_is_skipped_classification(self) -> None:
        a = aggregate_runs([suite(skip("a")), suite(skip("a"))])[0]
        self.assertEqual(a.classification, SKIPPED_ONLY)
        self.assertEqual((a.runs, a.passed, a.failed, a.skipped), (2, 0, 0, 2))
        self.assertIsNone(a.pass_rate)
        self.assertIsNone(a.duration_p95)

    def test_skip_between_pass_and_fail_is_not_newly_regressed(self) -> None:
        runs = [suite(ok("a")), suite(skip("a")), suite(fail("a"))]
        a = aggregate_runs(runs)[0]
        self.assertEqual(a.classification, NEWLY_REGRESSED)
        self.assertEqual(a.skipped, 1)

    def test_test_absent_from_some_runs_counts_only_observed_runs(self) -> None:
        runs = [suite(fail("a")), suite(ok("b")), suite(ok("a"))]
        a = by_id(aggregate_runs(runs), "m.a")
        self.assertEqual(a.runs, 2)
        self.assertEqual(a.classification, FLAKY)

    def test_duplicate_case_in_one_run_prefers_failure(self) -> None:
        a = aggregate_runs([suite(ok("a"), fail("a"))])[0]
        self.assertEqual((a.runs, a.passed, a.failed), (1, 0, 1))


class TestDurationAndRates(unittest.TestCase):
    def test_duration_p95_nearest_rank(self) -> None:
        runs = [suite(ok("a", str(t))) for t in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10)]
        a = aggregate_runs(runs)[0]
        self.assertEqual(a.duration_p95, 10.0)

    def test_duration_p95_single_value(self) -> None:
        self.assertEqual(aggregate_runs([suite(ok("a", "0.25"))])[0].duration_p95, 0.25)

    def test_missing_or_invalid_durations_are_ignored(self) -> None:
        runs = [
            '<testsuite><testcase classname="m" name="a"/></testsuite>',
            suite(ok("a", "abc")),
            suite(ok("a", "-3")),
            suite(ok("a", "2.5")),
        ]
        self.assertEqual(aggregate_runs(runs)[0].duration_p95, 2.5)

    def test_skipped_durations_excluded_from_p95(self) -> None:
        runs = [suite(ok("a", "1.0")), suite(skip("a"))]
        self.assertEqual(aggregate_runs(runs)[0].duration_p95, 1.0)

    def test_pass_rate_rounded_to_six_decimals(self) -> None:
        runs = [suite(ok("a")), suite(fail("a")), suite(fail("a"))]
        self.assertEqual(aggregate_runs(runs)[0].pass_rate, 0.333333)


class TestEmptyAndErrors(unittest.TestCase):
    def test_empty_suites_yield_no_histories(self) -> None:
        self.assertEqual(aggregate_runs(["<testsuites/>", "   "]), ())

    def test_empty_run_list_raises(self) -> None:
        with self.assertRaises(ValueError):
            aggregate_runs([])

    def test_string_input_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            aggregate_runs(suite(ok("a")))  # type: ignore[arg-type]

    def test_non_string_run_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            aggregate_runs([suite(ok("a")), None])  # type: ignore[list-item]

    def test_doctype_is_rejected(self) -> None:
        bad = '<!DOCTYPE t [<!ENTITY x "y">]><testsuite><testcase name="&x;"/></testsuite>'
        with self.assertRaisesRegex(ValueError, "DOCTYPE"):
            aggregate_runs([suite(ok("a")), bad])

    def test_entity_reference_without_doctype_is_rejected(self) -> None:
        bad = '<testsuite><testcase classname="m" name="&xxe;"/></testsuite>'
        with self.assertRaises(ValueError):
            aggregate_runs([suite(ok("a")), bad])

    def test_malformed_xml_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            aggregate_runs(["<testsuite>"])


class TestRankingAndOutput(unittest.TestCase):
    def test_ranking_flakiest_then_failures_then_name(self) -> None:
        runs = [
            suite(fail("z"), ok("f"), fail("q"), ok("s")),
            suite(ok("z"), fail("f"), fail("q"), ok("s")),
        ]
        ids = [h.identifier for h in aggregate_runs(runs)]
        # z and f are both 50/50 flaky with one failure each (name breaks tie);
        # q is stable fail; s is stable pass.
        self.assertEqual(ids, ["m.f", "m.z", "m.q", "m.s"])

    def test_json_is_deterministic_and_sorted(self) -> None:
        runs = [suite(ok("a"), fail("b")), suite(fail("a"), fail("b"))]
        histories = aggregate_runs(runs)
        text = to_json(histories)
        self.assertEqual(text, to_json(aggregate_runs(runs)))
        self.assertIn('"classification": "newly_regressed"', text)
        self.assertIn('"classification": "stable_fail"', text)
        self.assertIn('"pass_rate": 0.5', text)
        self.assertLess(text.index('"failed"'), text.index('"identifier"'))

    def test_markdown_table_rows_in_rank_order(self) -> None:
        runs = [suite(ok("a"), fail("b")), suite(fail("a"), fail("b"))]
        text = to_markdown(aggregate_runs(runs))
        lines = text.strip().splitlines()
        self.assertEqual(len(lines), 4)
        self.assertTrue(lines[2].startswith("| 1 | m.a | newly_regressed | 2 | 1 | 1 |"))
        self.assertTrue(lines[3].startswith("| 2 | m.b | stable_fail | 2 | 0 | 2 |"))

    def test_json_empty_is_empty_list(self) -> None:
        self.assertEqual(to_json(aggregate_runs(["<testsuites/>"])), "[]\n")

    def test_markdown_empty_has_only_header(self) -> None:
        self.assertEqual(len(to_markdown(aggregate_runs(["<testsuites/>"])).splitlines()), 2)


if __name__ == "__main__":
    unittest.main()
