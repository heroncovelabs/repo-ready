import dataclasses
import json
import unittest

from repo_ready.junit_flakiness_d27o9b_031 import (
    FLAKY,
    NEWLY_REGRESSED,
    STABLE_FAIL,
    STABLE_PASS,
    TestHistory,
    aggregate_runs,
    render_json,
    render_markdown,
)

BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"


def suite(*cases: str) -> str:
    return "<testsuites><testsuite name='s'>" + "".join(cases) + "</testsuite></testsuites>"


def ok(name: str, time: str = "0.1") -> str:
    return f'<testcase classname="pkg" name="{name}" time="{time}"/>'


def bad(name: str, time: str = "0.1") -> str:
    return f'<testcase classname="pkg" name="{name}" time="{time}"><failure/></testcase>'


def skip(name: str) -> str:
    return f'<testcase classname="pkg" name="{name}"><skipped/></testcase>'


RUNS = [
    suite(ok("a"), bad("b"), skip("c"), ok("d", "0.5")),
    suite(ok("a"), bad("b"), skip("c"), bad("d", "1.0")),
    suite(ok("a"), ok("b"), skip("c")),
]


def by_id(histories: tuple[TestHistory, ...]) -> dict[str, TestHistory]:
    return {h.identifier: h for h in histories}


class TestAggregateClassification(unittest.TestCase):
    def test_transitions_across_three_runs(self) -> None:
        histories = by_id(aggregate_runs(RUNS))
        self.assertEqual(set(histories), {"pkg.a", "pkg.b", "pkg.d"})

        a = histories["pkg.a"]
        self.assertEqual(a.classification, STABLE_PASS)
        self.assertEqual((a.runs, a.passed, a.failed, a.failure_count), (3, 3, 0, 0))
        self.assertEqual(a.pass_rate, 1.0)

        b = histories["pkg.b"]
        self.assertEqual(b.classification, FLAKY)
        self.assertEqual((b.runs, b.passed, b.failed), (3, 1, 2))
        self.assertEqual(b.pass_rate, 0.3333)
        self.assertEqual(b.failure_count, 2)
        self.assertEqual(b.latest_status, "passed")

        d = histories["pkg.d"]
        self.assertEqual(d.classification, NEWLY_REGRESSED)
        self.assertEqual((d.runs, d.passed, d.failed), (2, 1, 1))
        self.assertEqual(d.pass_rate, 0.5)
        self.assertEqual(d.latest_status, "failed")

    def test_skipped_only_test_is_omitted(self) -> None:
        self.assertNotIn("pkg.c", by_id(aggregate_runs(RUNS)))

    def test_stable_fail(self) -> None:
        histories = by_id(aggregate_runs([suite(bad("x")), suite(bad("x"))]))
        self.assertEqual(histories["pkg.x"].classification, STABLE_FAIL)
        self.assertEqual(histories["pkg.x"].pass_rate, 0.0)

    def test_failing_then_recovering_is_flaky_not_regressed(self) -> None:
        histories = by_id(aggregate_runs([suite(bad("x")), suite(ok("x"))]))
        self.assertEqual(histories["pkg.x"].classification, FLAKY)

    def test_passing_then_failing_then_passing_is_flaky(self) -> None:
        runs = [suite(ok("x")), suite(bad("x")), suite(ok("x"))]
        self.assertEqual(by_id(aggregate_runs(runs))["pkg.x"].classification, FLAKY)

    def test_fail_then_pass_then_fail_is_flaky(self) -> None:
        runs = [suite(bad("x")), suite(ok("x")), suite(bad("x"))]
        self.assertEqual(by_id(aggregate_runs(runs))["pkg.x"].classification, FLAKY)

    def test_skipped_runs_do_not_count_toward_runs(self) -> None:
        runs = [suite(ok("x")), suite(skip("x")), suite(bad("x"))]
        history = by_id(aggregate_runs(runs))["pkg.x"]
        self.assertEqual(history.runs, 2)
        self.assertEqual(history.classification, NEWLY_REGRESSED)

    def test_single_run(self) -> None:
        history = by_id(aggregate_runs([suite(ok("x"))]))["pkg.x"]
        self.assertEqual(history.classification, STABLE_PASS)
        self.assertEqual(history.runs, 1)

    def test_identifier_without_classname(self) -> None:
        histories = by_id(aggregate_runs(['<testsuite><testcase name="solo"/></testsuite>']))
        self.assertIn("solo", histories)

    def test_duplicate_identifiers_use_report_order_for_durations(self) -> None:
        run = suite(ok("x", "1.0"), ok("x", "3.0"))
        history = by_id(aggregate_runs([run]))["pkg.x"]
        self.assertEqual(history.runs, 2)
        self.assertEqual(history.duration_p95, 3.0)


class TestDurations(unittest.TestCase):
    def test_nearest_rank_p95(self) -> None:
        cases = "".join(ok("t", str(v)) for v in range(1, 21))
        history = by_id(aggregate_runs([suite(cases)]))["pkg.t"]
        self.assertEqual(history.runs, 20)
        self.assertEqual(history.duration_p95, 19.0)

    def test_missing_time_counts_as_zero(self) -> None:
        history = by_id(aggregate_runs(['<testsuite><testcase name="n"/></testsuite>']))["n"]
        self.assertEqual(history.duration_p95, 0.0)

    def test_blank_time_counts_as_zero(self) -> None:
        xml = '<testsuite><testcase name="n" time="  "/></testsuite>'
        self.assertEqual(by_id(aggregate_runs([xml]))["n"].duration_p95, 0.0)

    def test_invalid_time_is_rejected(self) -> None:
        for value in ("fast", "-1", "nan", "inf"):
            xml = f'<testsuite><testcase name="n" time="{value}"/></testsuite>'
            with self.assertRaises(ValueError):
                aggregate_runs([xml])


class TestEmptyAndErrors(unittest.TestCase):
    def test_no_runs(self) -> None:
        self.assertEqual(aggregate_runs([]), ())

    def test_empty_suites(self) -> None:
        self.assertEqual(aggregate_runs(["<testsuites/>", "", BOM]), ())

    def test_run_with_only_skipped_cases(self) -> None:
        self.assertEqual(aggregate_runs([suite(skip("a"), skip("b"))]), ())

    def test_results_sorted_by_identifier(self) -> None:
        histories = aggregate_runs([suite(ok("z"), ok("a"), ok("m"))])
        self.assertEqual([h.identifier for h in histories], ["pkg.a", "pkg.m", "pkg.z"])

    def test_non_string_run_rejected(self) -> None:
        with self.assertRaises(TypeError):
            aggregate_runs([suite(ok("x")), b"<testsuite/>"])

    def test_single_string_rejected(self) -> None:
        with self.assertRaises(TypeError):
            aggregate_runs(suite(ok("x")))

    def test_doctype_is_rejected_fail_closed(self) -> None:
        payload = (
            '<!DOCTYPE t [<!ENTITY x "y">]><testsuite><testcase name="&x;"/></testsuite>'
        )
        with self.assertRaisesRegex(ValueError, "DOCTYPE"):
            aggregate_runs([suite(ok("x")), payload])

    def test_malformed_xml_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            aggregate_runs(["<testsuite>"])

    def test_bare_entity_reference_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            aggregate_runs(['<testsuite><testcase name="&xxe;"/></testsuite>'])

    def test_rejected_run_after_valid_run_raises_without_partial_result(self) -> None:
        with self.assertRaises(ValueError):
            aggregate_runs([suite(ok("x")), "<!DOCTYPE t>"])

    def test_regression_after_flaky_history_is_flaky(self) -> None:
        runs = [suite(bad("x")), suite(ok("x")), suite(bad("x"))]
        history = by_id(aggregate_runs(runs))["pkg.x"]
        self.assertEqual(history.classification, FLAKY)
        self.assertEqual(history.latest_status, "failed")

    def test_pass_rate_rounds_to_four_decimals(self) -> None:
        runs = [suite(ok("x")), suite(ok("x")), suite(bad("x"))]
        history = by_id(aggregate_runs(runs))["pkg.x"]
        self.assertEqual(history.pass_rate, 0.6667)


class TestRendering(unittest.TestCase):
    def setUp(self) -> None:
        self.histories = aggregate_runs(RUNS)

    def test_json_is_ranked_and_sorted(self) -> None:
        payload = json.loads(render_json(self.histories))
        self.assertEqual(
            [item["identifier"] for item in payload],
            ["pkg.b", "pkg.d", "pkg.a"],
        )
        self.assertEqual(payload[0]["classification"], FLAKY)
        self.assertEqual(payload[0]["failure_count"], 2)
        self.assertEqual(payload[0]["pass_rate"], 0.3333)

    def test_json_keys_are_sorted_and_output_deterministic(self) -> None:
        text = render_json(self.histories)
        self.assertEqual(text, render_json(reversed(self.histories)))
        first = json.loads(text)[0]
        self.assertEqual(list(first), sorted(first))

    def test_json_empty(self) -> None:
        self.assertEqual(json.loads(render_json(())), [])

    def test_markdown_table_ranked(self) -> None:
        lines = render_markdown(self.histories).splitlines()
        self.assertEqual(len(lines), 2 + 3)
        self.assertIn("| 1 | pkg.b | flaky | 3 | 0.3333 | 2 |", lines[2])
        self.assertIn("| 2 | pkg.d | newly_regressed | 2 | 0.5000 | 1 |", lines[3])
        self.assertIn("| 3 | pkg.a | stable_pass | 3 | 1.0000 | 0 |", lines[4])

    def test_markdown_escapes_pipes(self) -> None:
        histories = aggregate_runs(
            ['<testsuite><testcase classname="a|b" name="c"><failure/></testcase></testsuite>']
        )
        self.assertIn(r"a\|b.c", render_markdown(histories))

    def test_markdown_empty(self) -> None:
        self.assertEqual(len(render_markdown(()).splitlines()), 2)

    def test_history_is_frozen(self) -> None:
        history = self.histories[0]
        with self.assertRaises(dataclasses.FrozenInstanceError):
            history.runs = 99  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
