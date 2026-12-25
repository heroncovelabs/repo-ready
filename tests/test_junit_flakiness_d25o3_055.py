import unittest

from repo_ready.junit_flakiness_d25o3_055 import (
    RunReport,
    aggregate_runs,
    render_json,
    render_markdown,
)

PASS = '<testsuite><testcase classname="C" name="t" time="{t}"/></testsuite>'
FAIL = '<testsuite><testcase classname="C" name="t" time="{t}"><failure/></testcase></testsuite>'
SKIP = '<testsuite><testcase classname="C" name="t"><skipped/></testcase></testsuite>'


def run(label: str, xml: str) -> RunReport:
    return RunReport(label, xml)


class TestAggregate(unittest.TestCase):
    def test_stable_pass(self) -> None:
        h = aggregate_runs([run("1", PASS.format(t="1")), run("2", PASS.format(t="2"))])[0]
        self.assertEqual(h.classification, "stable_pass")
        self.assertEqual(h.pass_rate, 1.0)
        self.assertEqual(h.failure_count, 0)
        self.assertEqual(h.runs, 2)

    def test_stable_fail(self) -> None:
        h = aggregate_runs([run("1", FAIL.format(t="1")), run("2", FAIL.format(t="1"))])[0]
        self.assertEqual(h.classification, "stable_fail")
        self.assertEqual(h.pass_rate, 0.0)
        self.assertEqual(h.failure_count, 2)

    def test_newly_regressed(self) -> None:
        h = aggregate_runs([run("1", PASS.format(t="1")), run("2", PASS.format(t="1")),
                            run("3", FAIL.format(t="1"))])[0]
        self.assertEqual(h.classification, "newly_regressed")
        self.assertEqual(h.pass_rate, 0.666667)

    def test_flaky_when_fail_then_pass(self) -> None:
        h = aggregate_runs([run("1", FAIL.format(t="1")), run("2", PASS.format(t="1")),
                            run("3", PASS.format(t="1"))])[0]
        self.assertEqual(h.classification, "flaky")
        self.assertEqual(h.passed, 2)
        self.assertEqual(h.failed, 1)
        self.assertEqual(h.pass_rate, 0.666667)

    def test_flaky_when_pass_fail_pass(self) -> None:
        h = aggregate_runs([run("1", PASS.format(t="1")), run("2", FAIL.format(t="1")),
                            run("3", PASS.format(t="1"))])[0]
        self.assertEqual(h.classification, "flaky")

    def test_skipped_runs_do_not_count_towards_pass_rate(self) -> None:
        h = aggregate_runs([run("1", PASS.format(t="1")), run("2", SKIP),
                            run("3", PASS.format(t="1"))])[0]
        self.assertEqual(h.classification, "stable_pass")
        self.assertEqual(h.skipped, 1)
        self.assertEqual(h.runs, 3)
        self.assertEqual(h.pass_rate, 1.0)

    def test_skipped_only_has_no_pass_rate(self) -> None:
        h = aggregate_runs([run("1", SKIP)])[0]
        self.assertEqual(h.classification, "skipped_only")
        self.assertIsNone(h.pass_rate)
        self.assertIsNone(h.duration_p95)
        self.assertEqual(h.failure_count, 0)

    def test_duration_p95_nearest_rank(self) -> None:
        runs = [run(str(i), PASS.format(t=str(i))) for i in range(1, 21)]
        h = aggregate_runs(runs)[0]
        # 20 values 1..20: rank = ceil(0.95 * 20) = 19 -> 19.0
        self.assertEqual(h.duration_p95, 19.0)

    def test_duration_p95_single_value(self) -> None:
        self.assertEqual(aggregate_runs([run("1", PASS.format(t="0.5"))])[0].duration_p95, 0.5)

    def test_missing_or_bad_time_is_ignored(self) -> None:
        xml = '<testsuite><testcase classname="C" name="t" time="abc"/></testsuite>'
        self.assertIsNone(aggregate_runs([run("1", xml)])[0].duration_p95)

    def test_sorted_by_flakiness_then_failures(self) -> None:
        runs = [
            run("1", '<testsuite><testcase name="a"><failure/></testcase>'
                     '<testcase name="b"/><testcase name="c"/></testsuite>'),
            run("2", '<testsuite><testcase name="a"/><testcase name="b"/>'
                     '<testcase name="c"><failure/></testcase></testsuite>'),
        ]
        ids = [h.identifier for h in aggregate_runs(runs)]
        self.assertEqual(ids, ["a", "c", "b"])
        self.assertEqual(aggregate_runs(runs), aggregate_runs(runs))

    def test_empty_suite_yields_no_histories(self) -> None:
        self.assertEqual(aggregate_runs([run("1", "<testsuites/>")]), ())

    def test_test_absent_from_some_runs_counts_only_its_own_runs(self) -> None:
        # "C.t" is missing from run 2, so it has 2 runs, not 3.
        h = aggregate_runs([
            run("1", PASS.format(t="1")),
            run("2", '<testsuite><testcase classname="C" name="other"/></testsuite>'),
            run("3", FAIL.format(t="1")),
        ])
        by_id = {item.identifier: item for item in h}
        self.assertEqual(by_id["C.t"].runs, 2)
        self.assertEqual(by_id["C.t"].classification, "newly_regressed")
        self.assertEqual(by_id["C.other"].runs, 1)
        self.assertEqual(by_id["C.other"].classification, "stable_pass")

    def test_doctype_in_later_run_rejects_whole_aggregation(self) -> None:
        bad = '<!DOCTYPE t [<!ENTITY e "x">]><testsuite><testcase name="&e;"/></testsuite>'
        with self.assertRaises(ValueError):
            aggregate_runs([run("1", PASS.format(t="1")), run("2", bad)])

    def test_empty_or_blank_report_yields_no_histories(self) -> None:
        self.assertEqual(aggregate_runs([run("1", "")]), ())
        self.assertEqual(aggregate_runs([run("1", " \n")]), ())

    def test_doctype_is_rejected(self) -> None:
        bad = '<!DOCTYPE t [<!ENTITY e "x">]><testsuite/>'
        with self.assertRaises(ValueError):
            aggregate_runs([run("1", bad)])

    def test_input_validation(self) -> None:
        with self.assertRaises(ValueError):
            aggregate_runs([])
        with self.assertRaises(ValueError):
            aggregate_runs([run(" ", PASS.format(t="1"))])
        with self.assertRaises(TypeError):
            aggregate_runs("runs")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            aggregate_runs([("1", PASS)])  # type: ignore[list-item]


if __name__ == "__main__":
    unittest.main()


class TestRender(unittest.TestCase):
    def setUp(self) -> None:
        self.histories = aggregate_runs([
            run("1", FAIL.format(t="1")),
            run("2", PASS.format(t="2")),
        ])

    def test_json_contents_and_sorted_keys(self) -> None:
        import json

        text = render_json(self.histories)
        data = json.loads(text)
        self.assertEqual(data["count"], 1)
        test = data["tests"][0]
        self.assertEqual(test["identifier"], "C.t")
        self.assertEqual(test["classification"], "flaky")
        self.assertEqual(test["pass_rate"], 0.5)
        self.assertEqual(test["duration_p95"], 2.0)
        self.assertEqual(test["failure_count"], 1)
        self.assertEqual(text, render_json(self.histories))
        self.assertLess(text.index('"count"'), text.index('"tests"'))

    def test_json_empty(self) -> None:
        import json

        self.assertEqual(json.loads(render_json(())), {"count": 0, "tests": []})

    def test_markdown_table(self) -> None:
        text = render_markdown(self.histories)
        lines = text.splitlines()
        self.assertEqual(lines[0].split("|")[1].strip(), "Rank")
        self.assertEqual(
            lines[2], "| 1 | C.t | flaky | 2 | 1 | 0.500000 | 2.000000 |"
        )

    def test_markdown_pipe_is_escaped_and_none_is_dash(self) -> None:
        histories = aggregate_runs([run("1", SKIP.replace('name="t"', 'name="a|b"'))])
        self.assertIn("C.a\\|b", render_markdown(histories))
        self.assertIn("| - | - |", render_markdown(histories))

    def test_render_rejects_bad_input(self) -> None:
        with self.assertRaises(TypeError):
            render_json("x")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            render_markdown([object()])  # type: ignore[list-item]
