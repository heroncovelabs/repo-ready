import json
import unittest

from repo_ready.junit_flakiness_d24e1_025 import (
    FLAKY,
    NEVER_EXECUTED,
    NEWLY_REGRESSED,
    STABLE_FAIL,
    STABLE_PASS,
    RunCase,
    classify_runs,
    parse_run,
    render_json,
    render_markdown,
    triage_order,
)


def case(identifier: str, status: str, duration: float = 0.0) -> RunCase:
    return RunCase(identifier, status, duration)


def by_id(results):
    return {item.identifier: item for item in results}


class TestParseRun(unittest.TestCase):
    def test_statuses_and_durations(self) -> None:
        xml = """\
            <testsuites>
              <testsuite name="s">
                <testcase classname="C" name="ok" time="0.5"/>
                <testcase classname="C" name="bad" time="1.25"><failure/></testcase>
                <testcase classname="C" name="err"><error/></testcase>
                <testcase classname="C" name="skip" time="2"><skipped/></testcase>
              </testsuite>
            </testsuites>
            """
        self.assertEqual(
            parse_run(xml),
            (
                case("C.ok", "passed", 0.5),
                case("C.bad", "failed", 1.25),
                case("C.err", "failed", 0.0),
                case("C.skip", "skipped", 2.0),
            ),
        )

    def test_empty_inputs(self) -> None:
        self.assertEqual(parse_run(""), ())
        self.assertEqual(parse_run("  \n"), ())
        self.assertEqual(parse_run("<testsuites/>"), ())
        self.assertEqual(parse_run("<testsuite></testsuite>"), ())

    def test_missing_names_use_fallback(self) -> None:
        self.assertEqual(
            parse_run('<testsuite><testcase classname="K"/><testcase/></testsuite>'),
            (case("K", "passed"), case("<unnamed>", "passed")),
        )

    def test_invalid_time_is_rejected(self) -> None:
        for value in ("-1", "nan", "inf", "soon"):
            xml = f'<testsuite><testcase name="t" time="{value}"/></testsuite>'
            with self.assertRaises(ValueError):
                parse_run(xml)

    def test_doctype_and_entities_are_rejected(self) -> None:
        xml = (
            '<!DOCTYPE t [<!ENTITY xxe SYSTEM "file:///etc/passwd">]>'
            '<testsuite><testcase name="&xxe;"/></testsuite>'
        )
        with self.assertRaisesRegex(ValueError, "DOCTYPE"):
            parse_run(xml)

    def test_malformed_and_wrong_types(self) -> None:
        with self.assertRaises(ValueError):
            parse_run("<testsuite>")
        with self.assertRaises(TypeError):
            parse_run(b"<testsuite/>")  # type: ignore[arg-type]


def classify_history(string: str):
    """Classify test 't' over runs given as 'P'/'F'/'S' characters, one per run."""
    runs = [
        [case("t", {"P": "passed", "F": "failed", "S": "skipped"}[c])]
        for c in string
    ]
    return by_id(classify_runs(runs))["t"]


class TestClassifyTransitions(unittest.TestCase):
    def test_stable_pass_and_stable_fail(self) -> None:
        self.assertEqual(classify_history("PPP").category, STABLE_PASS)
        self.assertEqual(classify_history("FF").category, STABLE_FAIL)

    def test_newly_regressed_after_clean_passes(self) -> None:
        item = classify_history("PPPF")
        self.assertEqual(item.category, NEWLY_REGRESSED)
        self.assertEqual(item.runs_executed, 4)
        self.assertEqual(item.passed_runs, 3)
        self.assertEqual(item.failed_runs, 1)
        self.assertEqual(item.pass_rate, 0.75)
        self.assertAlmostEqual(item.flakiness, 1 / 3)

    def test_flaky_when_failure_is_not_trailing(self) -> None:
        item = classify_history("PFP")
        self.assertEqual(item.category, FLAKY)
        self.assertAlmostEqual(item.pass_rate, 2 / 3)
        self.assertEqual(item.flakiness, 1.0)

    def test_recovered_test_is_flaky(self) -> None:
        self.assertEqual(classify_history("FFP").category, FLAKY)

    def test_flakiness_counts_adjacent_changes(self) -> None:
        item = classify_history("PFPF")
        self.assertEqual(item.category, FLAKY)
        self.assertEqual(item.flakiness, 1.0)
        item = classify_history("PPFF")
        self.assertEqual(item.category, NEWLY_REGRESSED)
        self.assertAlmostEqual(item.flakiness, 1 / 3)

    def test_single_run(self) -> None:
        self.assertEqual(classify_history("P").category, STABLE_PASS)
        self.assertEqual(classify_history("F").category, STABLE_FAIL)
        self.assertEqual(classify_history("F").flakiness, 0.0)


class TestClassifySkipped(unittest.TestCase):
    def test_skipped_runs_are_not_executions(self) -> None:
        item = classify_history("PSSP")
        self.assertEqual(item.category, STABLE_PASS)
        self.assertEqual(item.runs_executed, 2)
        self.assertEqual(item.pass_rate, 1.0)

    def test_skip_between_pass_and_fail_does_not_break_regression(self) -> None:
        item = classify_history("PSF")
        self.assertEqual(item.category, NEWLY_REGRESSED)
        self.assertEqual(item.runs_executed, 2)

    def test_never_executed_is_skipped_category(self) -> None:
        item = classify_history("SS")
        self.assertEqual(item.category, NEVER_EXECUTED)
        self.assertEqual(item.runs_executed, 0)
        self.assertEqual(item.pass_rate, 0.0)
        self.assertEqual(item.duration_p95, 0.0)

    def test_skipped_duration_is_ignored(self) -> None:
        runs = [[case("t", "skipped", 99.0)], [case("t", "passed", 1.0)]]
        self.assertEqual(by_id(classify_runs(runs))["t"].duration_p95, 1.0)


class TestClassifyAcrossTests(unittest.TestCase):
    def test_duplicates_in_one_run_fail_if_any_occurrence_failed(self) -> None:
        runs = [
            [case("d", "passed"), case("d", "failed")],
            [case("d", "passed")],
        ]
        item = by_id(classify_runs(runs))["d"]
        self.assertEqual(item.runs_executed, 2)
        self.assertEqual(item.failed_runs, 1)
        self.assertEqual(item.category, FLAKY)

    def test_test_absent_from_some_runs(self) -> None:
        runs = [[case("a", "passed")], [], [case("a", "failed")]]
        item = by_id(classify_runs(runs))["a"]
        self.assertEqual(item.runs_executed, 2)
        self.assertEqual(item.category, NEWLY_REGRESSED)

    def test_p95_nearest_rank(self) -> None:
        durations = [float(i) for i in range(1, 21)]
        runs = [[case("p", "passed", d)] for d in durations]
        item = by_id(classify_runs(runs))["p"]
        self.assertEqual(item.duration_p95, 19.0)

    def test_results_sorted_by_identifier(self) -> None:
        runs = [[case("b", "passed"), case("a", "failed")]]
        self.assertEqual([item.identifier for item in classify_runs(runs)], ["a", "b"])

    def test_triage_order_and_renderers(self) -> None:
        runs = [
            [case("calm", "passed"), case("wobbly", "passed"), case("broken", "failed")],
            [case("calm", "passed"), case("wobbly", "failed"), case("broken", "failed")],
            [case("calm", "passed"), case("wobbly", "passed"), case("broken", "failed")],
        ]
        results = classify_runs(runs)
        ranked = [item.identifier for item in triage_order(results)]
        self.assertEqual(ranked, ["wobbly", "broken", "calm"])
        payload = json.loads(render_json(results))
        self.assertEqual(
            [entry["identifier"] for entry in payload["tests"]],
            ["broken", "calm", "wobbly"],
        )
        self.assertEqual(render_json(results), render_json(list(reversed(results))))
        markdown = render_markdown(results)
        self.assertIn("| 1 | wobbly |", markdown)
        self.assertEqual(markdown, render_markdown(results))

    def test_markdown_escapes_pipes(self) -> None:
        results = classify_runs([[case("a|b", "passed")]])
        self.assertIn("a\\|b", render_markdown(results))


class TestValidation(unittest.TestCase):
    def test_empty_run_list_rejected(self) -> None:
        with self.assertRaises(ValueError):
            classify_runs([])

    def test_bad_types_rejected(self) -> None:
        with self.assertRaises(TypeError):
            classify_runs("runs")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            classify_runs([["not a case"]])  # type: ignore[list-item]

    def test_unknown_status_rejected(self) -> None:
        with self.assertRaises(ValueError):
            classify_runs([[case("a", "weird")]])


if __name__ == "__main__":
    unittest.main()
