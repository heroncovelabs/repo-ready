import json
import unittest

from repo_ready.junit_flakiness_d27n2_032 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    RunCase,
    classify_runs,
    parse_junit_run,
    rank_results,
    to_json,
    to_markdown,
)


def _run_xml(*cases: str) -> str:
    body = "".join(cases)
    return f'<?xml version="1.0"?><testsuites><testsuite name="s">{body}</testsuite></testsuites>'


def _ok(name: str, time: str = "1.0") -> str:
    return f'<testcase classname="pkg.t" name="{name}" time="{time}"/>'


def _bad(name: str, time: str = "1.0") -> str:
    return (
        f'<testcase classname="pkg.t" name="{name}" time="{time}">'
        f'<failure message="x">trace</failure></testcase>'
    )


def _skip(name: str) -> str:
    return f'<testcase classname="pkg.t" name="{name}"><skipped/></testcase>'


def _case(identifier: str, status: str, duration: float = 1.0) -> RunCase:
    return RunCase(identifier=identifier, status=status, duration=duration)


def _classification_of(results, identifier):
    return next(item for item in results if item.identifier == identifier)


class TestParseJunitRun(unittest.TestCase):
    def test_parses_statuses_and_durations_in_order(self) -> None:
        cases = parse_junit_run(_run_xml(_ok("a", "0.5"), _bad("b", "2"), _skip("c")))
        self.assertEqual(
            cases,
            (
                RunCase("pkg.t.a", PASSED, 0.5),
                RunCase("pkg.t.b", FAILED, 2.0),
                RunCase("pkg.t.c", SKIPPED, 0.0),
            ),
        )

    def test_error_element_counts_as_failure(self) -> None:
        xml = '<testsuites><testcase name="e"><error type="E">boom</error></testcase></testsuites>'
        self.assertEqual(parse_junit_run(xml), (RunCase("e", FAILED, 0.0),))

    def test_missing_time_is_zero(self) -> None:
        xml = '<testsuites><testcase name="n" time=" "/></testsuites>'
        self.assertEqual(parse_junit_run(xml)[0].duration, 0.0)

    def test_namespaced_document_is_parsed(self) -> None:
        xml = '<x:testsuites xmlns:x="urn:x"><x:testcase name="n"/></x:testsuites>'
        self.assertEqual(parse_junit_run(xml), (RunCase("n", PASSED, 0.0),))

    def test_empty_and_whitespace_input_yield_no_cases(self) -> None:
        self.assertEqual(parse_junit_run(""), ())
        self.assertEqual(parse_junit_run(" \n\t "), ())

    def test_suite_without_cases_yields_no_cases(self) -> None:
        self.assertEqual(parse_junit_run(_run_xml()), ())

    def test_bom_is_ignored(self) -> None:
        xml = "\N{ZERO WIDTH NO-BREAK SPACE}" + _run_xml(_ok("a"))
        self.assertEqual(len(parse_junit_run(xml)), 1)

    def test_doctype_is_rejected(self) -> None:
        xml = '<!DOCTYPE testsuites><testsuites><testcase name="a"/></testsuites>'
        with self.assertRaisesRegex(ValueError, "DOCTYPE or ENTITY"):
            parse_junit_run(xml)

    def test_entity_declaration_is_rejected(self) -> None:
        xml = (
            '<?xml version="1.0"?>\n'
            '<!DOCTYPE t [<!ENTITY e "boom">]>\n'
            '<testsuites><testcase name="&e;"/></testsuites>'
        )
        with self.assertRaises(ValueError):
            parse_junit_run(xml)

    def test_lowercase_doctype_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_junit_run("<!doctype testsuites><testsuites/>")

    def test_doctype_after_bom_and_comment_is_rejected(self) -> None:
        xml = "\N{ZERO WIDTH NO-BREAK SPACE}<!-- c --><!DOCTYPE x><x/>"
        with self.assertRaises(ValueError):
            parse_junit_run(xml)

    def test_malformed_xml_is_rejected_without_content(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            parse_junit_run("<testsuites><testcase name='hunter2'>")
        self.assertNotIn("hunter2", str(ctx.exception))
        self.assertIn("malformed", str(ctx.exception))

    def test_invalid_duration_is_rejected(self) -> None:
        for raw in ("abc", "-1", "nan", "inf"):
            with self.subTest(raw=raw):
                xml = f'<testsuites><testcase name="a" time="{raw}"/></testsuites>'
                with self.assertRaisesRegex(ValueError, "invalid test duration"):
                    parse_junit_run(xml)

    def test_non_string_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_junit_run(None)  # type: ignore[arg-type]


class TestClassifyRuns(unittest.TestCase):
    def test_stable_pass_and_stable_fail(self) -> None:
        runs = [
            (_case("a", PASSED), _case("b", FAILED)),
            (_case("a", PASSED), _case("b", FAILED)),
        ]
        results = classify_runs(runs)
        self.assertEqual(_classification_of(results, "a").classification, STABLE_PASS)
        self.assertEqual(_classification_of(results, "b").classification, STABLE_FAIL)

    def test_single_failing_run_is_stable_fail_not_regression(self) -> None:
        results = classify_runs([(_case("a", FAILED),)])
        self.assertEqual(results[0].classification, STABLE_FAIL)

    def test_newly_regressed_after_passing_history(self) -> None:
        runs = [
            (_case("a", PASSED),),
            (_case("a", PASSED),),
            (_case("a", FAILED),),
        ]
        result = classify_runs(runs)[0]
        self.assertEqual(result.classification, NEWLY_REGRESSED)
        self.assertEqual(result.executed, 3)
        self.assertEqual(result.failure_count, 1)

    def test_two_run_regression(self) -> None:
        result = classify_runs([(_case("a", PASSED),), (_case("a", FAILED),)])[0]
        self.assertEqual(result.classification, NEWLY_REGRESSED)

    def test_recovered_test_is_flaky(self) -> None:
        result = classify_runs([(_case("a", FAILED),), (_case("a", PASSED),)])[0]
        self.assertEqual(result.classification, FLAKY)

    def test_intermittent_failure_is_flaky(self) -> None:
        runs = [(_case("a", PASSED),), (_case("a", FAILED),), (_case("a", PASSED),)]
        result = classify_runs(runs)[0]
        self.assertEqual(result.classification, FLAKY)
        self.assertEqual(result.pass_rate, 2 / 3)
        self.assertEqual(result.flakiness, 1.0)

    def test_flaky_when_latest_failure_follows_mixed_history(self) -> None:
        runs = [(_case("a", FAILED),), (_case("a", PASSED),), (_case("a", FAILED),)]
        self.assertEqual(classify_runs(runs)[0].classification, FLAKY)

    def test_flakiness_is_fraction_of_status_changes(self) -> None:
        runs = [(_case("a", PASSED),), (_case("a", PASSED),), (_case("a", FAILED),),
                (_case("a", FAILED),)]
        result = classify_runs(runs)[0]
        self.assertAlmostEqual(result.flakiness, 1 / 3)

    def test_single_outcome_has_zero_flakiness(self) -> None:
        result = classify_runs([(_case("a", PASSED),)])[0]
        self.assertEqual(result.flakiness, 0.0)
        self.assertEqual(result.pass_rate, 1.0)

    def test_test_absent_from_some_runs_uses_present_runs_only(self) -> None:
        runs = [(_case("a", PASSED),), (), (_case("a", PASSED),)]
        result = classify_runs(runs)[0]
        self.assertEqual(result.executed, 2)
        self.assertEqual(result.classification, STABLE_PASS)

    def test_skipped_outcomes_are_excluded_from_rate_and_classification(self) -> None:
        runs = [
            (_case("a", PASSED),),
            (_case("a", SKIPPED, 0.0),),
            (_case("a", FAILED),),
        ]
        result = classify_runs(runs)[0]
        self.assertEqual(result.classification, NEWLY_REGRESSED)
        self.assertEqual(result.executed, 2)
        self.assertEqual(result.skipped, 1)
        self.assertEqual(result.pass_rate, 0.5)

    def test_only_skipped_test_is_omitted(self) -> None:
        runs = [(_case("s", SKIPPED, 0.0), _case("a", PASSED))]
        results = classify_runs(runs)
        self.assertEqual([item.identifier for item in results], ["a"])

    def test_empty_runs_yield_no_results(self) -> None:
        self.assertEqual(classify_runs([]), ())
        self.assertEqual(classify_runs([(), ()]), ())

    def test_duration_p95_uses_nearest_rank_over_executed_runs(self) -> None:
        durations = [float(i) for i in range(1, 21)]  # 1..20
        runs = [(_case("a", PASSED, d),) for d in durations]
        runs.append((_case("a", SKIPPED, 999.0),))
        result = classify_runs(runs)[0]
        self.assertEqual(result.duration_p95, 19.0)

    def test_results_are_sorted_by_identifier(self) -> None:
        runs = [(_case("b", PASSED), _case("a", PASSED))]
        self.assertEqual(
            [item.identifier for item in classify_runs(runs)], ["a", "b"]
        )


class TestRendering(unittest.TestCase):
    def setUp(self) -> None:
        runs = [
            (_case("stable", PASSED), _case("flip", PASSED), _case("bad", FAILED),
             _case("pipe|name", PASSED)),
            (_case("stable", PASSED), _case("flip", FAILED), _case("bad", FAILED),
             _case("pipe|name", FAILED)),
            (_case("stable", PASSED), _case("flip", PASSED), _case("bad", FAILED),
             _case("pipe|name", PASSED)),
        ]
        self.results = classify_runs(runs)

    def test_ranking_orders_by_flakiness_then_failures(self) -> None:
        ranked = [item.identifier for item in rank_results(self.results)]
        self.assertEqual(ranked[0], "flip")
        self.assertEqual(ranked[1], "pipe|name")
        self.assertEqual(ranked[-1], "stable")

    def test_json_is_sorted_and_deterministic(self) -> None:
        first = to_json(self.results)
        second = to_json(list(reversed(self.results)))
        self.assertEqual(first, second)
        payload = json.loads(first)
        self.assertEqual(payload["tests"][0]["identifier"], "flip")
        self.assertEqual(list(payload["tests"][0]), sorted(payload["tests"][0]))

    def test_json_empty_results(self) -> None:
        self.assertEqual(json.loads(to_json([])), {"tests": []})

    def test_markdown_table_ranked_and_escaped(self) -> None:
        text = to_markdown(self.results)
        lines = text.splitlines()
        self.assertEqual(len(lines), 2 + 4)
        self.assertIn("| 1 | flip | flaky |", lines[2])
        self.assertIn("pipe\\|name", text)
        self.assertIn("| 1 |", lines[2])

    def test_markdown_empty_results_has_header_only(self) -> None:
        self.assertEqual(len(to_markdown([]).splitlines()), 2)


if __name__ == "__main__":
    unittest.main()
