import json
import unittest

from repo_ready.junit_flakiness_d25o6b_070 import (
    FLAKY,
    NEWLY_REGRESSED,
    SKIPPED_ONLY,
    STABLE_FAIL,
    STABLE_PASS,
    FlakinessRecord,
    aggregate_runs,
    classify,
    flakiness_score,
    percentile_95,
    to_json,
    to_markdown,
)


def _run(*cases: str) -> str:
    """Build a JUnit document from (classname, name, body, time) tuples as strings."""
    body = "".join(cases)
    return f"<testsuites><testsuite name='s'>{body}</testsuite></testsuites>"


def _ok(name: str, time: str | None = None) -> str:
    attr = f" time='{time}'" if time is not None else ""
    return f"<testcase classname='C' name='{name}'{attr}/>"


def _fail(name: str, time: str | None = None) -> str:
    attr = f" time='{time}'" if time is not None else ""
    return f"<testcase classname='C' name='{name}'{attr}><failure/></testcase>"


def _skip(name: str) -> str:
    return f"<testcase classname='C' name='{name}'><skipped/></testcase>"


def _by_id(records) -> dict:
    return {record.identifier: record for record in records}


class TestClassify(unittest.TestCase):
    def test_single_outcomes(self) -> None:
        self.assertEqual(classify(["passed"]), STABLE_PASS)
        self.assertEqual(classify(["failed"]), STABLE_FAIL)
        self.assertEqual(classify(["skipped"]), SKIPPED_ONLY)

    def test_all_passes_and_all_failures(self) -> None:
        self.assertEqual(classify(["passed", "passed", "passed"]), STABLE_PASS)
        self.assertEqual(classify(["failed", "failed"]), STABLE_FAIL)

    def test_pass_then_fail_is_newly_regressed(self) -> None:
        self.assertEqual(classify(["passed", "passed", "failed"]), NEWLY_REGRESSED)

    def test_fail_then_pass_is_flaky(self) -> None:
        self.assertEqual(classify(["failed", "passed"]), FLAKY)

    def test_alternating_outcomes_are_flaky(self) -> None:
        self.assertEqual(classify(["passed", "failed", "passed", "failed"]), FLAKY)
        self.assertEqual(classify(["passed", "failed", "failed"]), FLAKY)

    def test_skips_are_ignored_for_classification(self) -> None:
        self.assertEqual(classify(["passed", "skipped", "passed"]), STABLE_PASS)
        self.assertEqual(classify(["skipped", "failed"]), STABLE_FAIL)
        self.assertEqual(classify(["passed", "skipped", "failed"]), NEWLY_REGRESSED)

    def test_empty_sequence_is_skipped_only(self) -> None:
        self.assertEqual(classify([]), SKIPPED_ONLY)

    def test_unknown_status_raises(self) -> None:
        with self.assertRaises(ValueError):
            classify(["passed", "error"])


class TestPercentile(unittest.TestCase):
    def test_empty_is_none(self) -> None:
        self.assertIsNone(percentile_95([]))

    def test_nearest_rank_boundaries(self) -> None:
        self.assertEqual(percentile_95([3.0]), 3.0)
        self.assertEqual(percentile_95([1.0, 2.0]), 2.0)
        # ceil(0.95 * 20) = 19 -> the 19th smallest of 1..20.
        self.assertEqual(percentile_95([float(i) for i in range(20, 0, -1)]), 19.0)
        # ceil(0.95 * 10) = 10 -> the largest of ten values.
        self.assertEqual(percentile_95([float(i) for i in range(1, 11)]), 10.0)

    def test_rejects_bad_values(self) -> None:
        with self.assertRaises(TypeError):
            percentile_95(["1.0"])
        with self.assertRaises(TypeError):
            percentile_95([True])
        with self.assertRaises(ValueError):
            percentile_95([-1.0])
        with self.assertRaises(ValueError):
            percentile_95([float("nan")])
        with self.assertRaises(ValueError):
            percentile_95([float("inf")])


class TestAggregateRuns(unittest.TestCase):
    def test_empty_run_sequence_yields_no_records(self) -> None:
        self.assertEqual(aggregate_runs([]), ())

    def test_run_with_empty_suite_contributes_nothing(self) -> None:
        records = aggregate_runs(["<testsuites/>", _run(_ok("a"))])
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0].runs, 1)

    def test_multi_run_transitions(self) -> None:
        runs = [
            _run(_ok("steady"), _fail("broken"), _ok("flip"), _ok("regress")),
            _run(_ok("steady"), _fail("broken"), _fail("flip"), _ok("regress")),
            _run(_ok("steady"), _fail("broken"), _ok("flip"), _fail("regress")),
        ]
        records = _by_id(aggregate_runs(runs))
        self.assertEqual(records["C.steady"].classification, STABLE_PASS)
        self.assertEqual(records["C.broken"].classification, STABLE_FAIL)
        self.assertEqual(records["C.flip"].classification, FLAKY)
        self.assertEqual(records["C.regress"].classification, NEWLY_REGRESSED)

    def test_exact_counts_and_pass_rate(self) -> None:
        runs = [
            _run(_ok("t")),
            _run(_fail("t")),
            _run(_ok("t")),
            _run(_skip("t")),
        ]
        record = aggregate_runs(runs)[0]
        self.assertEqual(
            (record.runs, record.passes, record.failures, record.skips),
            (4, 2, 1, 1),
        )
        self.assertEqual(record.pass_rate, 0.6667)
        self.assertEqual(record.classification, FLAKY)

    def test_pass_rate_is_zero_when_only_skipped(self) -> None:
        record = aggregate_runs([_run(_skip("t")), _run(_skip("t"))])[0]
        self.assertEqual(record.classification, SKIPPED_ONLY)
        self.assertEqual(record.pass_rate, 0.0)
        self.assertEqual(record.skips, 2)

    def test_test_absent_from_some_runs(self) -> None:
        runs = [_run(_ok("late")), _run(_ok("other")), _run(_fail("late"))]
        record = _by_id(aggregate_runs(runs))["C.late"]
        self.assertEqual(record.runs, 2)
        self.assertEqual(record.classification, NEWLY_REGRESSED)

    def test_duration_p95_from_reported_times(self) -> None:
        runs = [_run(_ok("slow", time=f"{i}.0")) for i in range(1, 21)]
        record = aggregate_runs(runs)[0]
        self.assertEqual(record.duration_p95, 19.0)

    def test_duration_is_none_without_times(self) -> None:
        record = aggregate_runs([_run(_ok("t")), _run(_fail("t"))])[0]
        self.assertIsNone(record.duration_p95)

    def test_invalid_time_attribute_raises(self) -> None:
        with self.assertRaises(ValueError):
            aggregate_runs([_run(_ok("t", time="fast"))])
        with self.assertRaises(ValueError):
            aggregate_runs([_run(_ok("t", time="-1"))])

    def test_malformed_report_raises(self) -> None:
        with self.assertRaises(ValueError):
            aggregate_runs(["<testsuite>"])

    def test_doctype_report_is_rejected(self) -> None:
        bad = '<!DOCTYPE t [<!ENTITY x "y">]><testsuite><testcase name="&x;"/></testsuite>'
        with self.assertRaisesRegex(ValueError, "DOCTYPE"):
            aggregate_runs([_run(_ok("a")), bad])

    def test_type_errors(self) -> None:
        with self.assertRaises(TypeError):
            aggregate_runs("<testsuite/>")
        with self.assertRaises(TypeError):
            aggregate_runs([b"<testsuite/>"])

    def test_triage_order_flakiness_then_failures_then_identifier(self) -> None:
        runs = [
            _run(_ok("a"), _ok("b"), _fail("c"), _ok("d")),
            _run(_fail("a"), _ok("b"), _fail("c"), _fail("d")),
        ]
        order = [record.identifier for record in aggregate_runs(runs)]
        # a: score 0.5; d: 0.5 with 1 failure; b: 0.0 stable pass; c: stable fail.
        self.assertEqual(order, ["C.a", "C.d", "C.c", "C.b"])

    def test_deterministic(self) -> None:
        runs = [_run(_ok("x"), _fail("y")), _run(_fail("x"), _ok("y"))]
        self.assertEqual(aggregate_runs(runs), aggregate_runs(runs))


class TestScoreAndRendering(unittest.TestCase):
    def _record(self, passes: int, failures: int) -> FlakinessRecord:
        return FlakinessRecord(
            identifier="t",
            classification=FLAKY,
            runs=passes + failures,
            passes=passes,
            failures=failures,
            skips=0,
            pass_rate=0.0,
            duration_p95=None,
        )

    def test_flakiness_score(self) -> None:
        self.assertEqual(flakiness_score(self._record(3, 1)), 0.25)
        self.assertEqual(flakiness_score(self._record(2, 2)), 0.5)
        self.assertEqual(flakiness_score(self._record(4, 0)), 0.0)
        self.assertEqual(flakiness_score(self._record(0, 0)), 0.0)

    def test_json_is_sorted_and_exact(self) -> None:
        records = aggregate_runs([_run(_ok("a", "1.5")), _run(_fail("a", "2.5"))])
        text = to_json(records, runs=2)
        self.assertEqual(text, to_json(records, runs=2))
        payload = json.loads(text)
        self.assertEqual(payload["runs"], 2)
        test = payload["tests"][0]
        self.assertEqual(test["identifier"], "C.a")
        self.assertEqual(test["classification"], NEWLY_REGRESSED)
        self.assertEqual(test["pass_rate"], 0.5)
        self.assertEqual(test["duration_p95"], 2.5)
        self.assertEqual(test["flakiness_score"], 0.5)
        self.assertEqual(list(test), sorted(test))

    def test_json_rejects_bad_runs(self) -> None:
        with self.assertRaises(TypeError):
            to_json([], runs=True)
        with self.assertRaises(ValueError):
            to_json([], runs=-1)

    def test_json_empty(self) -> None:
        self.assertEqual(json.loads(to_json([], runs=0)), {"runs": 0, "tests": []})

    def test_markdown_table(self) -> None:
        records = aggregate_runs([_run(_ok("a|b")), _run(_fail("a|b"))])
        text = to_markdown(records)
        lines = text.splitlines()
        self.assertEqual(len(lines), 3)
        self.assertIn("C.a\\|b", lines[2])
        self.assertIn("| newly_regressed |", lines[2])
        self.assertTrue(lines[2].endswith("| 0.5000 | - | 0.5000 |"))

    def test_markdown_empty_has_only_header(self) -> None:
        self.assertEqual(len(to_markdown([]).splitlines()), 2)

    def test_json_and_markdown_keep_triage_order(self) -> None:
        runs = [
            _run(_ok("a"), _ok("b"), _fail("c"), _ok("d")),
            _run(_fail("a"), _ok("b"), _fail("c"), _fail("d")),
        ]
        records = aggregate_runs(runs)
        tests = json.loads(to_json(records, runs=2))["tests"]
        self.assertEqual(
            [test["identifier"] for test in tests],
            ["C.a", "C.d", "C.c", "C.b"],
        )
        rows = to_markdown(records).splitlines()[2:]
        self.assertEqual(
            [row.split("|")[1].strip() for row in rows],
            ["C.a", "C.d", "C.c", "C.b"],
        )

    def test_entity_declaration_without_doctype_is_not_accepted(self) -> None:
        # Entity references only resolve through a DOCTYPE; a bare reference
        # is undefined XML and must be rejected as malformed.
        with self.assertRaises(ValueError):
            aggregate_runs(['<testsuite><testcase name="&xxe;"/></testsuite>'])

    def test_doctype_after_comment_is_rejected(self) -> None:
        bad = (
            "<!-- lead -->\n<!DOCTYPE t [<!ENTITY x SYSTEM 'file:///etc/passwd'>]>"
            '<testsuite><testcase name="&x;"/></testsuite>'
        )
        with self.assertRaisesRegex(ValueError, "DOCTYPE"):
            aggregate_runs([bad])


if __name__ == "__main__":
    unittest.main()
