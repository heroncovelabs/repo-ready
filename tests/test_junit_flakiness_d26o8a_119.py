import json
import unittest

from repo_ready.junit_flakiness_d26o8a_119 import (
    CaseRecord,
    analyze_runs,
    parse_junit_run,
    report_to_json,
    report_to_markdown,
)


def run(*cases: str) -> str:
    return "<testsuites><testsuite>" + "".join(cases) + "</testsuite></testsuites>"


def ok(name: str, time: str = "1.0") -> str:
    return f'<testcase classname="c" name="{name}" time="{time}"/>'


def fail(name: str, time: str = "1.0") -> str:
    return f'<testcase classname="c" name="{name}" time="{time}"><failure/></testcase>'


def skip(name: str) -> str:
    return f'<testcase classname="c" name="{name}"><skipped/></testcase>'


class TestParseJunitRun(unittest.TestCase):
    def test_statuses_and_durations(self) -> None:
        records = parse_junit_run(run(ok("a", "0.5"), fail("b", "2"), skip("c")))
        self.assertEqual(
            records,
            (
                CaseRecord("c.a", "passed", 0.5),
                CaseRecord("c.b", "failed", 2.0),
                CaseRecord("c.c", "skipped", 0.0),
            ),
        )

    def test_error_child_is_failed(self) -> None:
        xml = '<testsuite><testcase name="e"><error/></testcase></testsuite>'
        self.assertEqual(parse_junit_run(xml)[0].status, "failed")

    def test_empty_input_and_empty_suite(self) -> None:
        self.assertEqual(parse_junit_run(""), ())
        self.assertEqual(parse_junit_run("  \n"), ())
        self.assertEqual(parse_junit_run("<testsuites/>"), ())

    def test_doctype_is_rejected(self) -> None:
        xml = (
            '<!DOCTYPE t [<!ENTITY x "y">]>'
            "<testsuite><testcase name='&x;'/></testsuite>"
        )
        with self.assertRaisesRegex(ValueError, "DOCTYPE"):
            parse_junit_run(xml)

    def test_entity_after_comment_is_rejected(self) -> None:
        xml = (
            "<?xml version='1.0'?><!-- c -->"
            '<!DOCTYPE t [<!ENTITY a SYSTEM "file:///etc/passwd">]>'
            "<testsuite/>"
        )
        with self.assertRaisesRegex(ValueError, "DOCTYPE"):
            parse_junit_run(xml)

    def test_malformed_xml_raises_without_content(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            parse_junit_run("<testsuite>secret=hunter2")
        self.assertNotIn("hunter2", str(ctx.exception))

    def test_invalid_time_is_rejected(self) -> None:
        for value in ("abc", "-1", "nan", "inf"):
            xml = f'<testsuite><testcase name="a" time="{value}"/></testsuite>'
            with self.assertRaises(ValueError):
                parse_junit_run(xml)

    def test_non_string_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_junit_run(b"<testsuite/>")  # type: ignore[arg-type]


class TestAnalyzeRuns(unittest.TestCase):
    def classify(self, *runs: str) -> dict[str, str | None]:
        report = analyze_runs(list(runs))
        return {h.identifier: h.classification for h in report.histories}

    def test_stable_pass_and_stable_fail(self) -> None:
        result = self.classify(run(ok("a"), fail("b")), run(ok("a"), fail("b")))
        self.assertEqual(result, {"c.a": "stable_pass", "c.b": "stable_fail"})

    def test_newly_regressed_after_passing_history(self) -> None:
        result = self.classify(
            run(ok("a")), run(ok("a")), run(fail("a"))
        )
        self.assertEqual(result, {"c.a": "newly_regressed"})

    def test_single_failing_run_is_stable_fail(self) -> None:
        self.assertEqual(self.classify(run(fail("a"))), {"c.a": "stable_fail"})

    def test_flaky_when_recovering_or_alternating(self) -> None:
        result = self.classify(
            run(fail("a"), ok("b")),
            run(ok("a"), fail("b")),
            run(fail("a"), ok("b")),
        )
        self.assertEqual(result, {"c.a": "flaky", "c.b": "flaky"})

    def test_recovery_after_failure_is_flaky_not_regressed(self) -> None:
        result = self.classify(run(fail("a")), run(ok("a")))
        self.assertEqual(result, {"c.a": "flaky"})

    def test_skipped_runs_do_not_count(self) -> None:
        report = analyze_runs([run(ok("a")), run(skip("a")), run(ok("a"))])
        history = report.histories[0]
        self.assertEqual(
            (history.runs, history.passed, history.failed, history.skipped),
            (3, 2, 0, 1),
        )
        self.assertEqual(history.classification, "stable_pass")
        self.assertEqual(history.pass_rate, 1.0)

    def test_skipped_then_failed_is_single_executed_run(self) -> None:
        result = self.classify(run(skip("a")), run(fail("a")))
        self.assertEqual(result, {"c.a": "stable_fail"})

    def test_test_skipped_in_every_run_is_unclassified(self) -> None:
        report = analyze_runs([run(skip("a")), run(skip("a"))])
        history = report.histories[0]
        self.assertIsNone(history.classification)
        self.assertIsNone(history.pass_rate)
        self.assertIsNone(history.duration_p95)
        self.assertEqual(report.unclassified, ("c.a",))

    def test_pass_rate_and_flakiness_exact(self) -> None:
        runs = [run(ok("a")), run(fail("a")), run(ok("a")), run(ok("a"))]
        history = analyze_runs(runs).histories[0]
        self.assertEqual(history.pass_rate, 0.75)
        self.assertEqual(history.flakiness, 0.5)
        self.assertEqual((history.passed, history.failed), (3, 1))

    def test_even_split_has_maximum_flakiness(self) -> None:
        history = analyze_runs([run(ok("a")), run(fail("a"))]).histories[0]
        self.assertEqual(history.pass_rate, 0.5)
        self.assertEqual(history.flakiness, 1.0)

    def test_duration_p95_nearest_rank(self) -> None:
        durations = [str(v) for v in range(1, 21)]
        runs = [run(ok("a", d)) for d in durations]
        history = analyze_runs(runs).histories[0]
        self.assertEqual(history.duration_p95, 19.0)

    def test_duration_p95_ignores_skipped_runs(self) -> None:
        history = analyze_runs(
            [run(ok("a", "4")), run(skip("a")), run(ok("a", "2"))]
        ).histories[0]
        self.assertEqual(history.duration_p95, 4.0)

    def test_histories_sorted_by_identifier(self) -> None:
        report = analyze_runs([run(ok("z"), ok("a"), ok("m"))])
        self.assertEqual(
            [h.identifier for h in report.histories], ["c.a", "c.m", "c.z"]
        )

    def test_test_absent_from_some_runs(self) -> None:
        history = analyze_runs([run(ok("a")), run(), run(fail("a"))]).histories[0]
        self.assertEqual(history.runs, 2)
        self.assertEqual(history.classification, "newly_regressed")

    def test_empty_suites_in_all_runs(self) -> None:
        report = analyze_runs(["<testsuites/>", ""])
        self.assertEqual(report.runs, 2)
        self.assertEqual(report.histories, ())

    def test_identifiers_with_rejects_unknown_class(self) -> None:
        report = analyze_runs([run(ok("a"))])
        with self.assertRaises(ValueError):
            report.identifiers_with("bogus")

    def test_no_runs_raises(self) -> None:
        with self.assertRaises(ValueError):
            analyze_runs([])

    def test_bad_input_types_raise(self) -> None:
        with self.assertRaises(TypeError):
            analyze_runs(run(ok("a")))  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            analyze_runs([b"<testsuite/>"])  # type: ignore[list-item]

    def test_doctype_in_any_run_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "DOCTYPE"):
            analyze_runs([run(ok("a")), "<!DOCTYPE t><testsuite/>"])


class TestRendering(unittest.TestCase):
    def report(self):
        return analyze_runs(
            [
                run(ok("stable"), fail("bad"), fail("flip"), ok("reg")),
                run(ok("stable"), fail("bad"), ok("flip"), ok("reg")),
                run(ok("stable"), fail("bad"), fail("flip"), fail("reg")),
            ]
        )

    def test_json_is_sorted_and_exact(self) -> None:
        data = json.loads(report_to_json(self.report()))
        self.assertEqual(data["runs"], 3)
        self.assertEqual(
            data["classifications"],
            {
                "stable_pass": ["c.stable"],
                "stable_fail": ["c.bad"],
                "flaky": ["c.flip"],
                "newly_regressed": ["c.reg"],
            },
        )
        flip = next(t for t in data["tests"] if t["identifier"] == "c.flip")
        self.assertEqual(flip["pass_rate"], 0.3333)
        self.assertEqual(flip["flakiness"], 0.6667)

    def test_json_is_deterministic(self) -> None:
        self.assertEqual(report_to_json(self.report()), report_to_json(self.report()))
        self.assertTrue(report_to_json(self.report()).endswith("\n"))

    def test_markdown_ranks_by_flakiness_then_failures(self) -> None:
        markdown = report_to_markdown(self.report())
        rows = [line for line in markdown.splitlines() if line.startswith("| ") and
                line[2:3].isdigit()]
        self.assertEqual(len(rows), 4)
        self.assertIn("| 1 | c.flip | flaky |", rows[0])
        self.assertIn("| 2 | c.reg | newly_regressed |", rows[1])
        self.assertIn("| 3 | c.bad | stable_fail |", rows[2])
        self.assertIn("| 4 | c.stable | stable_pass |", rows[3])

    def test_markdown_excludes_unclassified(self) -> None:
        markdown = report_to_markdown(analyze_runs([run(skip("a"))]))
        self.assertNotIn("c.a", markdown)


if __name__ == "__main__":
    unittest.main()
