from __future__ import annotations

import json
import unittest

from repo_ready.junit_flakiness_d26o8a_043 import (
    FLAKY,
    NEWLY_REGRESSED,
    SKIPPED_ONLY,
    STABLE_FAIL,
    STABLE_PASS,
    analyze_runs,
    parse_run_xml,
    report_to_json,
    report_to_markdown,
)


def suite(*cases: str) -> str:
    return "<testsuite>" + "".join(cases) + "</testsuite>"


def case(name: str, status: str = "pass", time: str | None = None) -> str:
    attr = f' time="{time}"' if time is not None else ""
    head = f'<testcase classname="pkg" name="{name}"{attr}'
    if status == "pass":
        return head + "/>"
    if status == "skip":
        return head + "><skipped/></testcase>"
    return head + "><failure/></testcase>"


def by_id(report, identifier):
    return next(t for t in report.tests if t.identifier == identifier)


class TestParseRunXml(unittest.TestCase):
    def test_statuses_and_durations(self) -> None:
        results = parse_run_xml(
            suite(case("a", time="0.5"), case("b", "fail", "1.25"), case("c", "skip"))
        )
        self.assertEqual(
            [(r.identifier, r.status, r.duration) for r in results],
            [
                ("pkg.a", "passed", 0.5),
                ("pkg.b", "failed", 1.25),
                ("pkg.c", "skipped", 0.0),
            ],
        )

    def test_empty_and_whitespace_input(self) -> None:
        self.assertEqual(parse_run_xml(""), ())
        self.assertEqual(parse_run_xml("  \n"), ())
        self.assertEqual(parse_run_xml("<testsuites/>"), ())

    def test_doctype_and_entity_rejected(self) -> None:
        bad = [
            '<!DOCTYPE t [<!ENTITY x SYSTEM "file:///etc/passwd">]>'
            "<testsuite><testcase name='&x;'/></testsuite>",
            '<testsuite><!ENTITY x "y"><testcase name="a"/></testsuite>',
        ]
        for text in bad:
            with self.assertRaises(ValueError) as ctx:
                parse_run_xml(text)
            self.assertNotIn("passwd", str(ctx.exception))

    def test_malformed_xml_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_run_xml("<testsuite><testcase></testsuite>")

    def test_bad_time_rejected(self) -> None:
        for value in ("abc", "-1", "nan", "inf"):
            with self.assertRaises(ValueError):
                parse_run_xml(suite(case("a", time=value)))

    def test_non_string_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_run_xml(b"<testsuite/>")  # type: ignore[arg-type]


class TestAnalyzeRuns(unittest.TestCase):
    def test_multi_run_transitions(self) -> None:
        runs = [
            ("r1", suite(case("steady"), case("broken"), case("wobbly"), case("bad", "fail"))),
            ("r2", suite(case("steady"), case("broken", "fail"), case("wobbly", "fail"), case("bad", "fail"))),
            ("r3", suite(case("steady"), case("broken", "fail"), case("wobbly"), case("bad", "fail"))),
            ("r4", suite(case("steady"), case("broken", "fail"), case("wobbly", "fail"), case("bad", "fail"))),
        ]
        report = analyze_runs(runs)
        self.assertEqual(report.run_ids, ("r1", "r2", "r3", "r4"))

        steady = by_id(report, "pkg.steady")
        self.assertEqual(steady.classification, STABLE_PASS)
        self.assertEqual(steady.pass_rate, 1.0)
        self.assertEqual(steady.flakiness, 0.0)

        broken = by_id(report, "pkg.broken")
        self.assertEqual(broken.classification, NEWLY_REGRESSED)
        self.assertEqual((broken.passed, broken.failed), (1, 3))
        self.assertEqual(broken.pass_rate, 0.25)
        self.assertEqual(broken.flip_count, 1)
        self.assertEqual(broken.flakiness, 1 / 3)

        wobbly = by_id(report, "pkg.wobbly")
        self.assertEqual(wobbly.classification, FLAKY)
        self.assertEqual(wobbly.flip_count, 3)
        self.assertEqual(wobbly.flakiness, 1.0)
        self.assertEqual(wobbly.pass_rate, 0.5)

        bad = by_id(report, "pkg.bad")
        self.assertEqual(bad.classification, STABLE_FAIL)
        self.assertEqual(bad.pass_rate, 0.0)

    def test_ranking_by_flakiness_then_failures(self) -> None:
        runs = [
            ("r1", suite(case("a"), case("b", "fail"), case("c", "fail"))),
            ("r2", suite(case("a", "fail"), case("b", "fail"), case("c"))),
        ]
        report = analyze_runs(runs)
        self.assertEqual(
            [t.identifier for t in report.tests], ["pkg.a", "pkg.c", "pkg.b"]
        )
        self.assertEqual(by_id(report, "pkg.a").classification, NEWLY_REGRESSED)
        self.assertEqual(by_id(report, "pkg.c").classification, FLAKY)

    def test_skipped_runs_do_not_count_as_passes(self) -> None:
        runs = [
            ("r1", suite(case("t", "skip"))),
            ("r2", suite(case("t"))),
            ("r3", suite(case("t", "fail"))),
        ]
        test = by_id(analyze_runs(runs), "pkg.t")
        self.assertEqual(test.classification, NEWLY_REGRESSED)
        self.assertEqual((test.passed, test.failed, test.skipped), (1, 1, 1))
        self.assertEqual(test.runs_observed, 3)
        self.assertEqual(test.flip_count, 1)
        self.assertEqual(test.flakiness, 1.0)

    def test_only_skipped_is_skipped_only(self) -> None:
        runs = [("r1", suite(case("t", "skip"))), ("r2", suite(case("t", "skip")))]
        test = by_id(analyze_runs(runs), "pkg.t")
        self.assertEqual(test.classification, SKIPPED_ONLY)
        self.assertIsNone(test.pass_rate)
        self.assertEqual(test.flakiness, 0.0)

    def test_single_failing_run_is_stable_fail(self) -> None:
        test = by_id(analyze_runs([("r1", suite(case("t", "fail")))]), "pkg.t")
        self.assertEqual(test.classification, STABLE_FAIL)

    def test_p95_nearest_rank(self) -> None:
        times = ["1", "2", "3", "4", "5", "6", "7", "8", "9", "10"]
        runs = [("r%d" % i, suite(case("t", time=t))) for i, t in enumerate(times)]
        self.assertEqual(by_id(analyze_runs(runs), "pkg.t").duration_p95, 10.0)

    def test_p95_small_sample(self) -> None:
        runs = [("r1", suite(case("t", time="0.2"))), ("r2", suite(case("t", time="0.7")))]
        self.assertEqual(by_id(analyze_runs(runs), "pkg.t").duration_p95, 0.7)

    def test_empty_runs(self) -> None:
        report = analyze_runs([])
        self.assertEqual(report.tests, ())
        self.assertEqual(report.run_ids, ())
        self.assertEqual(report.counts()[STABLE_PASS], 0)

    def test_empty_suite_run_contributes_nothing(self) -> None:
        report = analyze_runs([("r1", "<testsuites/>"), ("r2", suite(case("t")))])
        self.assertEqual(len(report.tests), 1)
        self.assertEqual(report.tests[0].runs_observed, 1)

    def test_counts(self) -> None:
        runs = [
            ("r1", suite(case("a"), case("b", "fail"), case("c"))),
            ("r2", suite(case("a"), case("b", "fail"), case("c", "fail"))),
        ]
        counts = analyze_runs(runs).counts()
        self.assertEqual(counts[STABLE_PASS], 1)
        self.assertEqual(counts[STABLE_FAIL], 1)
        self.assertEqual(counts[NEWLY_REGRESSED], 1)
        self.assertEqual(counts[FLAKY], 0)

    def test_duplicate_case_in_one_run_merged(self) -> None:
        runs = [("r1", suite(case("t", "fail"), case("t")))]
        test = by_id(analyze_runs(runs), "pkg.t")
        self.assertEqual((test.passed, test.failed, test.runs_observed), (0, 1, 1))

    def test_invalid_runs_rejected(self) -> None:
        with self.assertRaises(TypeError):
            analyze_runs("r1")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            analyze_runs([("r1", b"<x/>")])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            analyze_runs([["r1", "<testsuite/>"]])  # type: ignore[list-item]
        with self.assertRaises(ValueError):
            analyze_runs([(" ", "<testsuite/>")])
        with self.assertRaises(ValueError):
            analyze_runs([("r1", "<testsuite/>"), ("r1", "<testsuite/>")])
        with self.assertRaises(ValueError):
            analyze_runs([("r1", '<!DOCTYPE t [<!ENTITY e "x">]><testsuite/>')])

    def test_deterministic_output(self) -> None:
        runs = [
            ("r1", suite(case("a"), case("b", "fail"))),
            ("r2", suite(case("a", "fail"), case("b"))),
        ]
        first = analyze_runs(runs)
        second = analyze_runs(runs)
        self.assertEqual(report_to_json(first), report_to_json(second))
        self.assertEqual(report_to_markdown(first), report_to_markdown(second))


class TestRendering(unittest.TestCase):
    def setUp(self) -> None:
        self.report = analyze_runs(
            [
                ("r1", suite(case("a"), case("b", "fail"))),
                ("r2", suite(case("a", "fail"), case("b"))),
            ]
        )

    def test_json_is_sorted_and_parseable(self) -> None:
        text = report_to_json(self.report)
        data = json.loads(text)
        self.assertEqual(data["run_ids"], ["r1", "r2"])
        self.assertEqual(data["counts"][FLAKY], 1)
        self.assertEqual(data["counts"][NEWLY_REGRESSED], 1)
        self.assertEqual(data["tests"][0]["identifier"], "pkg.a")
        self.assertEqual(data["tests"][0]["pass_rate"], 0.5)
        self.assertEqual(list(data["tests"][0]), sorted(data["tests"][0]))

    def test_markdown_table_ranked(self) -> None:
        lines = report_to_markdown(self.report).splitlines()
        self.assertEqual(len(lines), 2 + 2)
        self.assertIn("| 1 | pkg.a |", lines[2])
        self.assertIn("| 2 | pkg.b |", lines[3])
        self.assertIn("0.5000", lines[2])


if __name__ == "__main__":
    unittest.main()
