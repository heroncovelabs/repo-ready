import json
import unittest

from repo_ready.junit_flakiness_d25o5_195 import (
    FLAKY,
    NEWLY_REGRESSED,
    STABLE_FAIL,
    STABLE_PASS,
    aggregate_runs,
    parse_junit_cases,
    to_json,
    to_markdown,
)


def suite(*cases: str) -> str:
    return "<testsuites><testsuite>" + "".join(cases) + "</testsuite></testsuites>"


def ok(name: str, time: str = "1.0") -> str:
    return f'<testcase classname="pkg" name="{name}" time="{time}"/>'


def bad(name: str, time: str = "1.0") -> str:
    return f'<testcase classname="pkg" name="{name}" time="{time}"><failure/></testcase>'


def skip(name: str) -> str:
    return f'<testcase classname="pkg" name="{name}"><skipped/></testcase>'


class TestParseJunitCases(unittest.TestCase):
    def test_statuses_and_durations(self) -> None:
        cases = parse_junit_cases(suite(ok("a", "0.5"), bad("b", "2"), skip("c")))
        self.assertEqual(
            [(c.identifier, c.status, c.duration) for c in cases],
            [
                ("pkg.a", "passed", 0.5),
                ("pkg.b", "failed", 2.0),
                ("pkg.c", "skipped", 0.0),
            ],
        )

    def test_empty_suite_and_blank_input(self) -> None:
        self.assertEqual(parse_junit_cases("<testsuites/>"), ())
        self.assertEqual(parse_junit_cases("  \n"), ())

    def test_doctype_is_rejected(self) -> None:
        xml = '<!DOCTYPE t [<!ENTITY x "y">]><testsuite><testcase name="&x;"/></testsuite>'
        with self.assertRaisesRegex(ValueError, "DOCTYPE or ENTITY"):
            parse_junit_cases(xml)

    def test_entity_declaration_is_rejected_after_prolog(self) -> None:
        xml = (
            '<?xml version="1.0"?>\n<!-- c -->\n'
            '<!ENTITY x SYSTEM "file:///etc/passwd">\n<testsuite/>'
        )
        with self.assertRaisesRegex(ValueError, "DOCTYPE or ENTITY"):
            parse_junit_cases(xml)

    def test_malformed_xml_and_bad_time(self) -> None:
        with self.assertRaisesRegex(ValueError, "malformed"):
            parse_junit_cases("<testsuite>")
        with self.assertRaisesRegex(ValueError, "invalid"):
            parse_junit_cases(suite('<testcase name="a" time="soon"/>'))
        with self.assertRaisesRegex(ValueError, "finite and non-negative"):
            parse_junit_cases(suite('<testcase name="a" time="-1"/>'))

    def test_non_string_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_junit_cases(b"<testsuite/>")  # type: ignore[arg-type]


class TestAggregateClassification(unittest.TestCase):
    def test_flaky_pass_fail_pass(self) -> None:
        report = aggregate_runs(
            [
                ("r1", suite(ok("t"))),
                ("r2", suite(bad("t"))),
                ("r3", suite(ok("t"))),
            ]
        )
        (test,) = report.tests
        self.assertEqual(test.classification, FLAKY)
        self.assertEqual(test.statuses, ("passed", "failed", "passed"))
        self.assertEqual((test.executed, test.passed, test.failed), (3, 2, 1))
        self.assertEqual(test.pass_rate, 0.6667)
        self.assertEqual(test.transitions, 2)

    def test_newly_regressed_pass_then_fail(self) -> None:
        report = aggregate_runs(
            [
                ("r1", suite(ok("t"))),
                ("r2", suite(ok("t"))),
                ("r3", suite(bad("t"))),
                ("r4", suite(bad("t"))),
            ]
        )
        test = report.tests[0]
        self.assertEqual(test.classification, NEWLY_REGRESSED)
        self.assertEqual(test.pass_rate, 0.5)
        self.assertEqual(test.transitions, 1)

    def test_fail_then_pass_is_flaky_not_regressed(self) -> None:
        report = aggregate_runs([("r1", suite(bad("t"))), ("r2", suite(ok("t")))])
        self.assertEqual(report.tests[0].classification, FLAKY)

    def test_stable_pass_and_stable_fail(self) -> None:
        report = aggregate_runs(
            [
                ("r1", suite(ok("good"), bad("broken"))),
                ("r2", suite(ok("good"), bad("broken"))),
            ]
        )
        by_name = {t.identifier: t for t in report.tests}
        self.assertEqual(by_name["pkg.good"].classification, STABLE_PASS)
        self.assertEqual(by_name["pkg.good"].pass_rate, 1.0)
        self.assertEqual(by_name["pkg.broken"].classification, STABLE_FAIL)
        self.assertEqual(by_name["pkg.broken"].pass_rate, 0.0)

    def test_failure_wins_within_one_run(self) -> None:
        report = aggregate_runs([("r1", suite(ok("t"), bad("t")))])
        self.assertEqual(report.tests[0].statuses, ("failed",))

    def test_duplicate_entries_sum_durations_within_run(self) -> None:
        report = aggregate_runs([("r1", suite(ok("t", "1.5"), ok("t", "0.5")))])
        self.assertEqual(report.tests[0].duration_p95, 2.0)


class TestSkippedAndEmpty(unittest.TestCase):
    def test_skipped_runs_are_not_executed(self) -> None:
        report = aggregate_runs(
            [
                ("r1", suite(skip("t"))),
                ("r2", suite(ok("t"))),
            ]
        )
        test = report.tests[0]
        self.assertEqual(test.statuses, ("passed",))
        self.assertEqual(test.executed, 1)
        self.assertEqual(test.classification, STABLE_PASS)
        self.assertEqual(report.skipped_only, ())

    def test_test_skipped_everywhere_is_listed_only_as_skipped(self) -> None:
        report = aggregate_runs([("r1", suite(skip("z"))), ("r2", suite(skip("z")))])
        self.assertEqual(report.tests, ())
        self.assertEqual(report.skipped_only, ("pkg.z",))

    def test_no_runs_gives_empty_report(self) -> None:
        report = aggregate_runs([])
        self.assertEqual(report.runs, ())
        self.assertEqual(report.tests, ())
        self.assertEqual(report.skipped_only, ())

    def test_empty_suite_run_contributes_nothing(self) -> None:
        report = aggregate_runs([("r1", "<testsuites/>"), ("r2", suite(bad("t")))])
        self.assertEqual(report.runs, ("r1", "r2"))
        self.assertEqual(report.tests[0].executed, 1)
        self.assertEqual(report.tests[0].classification, STABLE_FAIL)


class TestValidationAndP95(unittest.TestCase):
    def test_p95_nearest_rank(self) -> None:
        runs = [
            (f"r{i}", suite(ok("t", str(i)))) for i in range(1, 5)
        ]
        self.assertEqual(aggregate_runs(runs).tests[0].duration_p95, 4.0)

    def test_p95_of_twenty_runs_is_nineteenth_value(self) -> None:
        runs = [(f"r{i:02d}", suite(ok("t", str(i)))) for i in range(1, 21)]
        self.assertEqual(aggregate_runs(runs).tests[0].duration_p95, 19.0)

    def test_empty_run_id_rejected(self) -> None:
        with self.assertRaises(ValueError):
            aggregate_runs([("  ", suite(ok("t")))])

    def test_duplicate_run_id_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "duplicate"):
            aggregate_runs([("r1", suite(ok("t"))), ("r1", suite(ok("t")))])

    def test_malformed_pair_rejected(self) -> None:
        with self.assertRaises(TypeError):
            aggregate_runs([("r1",)])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            aggregate_runs("not-a-sequence")  # type: ignore[arg-type]

    def test_entity_payload_in_run_is_rejected(self) -> None:
        bomb = '<!DOCTYPE t [<!ENTITY a "x">]><testsuite/>'
        with self.assertRaisesRegex(ValueError, "DOCTYPE or ENTITY"):
            aggregate_runs([("r1", bomb)])


class TestRankingAndRendering(unittest.TestCase):
    def setUp(self) -> None:
        self.report = aggregate_runs(
            [
                ("r1", suite(ok("steady"), bad("hard"), ok("wobble"))),
                ("r2", suite(ok("steady"), bad("hard"), bad("wobble"))),
                ("r3", suite(ok("steady"), bad("hard"), ok("wobble"))),
            ]
        )

    def test_ranking_by_transitions_then_failures(self) -> None:
        self.assertEqual(
            [t.identifier for t in self.report.tests],
            ["pkg.wobble", "pkg.hard", "pkg.steady"],
        )
        self.assertEqual(self.report.tests[0].classification, FLAKY)
        self.assertEqual(self.report.tests[1].classification, STABLE_FAIL)

    def test_json_is_deterministic_and_parseable(self) -> None:
        text = to_json(self.report)
        self.assertEqual(text, to_json(self.report))
        data = json.loads(text)
        self.assertEqual(data["runs"], ["r1", "r2", "r3"])
        self.assertEqual(data["tests"][0]["identifier"], "pkg.wobble")
        self.assertEqual(data["tests"][0]["pass_rate"], 0.6667)
        self.assertEqual(text, json.dumps(data, indent=2, sort_keys=True) + "\n")

    def test_markdown_table_rows_in_rank_order(self) -> None:
        lines = to_markdown(self.report).splitlines()
        self.assertEqual(len(lines), 2 + 3)
        self.assertIn("| 1 | pkg.wobble | flaky | 0.6667 | 1 | 3 | 1.000000 |", lines[2])
        self.assertIn("| 2 | pkg.hard | stable_fail | 0.0000 | 3 | 3 | 1.000000 |", lines[3])

    def test_markdown_lists_skipped_only(self) -> None:
        report = aggregate_runs([("r1", suite(skip("z")))])
        self.assertIn("Skipped only: pkg.z", to_markdown(report))


if __name__ == "__main__":
    unittest.main()
