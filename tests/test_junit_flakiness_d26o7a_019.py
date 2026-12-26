import json
import unittest

from repo_ready.junit_flakiness_d26o7a_019 import (
    FLAKY,
    NEWLY_REGRESSED,
    STABLE_FAIL,
    STABLE_PASS,
    CaseResult,
    JUnitFlakinessError,
    aggregate_runs,
    aggregate_xml_reports,
    parse_junit_xml,
    to_json,
    to_markdown,
)


def _suite(*cases: str) -> str:
    return '<?xml version="1.0"?>\n<testsuites><testsuite name="s">' + "".join(
        cases
    ) + "</testsuite></testsuites>"


def _pass(name: str, time: str = "1.0") -> str:
    return f'<testcase classname="pkg" name="{name}" time="{time}"/>'


def _fail(name: str, time: str = "1.0") -> str:
    return (
        f'<testcase classname="pkg" name="{name}" time="{time}">'
        '<failure message="x"/></testcase>'
    )


def _skip(name: str) -> str:
    return f'<testcase classname="pkg" name="{name}"><skipped/></testcase>'


def _run(*outcomes: tuple[str, str]) -> list[CaseResult]:
    """Build a run from (name, status) pairs with 1.0s durations."""
    return [
        CaseResult(identifier=f"pkg.{name}", status=status, duration=1.0)
        for name, status in outcomes
    ]


def _by_id(report):
    return {t.identifier: t for t in report.tests}


class TestXmlParsing(unittest.TestCase):
    def test_parses_testsuites_with_statuses_and_durations(self) -> None:
        xml = _suite(_pass("ok", "0.5"), _fail("bad", "2.25"), _skip("skip"))
        cases = parse_junit_xml(xml)
        self.assertEqual(
            [(c.identifier, c.status, c.duration) for c in cases],
            [
                ("pkg.ok", "passed", 0.5),
                ("pkg.bad", "failed", 2.25),
                ("pkg.skip", "skipped", 0.0),
            ],
        )

    def test_rejects_doctype_before_parsing(self) -> None:
        xml = '<!DOCTYPE testsuites><testsuites><testsuite/></testsuites>'
        with self.assertRaises(JUnitFlakinessError):
            parse_junit_xml(xml)

    def test_rejects_entity_declaration_in_internal_subset(self) -> None:
        xml = (
            '<?xml version="1.0"?>\n'
            '<!DOCTYPE testsuites [<!ENTITY boom "AAAA">]>\n'
            '<testsuites><testsuite name="&boom;"/></testsuites>'
        )
        with self.assertRaises(JUnitFlakinessError) as ctx:
            parse_junit_xml(xml)
        self.assertNotIn("AAAA", str(ctx.exception))

    def test_rejects_external_entity_payload(self) -> None:
        xml = (
            '<!DOCTYPE r [<!ENTITY x SYSTEM "file:///etc/passwd">]>'
            "<testsuites>&x;</testsuites>"
        )
        with self.assertRaises(JUnitFlakinessError):
            parse_junit_xml(xml)

    def test_rejects_lowercase_doctype_and_entity(self) -> None:
        with self.assertRaises(JUnitFlakinessError):
            parse_junit_xml("<!doctype testsuites><testsuites/>")
        with self.assertRaises(JUnitFlakinessError):
            parse_junit_xml("<testsuites><!ENTITY a 'b'><testsuite/></testsuites>")

    def test_rejects_malformed_and_wrong_root(self) -> None:
        with self.assertRaises(JUnitFlakinessError):
            parse_junit_xml("<testsuites><testsuite>")
        with self.assertRaises(JUnitFlakinessError):
            parse_junit_xml("<report/>")
        with self.assertRaises(JUnitFlakinessError):
            parse_junit_xml("   ")

    def test_rejects_non_string_input(self) -> None:
        with self.assertRaises(TypeError):
            parse_junit_xml(b"<testsuites/>")  # type: ignore[arg-type]


class TestMultiRunTransitions(unittest.TestCase):
    def test_stable_pass_and_stable_fail(self) -> None:
        report = aggregate_runs(
            [
                _run(("a", "passed"), ("b", "failed")),
                _run(("a", "passed"), ("b", "failed")),
                _run(("a", "passed"), ("b", "failed")),
            ]
        )
        tests = _by_id(report)
        self.assertEqual(tests["pkg.a"].classification, STABLE_PASS)
        self.assertEqual(tests["pkg.b"].classification, STABLE_FAIL)
        self.assertEqual(tests["pkg.a"].flakiness_score, 0.0)
        self.assertEqual(tests["pkg.b"].pass_rate, 0.0)

    def test_pass_then_fail_is_newly_regressed(self) -> None:
        report = aggregate_runs(
            [_run(("a", "passed")), _run(("a", "passed")), _run(("a", "failed"))]
        )
        self.assertEqual(_by_id(report)["pkg.a"].classification, NEWLY_REGRESSED)

    def test_single_failing_run_is_stable_fail_not_regression(self) -> None:
        report = aggregate_runs([_run(("a", "failed"))])
        self.assertEqual(_by_id(report)["pkg.a"].classification, STABLE_FAIL)

    def test_pass_fail_pass_is_flaky_with_exact_rates(self) -> None:
        report = aggregate_runs(
            [_run(("a", "passed")), _run(("a", "failed")), _run(("a", "passed"))]
        )
        test = _by_id(report)["pkg.a"]
        self.assertEqual(test.classification, FLAKY)
        self.assertEqual((test.executions, test.passes, test.failures), (3, 2, 1))
        self.assertEqual(test.pass_rate, 2 / 3)
        self.assertEqual(test.flakiness_score, 1.0)

    def test_recovery_after_failure_is_flaky_not_regressed(self) -> None:
        report = aggregate_runs(
            [_run(("a", "failed")), _run(("a", "passed")), _run(("a", "passed"))]
        )
        test = _by_id(report)["pkg.a"]
        self.assertEqual(test.classification, FLAKY)
        self.assertEqual(test.flakiness_score, 0.5)

    def test_regression_after_flake_is_flaky(self) -> None:
        report = aggregate_runs(
            [_run(("a", "passed")), _run(("a", "failed")), _run(("a", "passed")),
             _run(("a", "failed"))]
        )
        self.assertEqual(_by_id(report)["pkg.a"].classification, FLAKY)

    def test_absent_test_contributes_no_outcome(self) -> None:
        report = aggregate_runs(
            [_run(("a", "failed")), _run(("b", "passed")), _run(("a", "passed"))]
        )
        test = _by_id(report)["pkg.a"]
        self.assertEqual(test.executions, 2)
        self.assertEqual(test.classification, FLAKY)

    def test_run_order_matters_for_regression(self) -> None:
        newest_first = aggregate_runs(
            [_run(("a", "failed")), _run(("a", "passed")), _run(("a", "passed"))]
        )
        oldest_first = aggregate_runs(
            [_run(("a", "passed")), _run(("a", "passed")), _run(("a", "failed"))]
        )
        self.assertEqual(_by_id(newest_first)["pkg.a"].classification, FLAKY)
        self.assertEqual(_by_id(oldest_first)["pkg.a"].classification, NEWLY_REGRESSED)

    def test_duration_p95_nearest_rank(self) -> None:
        runs = [
            [CaseResult("pkg.a", "passed", float(i))] for i in range(1, 21)
        ]
        test = _by_id(aggregate_runs(runs))["pkg.a"]
        self.assertEqual(test.duration_p95, 19.0)

    def test_aggregate_xml_reports_end_to_end(self) -> None:
        report = aggregate_xml_reports(
            [_suite(_pass("a")), _suite(_fail("a", "3.0")), _suite(_pass("a", "2.0"))]
        )
        test = _by_id(report)["pkg.a"]
        self.assertEqual(test.classification, FLAKY)
        self.assertEqual(test.duration_p95, 3.0)
        self.assertEqual(report.run_count, 3)


class TestSkippedAndEmpty(unittest.TestCase):
    def test_skipped_outcomes_excluded_from_rate_and_counted(self) -> None:
        report = aggregate_runs(
            [_run(("a", "passed")), _run(("a", "skipped")), _run(("a", "passed"))]
        )
        test = _by_id(report)["pkg.a"]
        self.assertEqual(test.classification, STABLE_PASS)
        self.assertEqual(test.executions, 2)
        self.assertEqual(test.pass_rate, 1.0)
        self.assertEqual(test.skipped, 1)

    def test_skipped_only_test_is_reported_separately(self) -> None:
        report = aggregate_runs([_run(("a", "skipped")), _run(("a", "skipped"))])
        self.assertEqual(report.tests, ())
        self.assertEqual(report.skipped_only, ("pkg.a",))

    def test_skipped_xml_case_is_not_failure(self) -> None:
        report = aggregate_xml_reports([_suite(_skip("a")), _suite(_pass("a"))])
        test = _by_id(report)["pkg.a"]
        self.assertEqual(test.classification, STABLE_PASS)
        self.assertEqual(test.skipped, 1)

    def test_duplicate_identifier_in_one_run_fail_wins(self) -> None:
        report = aggregate_xml_reports([_suite(_pass("a"), _fail("a")), _suite(_pass("a"))])
        self.assertEqual(_by_id(report)["pkg.a"].classification, FLAKY)

    def test_empty_suites_and_no_runs(self) -> None:
        report = aggregate_xml_reports(["<testsuites/>", "<testsuites><testsuite/></testsuites>"])
        self.assertEqual(report.run_count, 2)
        self.assertEqual(report.tests, ())
        self.assertEqual(report.skipped_only, ())
        self.assertEqual(aggregate_runs([]).run_count, 0)

    def test_invalid_time_rejected(self) -> None:
        with self.assertRaises(JUnitFlakinessError):
            parse_junit_xml(_suite('<testcase name="a" time="nan"/>'))
        with self.assertRaises(JUnitFlakinessError):
            parse_junit_xml(_suite('<testcase name="a" time="-1"/>'))


class TestDeterministicRendering(unittest.TestCase):
    def _report(self):
        return aggregate_runs(
            [
                _run(("steady", "passed"), ("flip", "passed"), ("broken", "failed"),
                     ("reg", "passed")),
                _run(("steady", "passed"), ("flip", "failed"), ("broken", "failed"),
                     ("reg", "passed")),
                _run(("steady", "passed"), ("flip", "passed"), ("broken", "failed"),
                     ("reg", "failed")),
            ]
        )

    def test_json_is_sorted_and_stable(self) -> None:
        first = to_json(self._report())
        self.assertEqual(first, to_json(self._report()))
        data = json.loads(first)
        self.assertEqual(list(data), sorted(data))
        self.assertEqual(
            data["classifications"],
            {
                "stable_pass": ["pkg.steady"],
                "stable_fail": ["pkg.broken"],
                "flaky": ["pkg.flip"],
                "newly_regressed": ["pkg.reg"],
            },
        )

    def test_ranking_flakiness_then_failures(self) -> None:
        ids = [t.identifier for t in self._report().tests]
        self.assertEqual(ids, ["pkg.flip", "pkg.reg", "pkg.broken", "pkg.steady"])

    def test_markdown_table_rows_follow_ranking(self) -> None:
        md = to_markdown(self._report())
        rows = [line for line in md.splitlines() if line.startswith("| ") and "pkg." in line]
        self.assertEqual(len(rows), 4)
        self.assertIn("| 1 | pkg.flip | flaky |", rows[0])
        self.assertIn("| 4 | pkg.steady | stable_pass |", rows[3])

    def test_markdown_escapes_pipes_in_identifier(self) -> None:
        report = aggregate_runs([[CaseResult("a|b", "passed", 0.0)]])
        self.assertIn("a\\|b", to_markdown(report))


if __name__ == "__main__":
    unittest.main()
