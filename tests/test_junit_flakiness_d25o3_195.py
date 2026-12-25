import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d25o3_195 import (
    FLAKY,
    NEWLY_REGRESSED,
    STABLE_FAIL,
    STABLE_PASS,
    CaseResult,
    classify_runs,
    parse_junit_xml,
    report_to_json,
    report_to_markdown,
)


def case(identifier: str, status: str, duration: float = 1.0) -> CaseResult:
    return CaseResult(identifier, status, duration)


def xml_run(*cases: tuple[str, str, str]) -> str:
    """Build a JUnit document from (name, status, time) tuples."""
    parts = []
    for name, status, time in cases:
        body = {
            "pass": "",
            "fail": '<failure message="x"/>',
            "skip": "<skipped/>",
        }[status]
        if body:
            parts.append(f'<testcase classname="pkg" name="{name}" time="{time}">{body}</testcase>')
        else:
            parts.append(f'<testcase classname="pkg" name="{name}" time="{time}"/>')
    return '<?xml version="1.0"?>\n<testsuites><testsuite name="s">' + "".join(parts) + "</testsuite></testsuites>"


class TestParseJunitXml(unittest.TestCase):
    def test_parses_outcomes_and_durations_in_order(self) -> None:
        cases = parse_junit_xml(
            xml_run(("a", "pass", "0.5"), ("b", "fail", "2"), ("c", "skip", "0"))
        )
        self.assertEqual(
            cases,
            (
                CaseResult("pkg.a", "passed", 0.5),
                CaseResult("pkg.b", "failed", 2.0),
                CaseResult("pkg.c", "skipped", 0.0),
            ),
        )

    def test_rejects_doctype_before_root(self) -> None:
        payload = '<!DOCTYPE testsuites [<!ENTITY x "y">]><testsuites/>'
        with self.assertRaises(ValueError):
            parse_junit_xml(payload)

    def test_rejects_doctype_after_xml_declaration(self) -> None:
        payload = '<?xml version="1.0"?>\n<!DOCTYPE testsuites SYSTEM "file:///etc/passwd"><testsuites/>'
        with self.assertRaises(ValueError):
            parse_junit_xml(payload)

    def test_rejects_entity_declaration_in_internal_subset(self) -> None:
        payload = (
            '<?xml version="1.0"?>\n'
            '<!ENTITY lol "lol">'
            "<testsuites><testsuite><testcase name=\"&lol;\"/></testsuite></testsuites>"
        )
        with self.assertRaises(ValueError):
            parse_junit_xml(payload)

    def test_rejects_lowercase_doctype_fail_closed(self) -> None:
        with self.assertRaises(ValueError):
            parse_junit_xml("<!doctype testsuites><testsuites/>")

    def test_rejection_message_does_not_echo_document(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            parse_junit_xml('<!DOCTYPE t SYSTEM "secret-token-123"><testsuites/>')
        self.assertNotIn("secret-token-123", str(ctx.exception))

    def test_malformed_xml_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            parse_junit_xml("<testsuites><testsuite>")

    def test_non_string_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_junit_xml(b"<testsuites/>")  # type: ignore[arg-type]

    def test_invalid_time_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_junit_xml(xml_run(("a", "pass", "nan")))
        with self.assertRaises(ValueError):
            parse_junit_xml(xml_run(("a", "pass", "-1")))
        with self.assertRaises(ValueError):
            parse_junit_xml(xml_run(("a", "pass", "fast")))


class TestEmptyInput(unittest.TestCase):
    def test_empty_document_yields_no_cases(self) -> None:
        self.assertEqual(parse_junit_xml(""), ())
        self.assertEqual(parse_junit_xml("   \n"), ())

    def test_suite_without_testcases_yields_no_cases(self) -> None:
        self.assertEqual(parse_junit_xml('<testsuites><testsuite name="e"/></testsuites>'), ())

    def test_no_runs_yields_empty_report(self) -> None:
        report = classify_runs([])
        self.assertEqual(report.run_count, 0)
        self.assertEqual(report.tests, ())
        self.assertEqual(report.counts(), {STABLE_PASS: 0, STABLE_FAIL: 0, FLAKY: 0, NEWLY_REGRESSED: 0})
        self.assertIn('"tests": []', report_to_json(report))

    def test_runs_without_cases_yield_empty_report(self) -> None:
        report = classify_runs([(), ()])
        self.assertEqual(report.run_count, 2)
        self.assertEqual(report.tests, ())

    def test_empty_report_markdown_has_no_rows(self) -> None:
        markdown = report_to_markdown(classify_runs([]))
        self.assertIn("# Flaky test triage", markdown)
        self.assertNotIn("| 1 |", markdown)


class TestClassification(unittest.TestCase):
    def _single(self, runs: list[list[CaseResult]], identifier: str = "t") -> object:
        report = classify_runs(runs)
        matches = [t for t in report.tests if t.identifier == identifier]
        self.assertEqual(len(matches), 1)
        return matches[0]

    def test_stable_pass(self) -> None:
        test = self._single([[case("t", "passed")], [case("t", "passed")], [case("t", "passed")]])
        self.assertEqual(test.classification, STABLE_PASS)
        self.assertEqual(test.pass_rate, Fraction(1))
        self.assertEqual(test.flakiness, Fraction(0))

    def test_stable_fail(self) -> None:
        test = self._single([[case("t", "failed")], [case("t", "failed")]])
        self.assertEqual(test.classification, STABLE_FAIL)
        self.assertEqual(test.pass_rate, Fraction(0))

    def test_single_failing_run_is_stable_fail_not_regression(self) -> None:
        test = self._single([[case("t", "failed")]])
        self.assertEqual(test.classification, STABLE_FAIL)

    def test_newly_regressed_when_passing_history_ends_in_failure(self) -> None:
        test = self._single([[case("t", "passed")], [case("t", "passed")], [case("t", "failed")]])
        self.assertEqual(test.classification, NEWLY_REGRESSED)
        self.assertEqual(test.pass_rate, Fraction(2, 3))
        self.assertEqual(test.status_changes, 1)
        self.assertEqual(test.flakiness, Fraction(1, 2))

    def test_flaky_when_failure_is_followed_by_recovery(self) -> None:
        test = self._single([[case("t", "passed")], [case("t", "failed")], [case("t", "passed")]])
        self.assertEqual(test.classification, FLAKY)
        self.assertEqual(test.status_changes, 2)
        self.assertEqual(test.flakiness, Fraction(1))

    def test_fixed_after_failure_is_flaky_not_regression(self) -> None:
        test = self._single([[case("t", "failed")], [case("t", "passed")]])
        self.assertEqual(test.classification, FLAKY)

    def test_regression_after_earlier_flake_is_flaky(self) -> None:
        test = self._single(
            [[case("t", "passed")], [case("t", "failed")], [case("t", "passed")], [case("t", "failed")]]
        )
        self.assertEqual(test.classification, FLAKY)
        self.assertEqual(test.status_changes, 3)

    def test_recovery_after_regression_is_flaky(self) -> None:
        test = self._single([[case("t", "passed")], [case("t", "failed")], [case("t", "failed")], [case("t", "passed")]])
        self.assertEqual(test.classification, FLAKY)
        self.assertEqual(test.pass_rate, Fraction(1, 2))
        self.assertEqual(test.flakiness, Fraction(2, 3))

    def test_missing_runs_are_not_counted_as_outcomes(self) -> None:
        runs = [[case("t", "passed")], [case("other", "passed")], [case("t", "failed")]]
        test = self._single(runs)
        self.assertEqual(test.runs_seen, 2)
        self.assertEqual(test.executed_runs, 2)
        self.assertEqual(test.classification, NEWLY_REGRESSED)

    def test_run_order_matters(self) -> None:
        forward = self._single([[case("t", "passed")], [case("t", "failed")]])
        backward = self._single([[case("t", "failed")], [case("t", "passed")]])
        self.assertEqual(forward.classification, NEWLY_REGRESSED)
        self.assertEqual(backward.classification, FLAKY)

    def test_duplicate_within_run_fails_if_any_occurrence_failed(self) -> None:
        test = self._single([[case("t", "passed"), case("t", "failed")], [case("t", "passed")]])
        self.assertEqual(test.failed_runs, 1)
        self.assertEqual(test.classification, FLAKY)

    def test_flaky_tests_rank_before_stable_ones(self) -> None:
        report = classify_runs(
            [
                [case("stable", "passed"), case("flaky", "passed"), case("bad", "failed")],
                [case("stable", "passed"), case("flaky", "failed"), case("bad", "failed")],
                [case("stable", "passed"), case("flaky", "passed"), case("bad", "failed")],
            ]
        )
        self.assertEqual([t.identifier for t in report.tests], ["flaky", "bad", "stable"])


class TestSkippedTests(unittest.TestCase):
    def test_skipped_runs_do_not_affect_pass_rate(self) -> None:
        report = classify_runs(
            [[case("t", "passed")], [case("t", "skipped")], [case("t", "passed")]]
        )
        test = report.tests[0]
        self.assertEqual(test.classification, STABLE_PASS)
        self.assertEqual(test.skipped_runs, 1)
        self.assertEqual(test.executed_runs, 2)
        self.assertEqual(test.pass_rate, Fraction(1))

    def test_skip_between_pass_and_fail_does_not_hide_transition(self) -> None:
        report = classify_runs(
            [[case("t", "passed")], [case("t", "skipped")], [case("t", "failed")]]
        )
        self.assertEqual(report.tests[0].classification, NEWLY_REGRESSED)

    def test_skipped_only_tests_are_listed_but_not_classified(self) -> None:
        report = classify_runs([[case("t", "skipped")], [case("t", "skipped")]])
        self.assertEqual(report.tests, ())
        self.assertEqual(report.skipped_only, ("t",))
        self.assertIn("Skipped in every run", report_to_markdown(report))

    def test_skipped_runs_do_not_count_toward_p95(self) -> None:
        report = classify_runs(
            [[case("t", "passed", 5.0)], [case("t", "skipped", 0.0)]]
        )
        self.assertEqual(report.tests[0].duration_p95_s, 5.0)


class TestDurationAndPassRate(unittest.TestCase):
    def test_p95_nearest_rank(self) -> None:
        durations = [float(i) for i in range(1, 21)]  # 1..20
        runs = [[case("t", "passed", d)] for d in durations]
        self.assertEqual(classify_runs(runs).tests[0].duration_p95_s, 19.0)

    def test_p95_single_run(self) -> None:
        self.assertEqual(classify_runs([[case("t", "passed", 3.25)]]).tests[0].duration_p95_s, 3.25)

    def test_pass_rate_is_exact_fraction(self) -> None:
        runs = [[case("t", "passed")], [case("t", "failed")], [case("t", "passed")]]
        test = classify_runs(runs).tests[0]
        self.assertEqual(test.pass_rate, Fraction(2, 3))
        data = json.loads(report_to_json(classify_runs(runs)))
        self.assertEqual(data["tests"][0]["pass_rate"], "2/3")


class TestRendering(unittest.TestCase):
    def _report(self):
        return classify_runs(
            [
                [case("b", "passed"), case("a", "passed"), case("c", "failed")],
                [case("b", "failed"), case("a", "passed"), case("c", "failed")],
                [case("b", "passed"), case("a", "passed"), case("c", "failed")],
            ]
        )

    def test_json_is_sorted_and_deterministic(self) -> None:
        first = report_to_json(self._report())
        second = report_to_json(self._report())
        self.assertEqual(first, second)
        data = json.loads(first)
        self.assertEqual(data["counts"][FLAKY], 1)
        self.assertEqual(data["counts"][STABLE_PASS], 1)
        self.assertEqual(data["counts"][STABLE_FAIL], 1)
        self.assertEqual(list(data), sorted(data))

    def test_markdown_ranks_by_flakiness_then_failures(self) -> None:
        markdown = report_to_markdown(self._report())
        rows = [line for line in markdown.splitlines() if line.startswith("| ") and line[2:3].isdigit()]
        self.assertEqual(len(rows), 3)
        self.assertIn("| 1 | b |", rows[0])
        self.assertIn("| 2 | c |", rows[1])
        self.assertIn("| 3 | a |", rows[2])

    def test_markdown_escapes_pipes_in_identifiers(self) -> None:
        report = classify_runs([[case("x|y", "passed")]])
        self.assertIn("| x\\|y |", report_to_markdown(report))

    def test_ranking_ties_break_on_identifier(self) -> None:
        report = classify_runs([[case("z", "passed"), case("m", "passed")]])
        self.assertEqual([t.identifier for t in report.tests], ["m", "z"])


if __name__ == "__main__":
    unittest.main()
