import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d24a6_049 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    JUnitParseError,
    TestOutcome,
    aggregate_runs,
    analyze_junit_runs,
    parse_junit_xml,
    render_json,
    render_markdown,
)


def junit(*cases: str) -> str:
    body = "".join(cases)
    return f'<testsuites><testsuite name="suite">{body}</testsuite></testsuites>'


def case(name: str, outcome: str = PASSED, time: str = "0.1") -> str:
    child = {PASSED: "", FAILED: '<failure message="boom"/>', SKIPPED: "<skipped/>"}[outcome]
    return f'<testcase classname="pkg.mod" name="{name}" time="{time}">{child}</testcase>'


def runs_of(*histories: dict[str, str]) -> list[dict[str, TestOutcome]]:
    return [
        {test_id: TestOutcome(outcome, 1.0) for test_id, outcome in run.items()}
        for run in histories
    ]


class ParseJUnitXmlTest(unittest.TestCase):
    def test_parses_outcomes_and_durations(self) -> None:
        document = junit(
            case("test_ok", PASSED, "0.5"),
            case("test_bad", FAILED, "1.25"),
            case("test_skip", SKIPPED, "0"),
            '<testcase classname="pkg.mod" name="test_err"><error/></testcase>',
        )
        self.assertEqual(
            parse_junit_xml(document),
            {
                "pkg.mod::test_ok": TestOutcome(PASSED, 0.5),
                "pkg.mod::test_bad": TestOutcome(FAILED, 1.25),
                "pkg.mod::test_skip": TestOutcome(SKIPPED, 0.0),
                "pkg.mod::test_err": TestOutcome(FAILED, 0.0),
            },
        )

    def test_accepts_bare_testsuite_root_and_bytes(self) -> None:
        document = b'<testsuite><testcase name="solo" time="2"/></testsuite>'
        self.assertEqual(parse_junit_xml(document), {"solo": TestOutcome(PASSED, 2.0)})

    def test_empty_suite_yields_no_results(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), {})
        self.assertEqual(parse_junit_xml(junit()), {})

    def test_duplicate_case_in_one_run_keeps_failure(self) -> None:
        document = junit(case("t", FAILED), case("t", PASSED))
        self.assertEqual(parse_junit_xml(document)["pkg.mod::t"].outcome, FAILED)

    def test_rejects_entity_payload(self) -> None:
        payload = (
            '<?xml version="1.0"?>'
            '<!DOCTYPE lolz [<!ENTITY lol "lol"><!ENTITY lol2 "&lol;&lol;">]>'
            '<testsuites><testsuite><testcase name="&lol2;"/></testsuite></testsuites>'
        )
        with self.assertRaises(JUnitParseError):
            parse_junit_xml(payload)

    def test_rejects_external_entity_and_lowercase_doctype(self) -> None:
        payload = '<!doctype x SYSTEM "file:///etc/passwd"><testsuites/>'
        with self.assertRaises(JUnitParseError):
            parse_junit_xml(payload)
        with self.assertRaises(JUnitParseError):
            parse_junit_xml(b'<testsuites><!ENTITY x "y"></testsuites>')

    def test_rejects_entity_payload_in_utf16(self) -> None:
        payload = '<!DOCTYPE x [<!ENTITY a "b">]><testsuite><testcase name="&a;"/></testsuite>'
        with self.assertRaises(JUnitParseError):
            parse_junit_xml(payload.encode("utf-16"))

    def test_rejects_malformed_xml_and_wrong_root(self) -> None:
        for document in ("<testsuites>", "<html/>", junit(case("t", time="nan"))):
            with self.subTest(document=document), self.assertRaises(JUnitParseError):
                parse_junit_xml(document)


class AggregateRunsTest(unittest.TestCase):
    def classify(self, *outcomes: str) -> str:
        report = aggregate_runs(runs_of(*({"t": outcome} for outcome in outcomes)))
        return report.tests[0].classification

    def test_multi_run_transitions(self) -> None:
        cases = {
            (PASSED, PASSED, PASSED): STABLE_PASS,
            (FAILED, FAILED): STABLE_FAIL,
            (PASSED, PASSED, FAILED): NEWLY_REGRESSED,
            (PASSED, FAILED, FAILED): NEWLY_REGRESSED,
            (PASSED, FAILED, PASSED): FLAKY,
            (FAILED, PASSED): FLAKY,
            (PASSED, FAILED, PASSED, FAILED): FLAKY,
        }
        for outcomes, expected in cases.items():
            with self.subTest(outcomes=outcomes):
                self.assertEqual(self.classify(*outcomes), expected)

    def test_skipped_runs_are_excluded_from_rates(self) -> None:
        self.assertEqual(self.classify(PASSED, SKIPPED, FAILED), NEWLY_REGRESSED)
        report = aggregate_runs(runs_of({"t": PASSED}, {"t": SKIPPED}, {"t": FAILED}))
        summary = report.tests[0]
        self.assertEqual((summary.passed, summary.failed, summary.skipped), (1, 1, 1))
        self.assertEqual(summary.pass_rate, Fraction(1, 2))
        self.assertEqual(summary.history, (PASSED, FAILED))

    def test_skipped_in_every_run_is_listed_separately(self) -> None:
        report = aggregate_runs(runs_of({"s": SKIPPED, "t": PASSED}, {"s": SKIPPED}))
        self.assertEqual(report.skipped_only, ("s",))
        self.assertEqual([s.test_id for s in report.tests], ["t"])

    def test_exact_pass_rate_and_p95(self) -> None:
        runs = [{"t": TestOutcome(PASSED if i % 3 else FAILED, float(i))} for i in range(1, 21)]
        summary = aggregate_runs(runs).tests[0]
        self.assertEqual(summary.pass_rate, Fraction(14, 20))
        self.assertEqual(summary.duration_p95, 19.0)

    def test_empty_runs(self) -> None:
        report = aggregate_runs([{}, {}])
        self.assertEqual((report.run_count, report.tests, report.skipped_only), (2, (), ()))

    def test_ranking_by_flip_rate_then_failures_then_id(self) -> None:
        report = aggregate_runs(
            runs_of(
                {"a": PASSED, "b": FAILED, "c": PASSED, "d": PASSED, "e": FAILED},
                {"a": PASSED, "b": FAILED, "c": FAILED, "d": FAILED, "e": PASSED},
                {"a": PASSED, "b": FAILED, "c": PASSED, "d": FAILED, "e": FAILED},
            )
        )
        self.assertEqual([s.test_id for s in report.tests], ["e", "c", "d", "b", "a"])


class RenderTest(unittest.TestCase):
    def setUp(self) -> None:
        self.documents = [
            junit(case("test_flip", PASSED, "0.2"), case("test_ok"), case("test_skip", SKIPPED)),
            junit(case("test_flip", FAILED, "0.4"), case("test_ok"), case("test_skip", SKIPPED)),
        ]
        self.report = analyze_junit_runs(self.documents)

    def test_json_is_sorted_and_deterministic(self) -> None:
        text = render_json(self.report)
        self.assertEqual(text, render_json(analyze_junit_runs(self.documents)))
        data = json.loads(text)
        self.assertEqual(list(data), sorted(data))
        self.assertEqual(data["skipped_only"], ["pkg.mod::test_skip"])
        first = data["tests"][0]
        self.assertEqual(first["test_id"], "pkg.mod::test_flip")
        self.assertEqual(first["classification"], NEWLY_REGRESSED)
        self.assertEqual(first["pass_rate"], "1/2")
        self.assertEqual(first["duration_p95"], 0.4)

    def test_markdown_table(self) -> None:
        text = render_markdown(self.report)
        lines = text.splitlines()
        self.assertEqual(lines[0], "## Flaky test triage (2 runs)")
        self.assertEqual(
            lines[4],
            "| 1 | `pkg.mod::test_flip` | newly_regressed | 1/2 (50.0%) | 1/1 | 1 | 0 | 0.400 |",
        )
        self.assertIn("| 2 | `pkg.mod::test_ok` | stable_pass |", lines[5])
        self.assertIn("- `pkg.mod::test_skip`", lines)

    def test_markdown_for_empty_report_and_escaping(self) -> None:
        self.assertIn("_no executed tests_", render_markdown(aggregate_runs([])))
        report = aggregate_runs(runs_of({"a|b": PASSED}))
        self.assertIn("`a\\|b`", render_markdown(report))


if __name__ == "__main__":
    unittest.main()
