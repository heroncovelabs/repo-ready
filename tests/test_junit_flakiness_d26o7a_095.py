import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d26o7a_095 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    CaseResult,
    JUnitParseError,
    analyze_junit_runs,
    classify_runs,
    parse_junit_xml,
    render_json,
    render_markdown,
)


def junit(*cases: str) -> str:
    return '<testsuites><testsuite name="s">' + "".join(cases) + "</testsuite></testsuites>"


def case(name: str, outcome: str = PASSED, time: float = 1.0) -> str:
    body = {PASSED: "", FAILED: "<failure message='boom'/>", SKIPPED: "<skipped/>"}[outcome]
    return f'<testcase classname="pkg.T" name="{name}" time="{time}">{body}</testcase>'


def runs(*outcomes: str) -> list[dict[str, CaseResult]]:
    return [{"t": CaseResult(outcome, 1.0)} for outcome in outcomes]


class TestParse(unittest.TestCase):
    def test_outcomes_and_ids(self) -> None:
        doc = junit(
            case("a"),
            case("b", FAILED, 2.5),
            case("c", SKIPPED),
            '<testcase name="d" time="0.1"><error message="x"/></testcase>',
        )
        self.assertEqual(
            parse_junit_xml(doc),
            {
                "pkg.T::a": CaseResult(PASSED, 1.0),
                "pkg.T::b": CaseResult(FAILED, 2.5),
                "pkg.T::c": CaseResult(SKIPPED, 1.0),
                "d": CaseResult(FAILED, 0.1),
            },
        )

    def test_single_testsuite_root_and_bytes(self) -> None:
        doc = b'<?xml version="1.0" encoding="UTF-8"?><testsuite><testcase name="x"/></testsuite>'
        self.assertEqual(parse_junit_xml(doc), {"x": CaseResult(PASSED, 0.0)})

    def test_repeated_id_failure_wins_and_durations_sum(self) -> None:
        doc = junit(case("a", PASSED, 1.0), case("a", FAILED, 2.0))
        self.assertEqual(parse_junit_xml(doc), {"pkg.T::a": CaseResult(FAILED, 3.0)})

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), {})
        self.assertEqual(parse_junit_xml(junit()), {})

    def test_rejects_entity_payloads(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE lolz [<!ENTITY lol "lol">]>'
            "<testsuites><testsuite name='&lol;'/></testsuites>",
            '<!DOCTYPE t SYSTEM "file:///etc/passwd"><testsuites/>',
            "<!doctype testsuites><testsuites/>",
            '<testsuites><!ENTITY x "y"></testsuites>',
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaises(JUnitParseError):
                    parse_junit_xml(payload)

    def test_rejects_malformed_documents(self) -> None:
        docs = [
            "",
            "<testsuites>",
            "<html/>",
            junit('<testcase name="a" time="-1"/>'),
            junit('<testcase name="a" time="soon"/>'),
            junit('<testcase time="1"/>'),
        ]
        for doc in docs:
            with self.subTest(doc=doc):
                with self.assertRaises(JUnitParseError):
                    parse_junit_xml(doc)


class TestClassification(unittest.TestCase):
    def category(self, *outcomes: str) -> str:
        return classify_runs(runs(*outcomes)).tests[0].category

    def test_multi_run_transitions(self) -> None:
        self.assertEqual(self.category(PASSED, PASSED, PASSED), STABLE_PASS)
        self.assertEqual(self.category(FAILED, FAILED), STABLE_FAIL)
        self.assertEqual(self.category(PASSED, PASSED, FAILED), NEWLY_REGRESSED)
        self.assertEqual(self.category(PASSED, FAILED, FAILED), NEWLY_REGRESSED)
        self.assertEqual(self.category(PASSED, FAILED, PASSED), FLAKY)
        self.assertEqual(self.category(FAILED, PASSED), FLAKY)

    def test_exact_pass_rate_and_flakiness(self) -> None:
        stats = classify_runs(runs(PASSED, FAILED, PASSED)).tests[0]
        self.assertEqual(stats.pass_rate, Fraction(2, 3))
        self.assertEqual(stats.flakiness, Fraction(1))
        self.assertEqual((stats.passed, stats.failed), (2, 1))

    def test_skipped_runs_are_not_executed(self) -> None:
        stats = classify_runs(runs(PASSED, SKIPPED, FAILED, SKIPPED)).tests[0]
        self.assertEqual(stats.category, NEWLY_REGRESSED)
        self.assertEqual(stats.skipped, 2)
        self.assertEqual(stats.pass_rate, Fraction(1, 2))

    def test_never_executed_tests_listed_separately(self) -> None:
        report = classify_runs(runs(SKIPPED, SKIPPED))
        self.assertEqual(report.tests, ())
        self.assertEqual(report.skipped_only, ("t",))

    def test_missing_from_run_is_not_executed(self) -> None:
        report = classify_runs([{"t": CaseResult(PASSED, 1.0)}, {}, {"t": CaseResult(PASSED, 1.0)}])
        self.assertEqual(report.tests[0].category, STABLE_PASS)
        self.assertEqual(report.run_count, 3)

    def test_duration_p95_nearest_rank(self) -> None:
        many = [{"t": CaseResult(PASSED, float(i))} for i in range(1, 21)]
        self.assertEqual(classify_runs(many).tests[0].duration_p95, 19.0)
        self.assertEqual(classify_runs(runs(PASSED)).tests[0].duration_p95, 1.0)

    def test_empty_runs(self) -> None:
        report = analyze_junit_runs(["<testsuites/>", junit()])
        self.assertEqual((report.run_count, report.tests, report.skipped_only), (2, (), ()))

    def test_ranking_by_flakiness_then_failures_then_id(self) -> None:
        docs = [
            junit(case("stable"), case("flip", PASSED), case("broken", FAILED), case("reg")),
            junit(case("stable"), case("flip", FAILED), case("broken", FAILED), case("reg", FAILED)),
            junit(case("stable"), case("flip", PASSED), case("broken", FAILED), case("reg", FAILED)),
        ]
        ranked = [s.test_id for s in analyze_junit_runs(docs).tests]
        self.assertEqual(ranked, ["pkg.T::flip", "pkg.T::reg", "pkg.T::broken", "pkg.T::stable"])


class TestRendering(unittest.TestCase):
    def setUp(self) -> None:
        self.docs = [
            junit(case("b"), case("a", FAILED, 0.5), case("s", SKIPPED)),
            junit(case("b", FAILED), case("a", PASSED, 1.5), case("s", SKIPPED)),
        ]

    def test_json_is_deterministic_and_sorted(self) -> None:
        first = render_json(analyze_junit_runs(self.docs))
        self.assertEqual(first, render_json(analyze_junit_runs(self.docs)))
        payload = json.loads(first)
        self.assertEqual(payload["skipped_only"], ["pkg.T::s"])
        self.assertEqual([t["test_id"] for t in payload["tests"]], ["pkg.T::a", "pkg.T::b"])
        self.assertEqual(payload["tests"][0]["pass_rate"], "1/2")
        self.assertEqual(payload["tests"][0]["category"], FLAKY)
        self.assertEqual(payload["tests"][1]["category"], NEWLY_REGRESSED)
        self.assertEqual(first, json.dumps(payload, indent=2, sort_keys=True) + "\n")

    def test_markdown_table(self) -> None:
        text = render_markdown(analyze_junit_runs(self.docs))
        self.assertIn("| 1 | `pkg.T::a` | flaky | 50.00% | 1 | 1 | 0 | 1.00 | 1.500 |", text)
        self.assertIn("| 2 | `pkg.T::b` | newly_regressed |", text)
        self.assertIn("Never executed: `pkg.T::s`", text)

    def test_markdown_empty_report(self) -> None:
        text = render_markdown(analyze_junit_runs([]))
        self.assertIn("_No executed tests._", text)


if __name__ == "__main__":
    unittest.main()
