import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d26o7b_043 import (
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


def report(*cases: str) -> str:
    return "<testsuites><testsuite name='s'>" + "".join(cases) + "</testsuite></testsuites>"


def case(name: str, outcome: str = PASSED, time: str = "1.0") -> str:
    body = {PASSED: "", FAILED: "<failure message='x'/>", SKIPPED: "<skipped/>"}[outcome]
    return f"<testcase classname='pkg' name='{name}' time='{time}'>{body}</testcase>"


def runs_for(pattern: str) -> list[dict[str, CaseResult]]:
    codes = {"P": PASSED, "F": FAILED, "S": SKIPPED}
    return [{"t": CaseResult(codes[code], 1.0)} for code in pattern]


class TestParse(unittest.TestCase):
    def test_outcomes_and_durations(self) -> None:
        xml = report(
            case("a"),
            case("b", FAILED, "2.5"),
            case("c", SKIPPED, ""),
            "<testcase name='d'><error/></testcase>",
        )
        self.assertEqual(
            parse_junit_xml(xml),
            {
                "pkg.a": CaseResult(PASSED, 1.0),
                "pkg.b": CaseResult(FAILED, 2.5),
                "pkg.c": CaseResult(SKIPPED, 0.0),
                "d": CaseResult(FAILED, 0.0),
            },
        )

    def test_single_testsuite_root_and_bytes(self) -> None:
        xml = b"\xef\xbb\xbf<?xml version='1.0'?><testsuite><testcase name='a'/></testsuite>"
        self.assertEqual(parse_junit_xml(xml), {"a": CaseResult(PASSED, 0.0)})

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), {})
        self.assertEqual(parse_junit_xml("<testsuite name='empty'></testsuite>"), {})

    def test_duplicate_case_keeps_worst_outcome(self) -> None:
        xml = report(case("a", PASSED, "1"), case("a", FAILED, "3"), case("a", SKIPPED, "0"))
        self.assertEqual(parse_junit_xml(xml), {"pkg.a": CaseResult(FAILED, 3.0)})

    def test_rejects_entity_and_doctype(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE t [<!ENTITY x "boom">]>'
            "<testsuites><testsuite><testcase name='&x;'/></testsuite></testsuites>",
            '<!DOCTYPE testsuites SYSTEM "file:///etc/passwd"><testsuites/>',
            "<testsuites><!-- <!entity hidden --></testsuites>",
            b'<!doctype testsuites [<!ENTITY a "a">]><testsuites/>',
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaisesRegex(JUnitParseError, "DOCTYPE/ENTITY"):
                    parse_junit_xml(payload)

    def test_rejects_malformed_input(self) -> None:
        bad = [
            "",
            "<testsuites>",
            "<html/>",
            report("<testcase classname='pkg'/>"),
            report(case("a", PASSED, "abc")),
            report(case("a", PASSED, "-1")),
            report(case("a", PASSED, "nan")),
            "<testsuites/>".encode("utf-16"),
        ]
        for payload in bad:
            with self.subTest(payload=payload):
                with self.assertRaises(JUnitParseError):
                    parse_junit_xml(payload)


class TestClassify(unittest.TestCase):
    def classify(self, pattern: str) -> str:
        return classify_runs(runs_for(pattern)).tests[0].classification

    def test_multi_run_transitions(self) -> None:
        expected = {
            "PPP": STABLE_PASS,
            "FFF": STABLE_FAIL,
            "F": STABLE_FAIL,
            "PPPF": NEWLY_REGRESSED,
            "PPFF": NEWLY_REGRESSED,
            "PFP": FLAKY,
            "FP": FLAKY,
            "PFPF": FLAKY,
            "FPPF": FLAKY,
        }
        for pattern, classification in expected.items():
            with self.subTest(pattern=pattern):
                self.assertEqual(self.classify(pattern), classification)

    def test_skipped_and_absent_runs_are_ignored(self) -> None:
        self.assertEqual(self.classify("PSP"), STABLE_PASS)
        self.assertEqual(self.classify("PPSF"), NEWLY_REGRESSED)
        runs = [{"t": CaseResult(PASSED, 1.0)}, {}, {"t": CaseResult(SKIPPED, 0.0)}]
        result = classify_runs(runs).tests[0]
        self.assertEqual(result.classification, STABLE_PASS)
        self.assertEqual((result.passes, result.skips, result.executed), (1, 1, 1))
        self.assertEqual(result.history, "P.S")

    def test_never_executed_tests_listed_separately(self) -> None:
        result = classify_runs([{"s": CaseResult(SKIPPED, 0.0)}, {"t": CaseResult(PASSED, 1.0)}])
        self.assertEqual([t.test_id for t in result.tests], ["t"])
        self.assertEqual(result.never_executed, ("s",))

    def test_empty_runs(self) -> None:
        result = classify_runs([{}, {}])
        self.assertEqual((result.run_count, result.tests, result.never_executed), (2, (), ()))
        self.assertEqual(classify_runs([]).run_count, 0)

    def test_exact_pass_rate_flips_and_p95(self) -> None:
        runs = [
            {"t": CaseResult(outcome, float(i))}
            for i, outcome in enumerate([PASSED, FAILED, PASSED] * 7, start=1)
        ]
        result = classify_runs(runs).tests[0]
        self.assertEqual(result.pass_rate, Fraction(2, 3))
        self.assertEqual(result.flips, 14)
        self.assertEqual(result.flakiness, Fraction(14, 20))
        # Nearest rank: ceil(0.95 * 21) = 20 -> 20th smallest duration.
        self.assertEqual(result.duration_p95, 20.0)
        self.assertEqual(classify_runs(runs[:1]).tests[0].duration_p95, 1.0)

    def test_ranking_by_flakiness_then_failures_then_id(self) -> None:
        runs = [
            {"b": CaseResult(PASSED, 1), "a": CaseResult(FAILED, 1), "c": CaseResult(PASSED, 1),
             "d": CaseResult(PASSED, 1), "e": CaseResult(FAILED, 1)},
            {"b": CaseResult(FAILED, 1), "a": CaseResult(FAILED, 1), "c": CaseResult(PASSED, 1),
             "d": CaseResult(FAILED, 1), "e": CaseResult(FAILED, 1)},
            {"b": CaseResult(PASSED, 1), "a": CaseResult(FAILED, 1), "c": CaseResult(PASSED, 1),
             "d": CaseResult(FAILED, 1), "e": CaseResult(FAILED, 1)},
        ]
        order = [t.test_id for t in classify_runs(runs).tests]
        self.assertEqual(order, ["b", "d", "a", "e", "c"])


class TestRender(unittest.TestCase):
    def setUp(self) -> None:
        self.reports = [
            report(case("flaky", PASSED, "1.0"), case("ok", PASSED, "0.5"), case("skip", SKIPPED)),
            report(case("flaky", FAILED, "3.0"), case("ok", PASSED, "0.7"), case("skip", SKIPPED)),
            report(case("flaky", PASSED, "2.0"), case("ok", FAILED, "0.6"), case("skip", SKIPPED)),
        ]

    def test_json_is_deterministic_and_ranked(self) -> None:
        rendered = render_json(analyze_junit_runs(self.reports))
        self.assertEqual(rendered, render_json(analyze_junit_runs(list(self.reports))))
        payload = json.loads(rendered)
        self.assertEqual(payload["run_count"], 3)
        self.assertEqual(payload["never_executed"], ["pkg.skip"])
        self.assertEqual(
            payload["tests"][0],
            {
                "rank": 1,
                "test_id": "pkg.flaky",
                "classification": FLAKY,
                "passes": 2,
                "failures": 1,
                "skips": 0,
                "executed": 3,
                "flips": 2,
                "pass_rate": "2/3",
                "flakiness": "1/1",
                "duration_p95": 3.0,
                "history": "PFP",
            },
        )
        self.assertEqual(payload["tests"][1]["classification"], NEWLY_REGRESSED)
        self.assertEqual(rendered, json.dumps(payload, indent=2, sort_keys=True) + "\n")

    def test_markdown_table(self) -> None:
        markdown = render_markdown(analyze_junit_runs(self.reports))
        lines = markdown.splitlines()
        self.assertEqual(lines[0], "# Flaky test triage (3 runs)")
        self.assertEqual(
            lines[4], "| 1 | `pkg.flaky` | flaky | 2/3 (66.67%) | 1 | 2 | 3.000 | `PFP` |"
        )
        self.assertEqual(
            lines[5], "| 2 | `pkg.ok` | newly_regressed | 2/3 (66.67%) | 1 | 1 | 0.700 | `PPF` |"
        )
        self.assertIn("- `pkg.skip`", lines)

    def test_markdown_escapes_pipes_and_handles_empty(self) -> None:
        markdown = render_markdown(classify_runs([{"a|b": CaseResult(PASSED, 0.0)}]))
        self.assertIn("`a\\|b`", markdown)
        empty = render_markdown(analyze_junit_runs(["<testsuites/>"]))
        self.assertEqual(len(empty.splitlines()), 4)


if __name__ == "__main__":
    unittest.main()
