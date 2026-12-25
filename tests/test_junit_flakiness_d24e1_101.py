import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d24e1_101 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    CaseOutcome,
    JUnitParseError,
    classify_runs,
    parse_junit_xml,
    render_json,
    render_markdown,
)


def report(*cases: tuple[str, str, float]) -> str:
    """Build a JUnit XML report from (name, outcome, seconds) triples."""
    children = {PASSED: "", FAILED: "<failure message='boom'/>", SKIPPED: "<skipped/>"}
    body = "".join(
        f"<testcase classname='pkg.mod' name='{name}' time='{seconds}'>"
        f"{children[outcome]}</testcase>"
        for name, outcome, seconds in cases
    )
    return f"<testsuites><testsuite name='suite'>{body}</testsuite></testsuites>"


def runs_for(name: str, outcomes: str) -> list[dict[str, CaseOutcome]]:
    codes = {"P": PASSED, "F": FAILED, "S": SKIPPED}
    return [parse_junit_xml(report((name, codes[code], 1.0))) for code in outcomes]


class TestParse(unittest.TestCase):
    def test_outcomes_and_durations(self) -> None:
        xml = (
            "<testsuite name='s'>"
            "<testcase classname='a.B' name='ok' time='0.5'/>"
            "<testcase classname='a.B' name='bad' time='1.25'><failure/></testcase>"
            "<testcase classname='a.B' name='err'><error/></testcase>"
            "<testcase name='skip'><skipped/></testcase>"
            "</testsuite>"
        )
        self.assertEqual(
            parse_junit_xml(xml),
            {
                "a.B::ok": CaseOutcome(PASSED, 0.5),
                "a.B::bad": CaseOutcome(FAILED, 1.25),
                "a.B::err": CaseOutcome(FAILED, 0.0),
                "skip": CaseOutcome(SKIPPED, 0.0),
            },
        )

    def test_duplicate_case_keeps_most_severe_outcome(self) -> None:
        xml = report(("t", FAILED, 2.0), ("t", PASSED, 1.0))
        self.assertEqual(parse_junit_xml(xml), {"pkg.mod::t": CaseOutcome(FAILED, 2.0)})

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), {})
        self.assertEqual(parse_junit_xml("<testsuite name='s' tests='0'></testsuite>"), {})

    def test_rejects_entity_payload(self) -> None:
        xml = (
            '<?xml version="1.0"?>'
            '<!DOCTYPE lolz [<!ENTITY lol "lol"><!ENTITY lol2 "&lol;&lol;">]>'
            "<testsuites><testsuite><testcase name='&lol2;'/></testsuite></testsuites>"
        )
        with self.assertRaisesRegex(JUnitParseError, "DOCTYPE/ENTITY"):
            parse_junit_xml(xml)

    def test_rejects_external_entity_bytes(self) -> None:
        xml = b'<!doctype x SYSTEM "file:///etc/passwd"><testsuites/>'
        with self.assertRaises(JUnitParseError):
            parse_junit_xml(xml)

    def test_rejects_doctype_hidden_by_utf16_encoding(self) -> None:
        xml = '<?xml version="1.0" encoding="utf-16"?><!DOCTYPE x><testsuites/>'
        with self.assertRaisesRegex(JUnitParseError, "DOCTYPE"):
            parse_junit_xml(xml.encode("utf-16"))

    def test_rejects_malformed_and_foreign_documents(self) -> None:
        for xml in ("<testsuites>", "<html/>", "<testsuite><testcase/></testsuite>"):
            with self.subTest(xml=xml), self.assertRaises(JUnitParseError):
                parse_junit_xml(xml)
        with self.assertRaisesRegex(JUnitParseError, "invalid time"):
            parse_junit_xml("<testsuite><testcase name='t' time='-1'/></testsuite>")


class TestClassify(unittest.TestCase):
    def classify(self, outcomes: str) -> str:
        return classify_runs(runs_for("t", outcomes)).tests[0].classification

    def test_multi_run_transitions(self) -> None:
        cases = {
            "PPP": STABLE_PASS,
            "FFF": STABLE_FAIL,
            "PPF": NEWLY_REGRESSED,
            "PFF": NEWLY_REGRESSED,
            "PFP": FLAKY,
            "FPF": FLAKY,
            "FFP": FLAKY,
        }
        for outcomes, expected in cases.items():
            with self.subTest(outcomes=outcomes):
                self.assertEqual(self.classify(outcomes), expected)

    def test_skipped_runs_are_not_executions(self) -> None:
        stats = classify_runs(runs_for("t", "PSFS")).tests[0]
        self.assertEqual(stats.classification, NEWLY_REGRESSED)
        self.assertEqual(stats.outcomes, (PASSED, FAILED))
        self.assertEqual(stats.pass_rate, Fraction(1, 2))

    def test_always_skipped_tests_are_listed_separately(self) -> None:
        result = classify_runs(runs_for("t", "SS"))
        self.assertEqual(result.tests, ())
        self.assertEqual(result.skipped, ("pkg.mod::t",))

    def test_test_missing_from_a_run_is_not_counted(self) -> None:
        runs = [parse_junit_xml(report(("t", PASSED, 1.0))), parse_junit_xml("<testsuites/>")]
        stats = classify_runs(runs).tests[0]
        self.assertEqual((stats.classification, stats.passes, stats.failures), (STABLE_PASS, 1, 0))

    def test_empty_inputs(self) -> None:
        result = classify_runs([])
        self.assertEqual((result.run_count, result.tests, result.skipped), (0, (), ()))
        result = classify_runs([parse_junit_xml("<testsuites/>")])
        self.assertEqual((result.run_count, result.tests), (1, ()))

    def test_exact_pass_rate_and_p95(self) -> None:
        runs = [
            parse_junit_xml(report(("t", PASSED if i % 3 else FAILED, float(i))))
            for i in range(1, 21)
        ]
        stats = classify_runs(runs).tests[0]
        self.assertEqual(stats.pass_rate, Fraction(14, 20))
        self.assertEqual(stats.failures, 6)
        # Nearest rank: ceil(0.95 * 20) = 19th smallest duration.
        self.assertEqual(stats.duration_p95, 19.0)

    def test_ranking_by_transitions_then_failures_then_id(self) -> None:
        sequences = {"a": "PPP", "b": "FFF", "c": "PFP", "d": "PFPF", "e": "PPF", "f": "FPP"}
        runs = []
        for i in range(4):
            cases = []
            for name, outcomes in sequences.items():
                if i < len(outcomes):
                    code = {"P": PASSED, "F": FAILED}[outcomes[i]]
                    cases.append((name, code, 1.0))
            runs.append(parse_junit_xml(report(*cases)))
        ranked = [stats.test_id.split("::")[1] for stats in classify_runs(runs).tests]
        self.assertEqual(ranked, ["d", "c", "e", "f", "b", "a"])


class TestRender(unittest.TestCase):
    def setUp(self) -> None:
        runs = [
            parse_junit_xml(report(("flip", PASSED, 0.2), ("ok", PASSED, 0.1), ("s", SKIPPED, 0))),
            parse_junit_xml(report(("flip", FAILED, 0.4), ("ok", PASSED, 0.3), ("s", SKIPPED, 0))),
            parse_junit_xml(report(("flip", PASSED, 0.3), ("ok", PASSED, 0.2))),
        ]
        self.report = classify_runs(runs)

    def test_json_is_sorted_and_deterministic(self) -> None:
        text = render_json(self.report)
        self.assertEqual(text, render_json(self.report))
        payload = json.loads(text)
        self.assertEqual(list(payload), sorted(payload))
        self.assertEqual(payload["run_count"], 3)
        self.assertEqual(payload["skipped"], ["pkg.mod::s"])
        self.assertEqual(payload["summary"][FLAKY], 1)
        self.assertEqual(payload["summary"][STABLE_PASS], 1)
        first = payload["tests"][0]
        self.assertEqual(first["test_id"], "pkg.mod::flip")
        self.assertEqual(first["pass_rate_exact"], "2/3")
        self.assertEqual(first["duration_p95"], 0.4)
        self.assertEqual(first["transitions"], 2)

    def test_markdown_table(self) -> None:
        text = render_markdown(self.report)
        self.assertIn("Runs analysed: 3", text)
        self.assertIn(
            "| 1 | `pkg.mod::flip` | flaky | 2/3 (66.7%) | 1 | 2 | 0.400 |", text
        )
        self.assertIn("| 2 | `pkg.mod::ok` | stable_pass | 3/3 (100.0%) | 0 | 0 | 0.300 |", text)
        self.assertIn("- `pkg.mod::s`", text)

    def test_markdown_empty_report(self) -> None:
        self.assertIn("_No executed tests._", render_markdown(classify_runs([])))


if __name__ == "__main__":
    unittest.main()
