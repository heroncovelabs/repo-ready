import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d25o3_143 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    SKIPPED_OUTCOME,
    STABLE_FAIL,
    STABLE_PASS,
    CaseResult,
    CaseSummary,
    JUnitParseError,
    classify_runs,
    parse_junit_xml,
    render_json,
    render_markdown,
)


def report(*cases: str) -> str:
    body = "".join(cases)
    return f'<?xml version="1.0"?><testsuites><testsuite name="s">{body}</testsuite></testsuites>'


def case(name: str, outcome: str = PASSED, time: str = "0.1") -> str:
    child = {PASSED: "", FAILED: "<failure message='boom'/>", SKIPPED_OUTCOME: "<skipped/>"}[outcome]
    return f'<testcase classname="pkg.T" name="{name}" time="{time}">{child}</testcase>'


class TestParseJunitXml(unittest.TestCase):
    def test_outcomes_and_durations(self) -> None:
        xml = report(
            case("a"),
            case("b", FAILED, "1.5"),
            case("c", SKIPPED_OUTCOME),
            '<testcase classname="pkg.T" name="d"><error/></testcase>',
        )
        self.assertEqual(
            parse_junit_xml(xml),
            {
                "pkg.T::a": CaseResult(PASSED, 0.1),
                "pkg.T::b": CaseResult(FAILED, 1.5),
                "pkg.T::c": CaseResult(SKIPPED_OUTCOME, 0.1),
                "pkg.T::d": CaseResult(FAILED, 0.0),
            },
        )

    def test_bare_testsuite_root_and_bytes(self) -> None:
        xml = b'<testsuite><testcase name="solo" time="2"/></testsuite>'
        self.assertEqual(parse_junit_xml(xml), {"solo": CaseResult(PASSED, 2.0)})

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), {})
        self.assertEqual(parse_junit_xml('<testsuites><testsuite name="s"/></testsuites>'), {})

    def test_duplicate_case_keeps_failure(self) -> None:
        xml = report(case("a", FAILED, "1"), case("a", PASSED, "2"))
        self.assertEqual(parse_junit_xml(xml), {"pkg.T::a": CaseResult(FAILED, 1.0)})

    def test_rejects_entity_payloads(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE lolz [<!ENTITY lol "lol">]>'
            "<testsuites><testsuite name='&lol;'/></testsuites>",
            '<!doctype testsuites SYSTEM "file:///etc/passwd"><testsuites/>',
            b'<!DOCTYPE x [<!ENTITY e SYSTEM "file:///etc/hosts">]><testsuites>&e;</testsuites>',
            "<testsuites><!ENTITY x 'y'></testsuites>",
        ]
        for payload in payloads:
            with self.subTest(payload=payload), self.assertRaises(JUnitParseError):
                parse_junit_xml(payload)

    def test_rejects_non_utf8_and_malformed(self) -> None:
        for payload in (
            '<testsuites/>'.encode("utf-16"),
            "<testsuites>",
            "<html/>",
            report('<testcase name="a" time="slow"/>'),
            report('<testcase time="1"/>'),
        ):
            with self.subTest(payload=payload), self.assertRaises(JUnitParseError):
                parse_junit_xml(payload)


class TestClassifyRuns(unittest.TestCase):
    def classify(self, *runs: str) -> dict[str, CaseSummary]:
        return {s.test_id: s for s in classify_runs([parse_junit_xml(r) for r in runs])}

    def test_multi_run_transitions(self) -> None:
        summaries = self.classify(
            report(case("steady"), case("broken", FAILED), case("regress"), case("flip", FAILED)),
            report(case("steady"), case("broken", FAILED), case("regress"), case("flip")),
            report(case("steady"), case("broken", FAILED), case("regress", FAILED), case("flip", FAILED)),
            report(case("steady"), case("broken", FAILED), case("regress", FAILED), case("flip")),
        )
        expected = {
            "pkg.T::steady": (STABLE_PASS, Fraction(1), 0, "PPPP"),
            "pkg.T::broken": (STABLE_FAIL, Fraction(0), 0, "FFFF"),
            "pkg.T::regress": (NEWLY_REGRESSED, Fraction(1, 2), 1, "PPFF"),
            "pkg.T::flip": (FLAKY, Fraction(1, 2), 3, "FPFP"),
        }
        for test_id, (classification, rate, flips, history) in expected.items():
            summary = summaries[test_id]
            with self.subTest(test_id=test_id):
                self.assertEqual(summary.classification, classification)
                self.assertEqual(summary.pass_rate, rate)
                self.assertEqual(summary.flips, flips)
                self.assertEqual(summary.history, history)

    def test_recovery_after_failure_is_flaky(self) -> None:
        summaries = self.classify(report(case("a")), report(case("a", FAILED)), report(case("a")))
        self.assertEqual(summaries["pkg.T::a"].classification, FLAKY)

    def test_skipped_and_absent_runs_are_ignored(self) -> None:
        summaries = self.classify(
            report(case("a"), case("never", SKIPPED_OUTCOME)),
            report(case("a", SKIPPED_OUTCOME), case("never", SKIPPED_OUTCOME)),
            report(case("never", SKIPPED_OUTCOME)),
            report(case("a", FAILED)),
        )
        a = summaries["pkg.T::a"]
        self.assertEqual(a.classification, NEWLY_REGRESSED)
        self.assertEqual((a.passes, a.failures, a.skips), (1, 1, 1))
        self.assertEqual(a.pass_rate, Fraction(1, 2))
        self.assertEqual(a.history, "PS-F")
        never = summaries["pkg.T::never"]
        self.assertEqual(never.classification, SKIPPED)
        self.assertIsNone(never.pass_rate)
        self.assertEqual(never.duration_p95, 0.0)

    def test_duration_p95_nearest_rank(self) -> None:
        runs = [report(case("a", time=str(t))) for t in range(1, 21)]
        self.assertEqual(self.classify(*runs)["pkg.T::a"].duration_p95, 19.0)
        runs = [report(case("a", time=t)) for t in ("0.5", "3.25", "1")]
        self.assertEqual(self.classify(*runs)["pkg.T::a"].duration_p95, 3.25)

    def test_empty_inputs(self) -> None:
        self.assertEqual(classify_runs([]), [])
        self.assertEqual(classify_runs([parse_junit_xml("<testsuites/>")]), [])

    def test_ranking_by_flips_then_failures_then_id(self) -> None:
        runs = [
            report(case("z_flaky"), case("b_fail", FAILED), case("a_fail", FAILED), case("ok")),
            report(case("z_flaky", FAILED), case("b_fail", FAILED), case("a_fail", FAILED), case("ok")),
            report(case("z_flaky"), case("b_fail", FAILED), case("ok")),
        ]
        ranked = [s.test_id for s in classify_runs([parse_junit_xml(r) for r in runs])]
        self.assertEqual(ranked, ["pkg.T::z_flaky", "pkg.T::b_fail", "pkg.T::a_fail", "pkg.T::ok"])


class TestRendering(unittest.TestCase):
    def setUp(self) -> None:
        runs = [report(case("a"), case("b", FAILED)), report(case("a", FAILED), case("b"))]
        self.summaries = classify_runs([parse_junit_xml(r) for r in runs])

    def test_json_is_deterministic_and_sorted(self) -> None:
        rendered = render_json(self.summaries)
        self.assertEqual(rendered, render_json(list(self.summaries)))
        data = json.loads(rendered)
        self.assertEqual([row["test_id"] for row in data], ["pkg.T::a", "pkg.T::b"])
        self.assertEqual(list(data[0]), sorted(data[0]))
        self.assertEqual(data[0]["pass_rate"], "1/2")
        self.assertEqual(data[0]["classification"], NEWLY_REGRESSED)
        self.assertEqual(render_json([]), "[]\n")

    def test_markdown_table(self) -> None:
        self.assertEqual(
            render_markdown(self.summaries),
            "| Test | Classification | Flips | Failures | Pass rate | p95 (s) | History |\n"
            "| --- | --- | ---: | ---: | ---: | ---: | --- |\n"
            "| pkg.T::a | newly_regressed | 1 | 1 | 1/2 | 0.100 | PF |\n"
            "| pkg.T::b | flaky | 1 | 1 | 1/2 | 0.100 | FP |\n",
        )
        self.assertEqual(render_markdown([]), "No tests found.\n")


if __name__ == "__main__":
    unittest.main()
