import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d26o8b_195 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    JUnitParseError,
    analyze_junit_runs,
    parse_junit_xml,
    report_to_json,
    report_to_markdown,
)


def junit(*cases: tuple[str, str, float]) -> str:
    """Build a JUnit XML report from (name, outcome, seconds) tuples."""
    body = []
    for name, outcome, seconds in cases:
        child = {
            PASSED: "",
            FAILED: '<failure message="boom"/>',
            SKIPPED: "<skipped/>",
            "error": '<error message="crash"/>',
        }[outcome]
        body.append(
            f'<testcase classname="pkg.mod" name="{name}" time="{seconds}">{child}</testcase>'
        )
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        f'<testsuites><testsuite name="suite">{"".join(body)}</testsuite></testsuites>'
    )


class ParseTests(unittest.TestCase):
    def test_parses_outcomes_and_durations(self) -> None:
        results = parse_junit_xml(
            junit(("b", PASSED, 0.5), ("a", FAILED, 1.25), ("c", SKIPPED, 0), ("d", "error", 2))
        )
        self.assertEqual(
            [(r.test_id, r.outcome, r.duration_s) for r in results],
            [
                ("pkg.mod::a", FAILED, 1.25),
                ("pkg.mod::b", PASSED, 0.5),
                ("pkg.mod::c", SKIPPED, 0.0),
                ("pkg.mod::d", FAILED, 2.0),
            ],
        )

    def test_single_testsuite_root_and_bytes(self) -> None:
        doc = b'<testsuite name="s"><testcase name="t" time="0.1"/></testsuite>'
        results = parse_junit_xml(doc)
        self.assertEqual([(r.test_id, r.outcome) for r in results], [("t", PASSED)])

    def test_duplicate_case_in_run_keeps_worst_outcome(self) -> None:
        results = parse_junit_xml(junit(("t", PASSED, 0.1), ("t", FAILED, 0.2)))
        self.assertEqual([r.outcome for r in results], [FAILED])

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), [])
        self.assertEqual(parse_junit_xml('<testsuite name="s" tests="0"></testsuite>'), [])
        report = analyze_junit_runs(["<testsuites/>", '<testsuite name="s"/>'])
        self.assertEqual(report.tests, ())
        self.assertEqual(report.run_count, 2)
        self.assertIn("_no executed tests_", report_to_markdown(report))
        self.assertEqual(json.loads(report_to_json(report))["tests"], [])

    def test_rejects_entity_payloads(self) -> None:
        billion_laughs = (
            '<?xml version="1.0"?>\n'
            '<!DOCTYPE lolz [<!ENTITY lol "lol"><!ENTITY lol2 "&lol;&lol;">]>\n'
            '<testsuites><testsuite><testcase name="&lol2;"/></testsuite></testsuites>'
        )
        external = (
            '<!doctype t [<!entity xxe SYSTEM "file:///etc/passwd">]>'
            '<testsuite><testcase name="&xxe;"/></testsuite>'
        )
        for doc in (billion_laughs, external, billion_laughs.encode("utf-8")):
            with self.subTest(doc=doc[:20]):
                with self.assertRaisesRegex(JUnitParseError, "DOCTYPE/ENTITY"):
                    parse_junit_xml(doc)
        with self.assertRaisesRegex(JUnitParseError, "DOCTYPE/ENTITY"):
            analyze_junit_runs([junit(("t", PASSED, 0.1)), billion_laughs])

    def test_rejects_malformed_documents(self) -> None:
        bad_docs = (
            "<testsuites><testsuite>",
            "<report/>",
            '<testsuite><testcase name="t" time="soon"/></testsuite>',
            '<testsuite><testcase name="t" time="-1"/></testsuite>',
            '<testsuite><testcase time="1"/></testsuite>',
            b"\xff\xfe<testsuite/>",
        )
        for doc in bad_docs:
            with self.subTest(doc=doc):
                with self.assertRaises(JUnitParseError):
                    parse_junit_xml(doc)


class ClassifyTests(unittest.TestCase):
    def setUp(self) -> None:
        sequences = {
            "always_pass": [PASSED, PASSED, PASSED, PASSED],
            "always_fail": [FAILED, FAILED, FAILED, FAILED],
            "regressed": [PASSED, PASSED, FAILED, FAILED],
            "flip_flop": [PASSED, FAILED, PASSED, FAILED],
            "recovered": [FAILED, PASSED, PASSED, PASSED],
            "skip_then_fail": [SKIPPED, PASSED, SKIPPED, FAILED],
            "always_skip": [SKIPPED, SKIPPED, SKIPPED, SKIPPED],
        }
        runs = []
        for index in range(4):
            cases = [(name, seq[index], index + 1) for name, seq in sequences.items()]
            runs.append(junit(*cases))
        self.report = analyze_junit_runs(runs)
        self.by_id = {s.test_id.split("::")[1]: s for s in self.report.tests}

    def test_multi_run_transitions(self) -> None:
        self.assertEqual(
            {name: s.status for name, s in self.by_id.items()},
            {
                "always_pass": STABLE_PASS,
                "always_fail": STABLE_FAIL,
                "regressed": NEWLY_REGRESSED,
                "flip_flop": FLAKY,
                "recovered": FLAKY,
                "skip_then_fail": NEWLY_REGRESSED,
            },
        )
        self.assertEqual(self.by_id["flip_flop"].flips, 3)
        self.assertEqual(self.by_id["regressed"].flips, 1)

    def test_exact_pass_rates_and_p95(self) -> None:
        self.assertEqual(self.by_id["always_pass"].pass_rate, Fraction(1))
        self.assertEqual(self.by_id["recovered"].pass_rate, Fraction(3, 4))
        self.assertEqual(self.by_id["flip_flop"].pass_rate, Fraction(1, 2))
        self.assertEqual(self.by_id["always_pass"].duration_p95_s, 4.0)

    def test_skipped_runs_are_excluded(self) -> None:
        summary = self.by_id["skip_then_fail"]
        self.assertEqual((summary.passed, summary.failed, summary.skipped), (1, 1, 2))
        self.assertEqual(summary.pass_rate, Fraction(1, 2))
        self.assertEqual(summary.duration_p95_s, 4.0)
        self.assertNotIn("always_skip", self.by_id)
        self.assertEqual(self.report.skipped_only, ("pkg.mod::always_skip",))

    def test_missing_runs_are_not_counted(self) -> None:
        report = analyze_junit_runs(
            [junit(("t", PASSED, 1)), junit(("other", PASSED, 1)), junit(("t", PASSED, 3))]
        )
        summary = next(s for s in report.tests if s.test_id == "pkg.mod::t")
        self.assertEqual((summary.status, summary.passed, summary.skipped), (STABLE_PASS, 2, 0))

    def test_ranking_by_flakiness_then_failures(self) -> None:
        self.assertEqual(
            [s.test_id.split("::")[1] for s in self.report.tests],
            [
                "flip_flop",
                "skip_then_fail",
                "regressed",
                "recovered",
                "always_fail",
                "always_pass",
            ],
        )

    def test_json_is_deterministic_and_sorted(self) -> None:
        text = report_to_json(self.report)
        payload = json.loads(text)
        self.assertEqual(text, json.dumps(payload, indent=2, sort_keys=True) + "\n")
        self.assertEqual(payload["run_count"], 4)
        self.assertEqual(payload["skipped_only"], ["pkg.mod::always_skip"])
        self.assertEqual(
            payload["status_counts"],
            {FLAKY: 2, NEWLY_REGRESSED: 2, STABLE_FAIL: 1, STABLE_PASS: 1},
        )
        first = payload["tests"][0]
        self.assertEqual(
            first,
            {
                "rank": 1,
                "test_id": "pkg.mod::flip_flop",
                "status": FLAKY,
                "passed": 2,
                "failed": 2,
                "skipped": 0,
                "flips": 3,
                "pass_rate": "1/2",
                "flip_rate": "1",
                "duration_p95_s": 4.0,
            },
        )

    def test_markdown_table(self) -> None:
        markdown = report_to_markdown(self.report)
        lines = markdown.splitlines()
        self.assertEqual(lines[0], "## Flaky test triage (4 runs)")
        self.assertEqual(
            lines[2], "| Rank | Test | Status | Pass rate | Failures | Flips | p95 (s) |"
        )
        self.assertEqual(
            lines[4], "| 1 | `pkg.mod::flip_flop` | flaky | 1/2 (50.0%) | 2 | 3 | 4.000 |"
        )
        self.assertTrue(markdown.endswith("- `pkg.mod::always_skip`\n"))
        self.assertEqual(markdown, report_to_markdown(self.report))


if __name__ == "__main__":
    unittest.main()
