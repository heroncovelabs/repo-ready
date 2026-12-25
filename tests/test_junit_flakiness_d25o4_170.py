import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d25o4_170 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    JUnitParseError,
    TestResult,
    classify_runs,
    parse_junit_xml,
    render_json,
    render_markdown,
)


def _report(*cases: tuple[str, str, float]) -> str:
    """Build a JUnit document from (name, outcome, duration) tuples."""
    body = []
    for name, outcome, duration in cases:
        child = {FAILED: "<failure message='boom'/>", SKIPPED: "<skipped/>"}.get(outcome, "")
        body.append(f'<testcase classname="pkg.Mod" name="{name}" time="{duration}">{child}</testcase>')
    return f'<?xml version="1.0"?><testsuites><testsuite name="s">{"".join(body)}</testsuite></testsuites>'


def _by_id(report):
    return {stats.test_id: stats for stats in report.tests}


class ParseTests(unittest.TestCase):
    def test_parses_outcomes_and_durations(self) -> None:
        xml = (
            "<testsuites><testsuite name='a'>"
            "<testcase classname='c' name='ok' time='0.5'/>"
            "<testcase classname='c' name='bad' time='1.25'><failure/></testcase>"
            "<testcase classname='c' name='err'><error/></testcase>"
            "<testcase name='skip'><skipped/></testcase>"
            "</testsuite></testsuites>"
        )
        self.assertEqual(
            parse_junit_xml(xml),
            [
                TestResult("c::bad", FAILED, 1.25),
                TestResult("c::err", FAILED, 0.0),
                TestResult("c::ok", PASSED, 0.5),
                TestResult("skip", SKIPPED, 0.0),
            ],
        )

    def test_accepts_bare_testsuite_root_and_bytes(self) -> None:
        xml = b"<?xml version='1.0' encoding='UTF-8'?><testsuite><testcase name='t' time='2'/></testsuite>"
        self.assertEqual(parse_junit_xml(xml), [TestResult("t", PASSED, 2.0)])

    def test_duplicate_case_in_one_run_keeps_worst_outcome(self) -> None:
        xml = _report(("t", PASSED, 1.0), ("t", FAILED, 3.0), ("t", SKIPPED, 0.0))
        self.assertEqual(parse_junit_xml(xml), [TestResult("pkg.Mod::t", FAILED, 3.0)])

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), [])
        self.assertEqual(parse_junit_xml("<testsuites><testsuite name='e'/></testsuites>"), [])

    def test_rejects_entity_payloads(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE t [<!ENTITY x "boom">]><testsuites>&x;</testsuites>',
            '<!DOCTYPE testsuites SYSTEM "file:///etc/passwd"><testsuites/>',
            "<testsuites><!-- <!ENTITY sneaky 'x'> --></testsuites>",
            "<!doctype testsuites><testsuites/>",
        ]
        for payload in payloads:
            with self.subTest(payload=payload), self.assertRaises(JUnitParseError):
                parse_junit_xml(payload)

    def test_rejects_non_utf8_bytes(self) -> None:
        payload = '<!DOCTYPE t [<!ENTITY x "y">]><testsuites/>'.encode("utf-16")
        with self.assertRaises(JUnitParseError):
            parse_junit_xml(payload)

    def test_rejects_malformed_input(self) -> None:
        for payload in ["<testsuites>", "<report/>", "<testsuite><testcase time='1'/></testsuite>",
                        "<testsuite><testcase name='t' time='-1'/></testsuite>",
                        "<testsuite><testcase name='t' time='abc'/></testsuite>"]:
            with self.subTest(payload=payload), self.assertRaises(JUnitParseError):
                parse_junit_xml(payload)


class ClassifyTests(unittest.TestCase):
    def setUp(self) -> None:
        runs = [
            _report(("steady", PASSED, 1.0), ("broken", FAILED, 2.0), ("regress", PASSED, 1.0),
                    ("flip", PASSED, 0.1), ("recovered", FAILED, 0.2), ("ghost", SKIPPED, 0.0),
                    ("sometimes", SKIPPED, 0.0)),
            _report(("steady", PASSED, 2.0), ("broken", FAILED, 2.0), ("regress", PASSED, 1.0),
                    ("flip", FAILED, 0.3), ("recovered", PASSED, 0.2), ("ghost", SKIPPED, 0.0),
                    ("sometimes", PASSED, 4.0)),
            _report(("steady", PASSED, 3.0), ("broken", FAILED, 2.0), ("regress", FAILED, 5.0),
                    ("flip", PASSED, 0.2), ("recovered", PASSED, 0.2), ("ghost", SKIPPED, 0.0),
                    ("sometimes", SKIPPED, 0.0)),
            _report(("steady", PASSED, 4.0), ("broken", FAILED, 2.0), ("regress", FAILED, 6.0),
                    ("flip", FAILED, 0.4), ("recovered", PASSED, 0.2), ("ghost", SKIPPED, 0.0),
                    ("sometimes", SKIPPED, 0.0)),
        ]
        self.report = classify_runs([parse_junit_xml(run) for run in runs])
        self.stats = _by_id(self.report)

    def test_multi_run_transitions(self) -> None:
        expected = {
            "pkg.Mod::steady": STABLE_PASS,
            "pkg.Mod::broken": STABLE_FAIL,
            "pkg.Mod::regress": NEWLY_REGRESSED,
            "pkg.Mod::flip": FLAKY,
            "pkg.Mod::recovered": FLAKY,
            "pkg.Mod::sometimes": STABLE_PASS,
        }
        self.assertEqual({k: v.classification for k, v in self.stats.items()}, expected)

    def test_exact_pass_rates_and_flakiness(self) -> None:
        self.assertEqual(self.stats["pkg.Mod::flip"].pass_rate, Fraction(1, 2))
        self.assertEqual(self.stats["pkg.Mod::flip"].flakiness, Fraction(1))
        self.assertEqual(self.stats["pkg.Mod::recovered"].pass_rate, Fraction(3, 4))
        self.assertEqual(self.stats["pkg.Mod::recovered"].flakiness, Fraction(1, 3))
        self.assertEqual(self.stats["pkg.Mod::broken"].pass_rate, Fraction(0))
        self.assertEqual(self.stats["pkg.Mod::steady"].pass_rate, Fraction(1))

    def test_skipped_runs_are_counted_but_not_classified(self) -> None:
        sometimes = self.stats["pkg.Mod::sometimes"]
        self.assertEqual((sometimes.passed, sometimes.failed, sometimes.skipped), (1, 0, 3))
        self.assertEqual(sometimes.outcomes, (SKIPPED, PASSED, SKIPPED, SKIPPED))
        self.assertEqual(sometimes.duration_p95, 4.0)
        self.assertEqual(self.report.skipped_only, ("pkg.Mod::ghost",))
        self.assertNotIn("pkg.Mod::ghost", self.stats)

    def test_duration_p95_nearest_rank(self) -> None:
        self.assertEqual(self.stats["pkg.Mod::steady"].duration_p95, 4.0)
        many = [[TestResult("t", PASSED, float(i))] for i in range(1, 21)]
        self.assertEqual(classify_runs(many).tests[0].duration_p95, 19.0)

    def test_ranking_by_flakiness_then_failures(self) -> None:
        self.assertEqual(
            [stats.test_id for stats in self.report.tests],
            [
                "pkg.Mod::flip",
                "pkg.Mod::regress",
                "pkg.Mod::recovered",
                "pkg.Mod::broken",
                "pkg.Mod::sometimes",
                "pkg.Mod::steady",
            ],
        )

    def test_tests_missing_from_some_runs(self) -> None:
        runs = [[TestResult("a", PASSED, 1.0)], [], [TestResult("a", FAILED, 1.0)]]
        stats = classify_runs(runs).tests[0]
        self.assertEqual(stats.classification, NEWLY_REGRESSED)
        self.assertEqual(stats.outcomes, (PASSED, FAILED))

    def test_empty_runs(self) -> None:
        report = classify_runs([parse_junit_xml("<testsuites/>")])
        self.assertEqual((report.tests, report.skipped_only, report.run_count), ((), (), 1))
        self.assertIn("_no executed tests_", render_markdown(report))
        self.assertEqual(json.loads(render_json(report)), {"run_count": 1, "skipped_only": [], "tests": []})


class RenderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.runs = [
            [TestResult("b|pipe", PASSED, 1.0), TestResult("a", PASSED, 1.0), TestResult("s", SKIPPED, 0.0)],
            [TestResult("a", FAILED, 2.0), TestResult("b|pipe", PASSED, 1.5)],
        ]
        self.report = classify_runs(self.runs)

    def test_json_is_deterministic_and_sorted(self) -> None:
        text = render_json(self.report)
        shuffled = classify_runs([list(reversed(run)) for run in self.runs])
        self.assertEqual(text, render_json(shuffled))
        data = json.loads(text)
        self.assertEqual(text, json.dumps(data, indent=2, sort_keys=True) + "\n")
        self.assertEqual(data["skipped_only"], ["s"])
        self.assertEqual(
            data["tests"][0],
            {
                "classification": NEWLY_REGRESSED,
                "duration_p95": 2.0,
                "failed": 1,
                "flakiness": "1/1",
                "outcomes": [PASSED, FAILED],
                "pass_rate": "1/2",
                "passed": 1,
                "skipped": 0,
                "test_id": "a",
            },
        )

    def test_markdown_table(self) -> None:
        lines = render_markdown(self.report).splitlines()
        self.assertEqual(lines[0], "# Flaky test triage (2 runs)")
        self.assertEqual(lines[4], "| 1 | a | newly_regressed | 1/1 | 1 | 1 | 0 | 1/2 | 2.000 |")
        self.assertEqual(lines[5], "| 2 | b\\|pipe | stable_pass | 0/1 | 0 | 2 | 0 | 1/1 | 1.500 |")
        self.assertEqual(lines[-1], "- s")


if __name__ == "__main__":
    unittest.main()
