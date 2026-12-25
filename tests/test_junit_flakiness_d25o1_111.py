import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d25o1_111 import (
    FAILED,
    FLAKY,
    NEVER_RUN,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    JUnitParseError,
    TestResult,
    aggregate_runs,
    parse_junit_xml,
    to_json,
    to_markdown,
)


def report(*cases: str) -> str:
    body = "".join(cases)
    return f'<?xml version="1.0"?><testsuites><testsuite name="s">{body}</testsuite></testsuites>'


def case(name: str, outcome: str = PASSED, time: str = "0.1") -> str:
    child = {
        PASSED: "",
        FAILED: '<failure message="boom">trace</failure>',
        SKIPPED: "<skipped/>",
        "error": '<error message="crash"/>',
    }[outcome]
    return f'<testcase classname="pkg.mod" name="{name}" time="{time}">{child}</testcase>'


def by_id(stats):
    return {s.test_id: s for s in stats}


class TestParse(unittest.TestCase):
    def test_outcomes_and_ids(self) -> None:
        results = parse_junit_xml(
            report(case("b", FAILED, "1.5"), case("a"), case("c", SKIPPED), case("d", "error"))
        )
        self.assertEqual(
            results,
            [
                TestResult("pkg.mod::a", PASSED, 0.1),
                TestResult("pkg.mod::b", FAILED, 1.5),
                TestResult("pkg.mod::c", SKIPPED, 0.1),
                TestResult("pkg.mod::d", FAILED, 0.1),
            ],
        )

    def test_single_testsuite_root_and_bytes(self) -> None:
        xml = b'<testsuite name="s"><testcase name="t"/></testsuite>'
        self.assertEqual(parse_junit_xml(xml), [TestResult("t", PASSED, 0.0)])

    def test_duplicate_case_keeps_worst_outcome(self) -> None:
        results = parse_junit_xml(report(case("t"), case("t", FAILED), case("t", SKIPPED)))
        self.assertEqual([r.outcome for r in results], [FAILED])

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), [])
        self.assertEqual(parse_junit_xml('<testsuite name="s" tests="0"></testsuite>'), [])

    def test_rejects_entity_payloads(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE lolz [<!ENTITY lol "lol">]>'
            "<testsuites><testsuite><testcase name='&lol;'/></testsuite></testsuites>",
            '<!DOCTYPE testsuites SYSTEM "file:///etc/passwd"><testsuites/>',
            '<!doctype testsuites><testsuites/>',
            '<testsuites><!ENTITY x "y"></testsuites>',
        ]
        for payload in payloads:
            with self.subTest(payload=payload), self.assertRaises(JUnitParseError):
                parse_junit_xml(payload)

    def test_rejects_malformed_input(self) -> None:
        for payload in ["<testsuites>", "<html/>", report(case("t", time="fast")),
                        report(case("t", time="-1")), "<testsuite><testcase/></testsuite>"]:
            with self.subTest(payload=payload), self.assertRaises(JUnitParseError):
                parse_junit_xml(payload)
        with self.assertRaises(JUnitParseError):
            parse_junit_xml(b"\xff\xfe")


class TestAggregate(unittest.TestCase):
    def runs(self, *outcome_rows, times=None):
        """Build runs for a single test ``t`` from one outcome per run."""
        times = times or ["0.1"] * len(outcome_rows)
        return [parse_junit_xml(report(case("t", o, tm))) for o, tm in zip(outcome_rows, times)]

    def classify(self, *outcomes):
        (stats,) = aggregate_runs(self.runs(*outcomes))
        return stats

    def test_multi_run_transitions(self) -> None:
        self.assertEqual(self.classify(PASSED, PASSED, PASSED).classification, STABLE_PASS)
        self.assertEqual(self.classify(FAILED, FAILED).classification, STABLE_FAIL)
        self.assertEqual(self.classify(PASSED, PASSED, FAILED, FAILED).classification, NEWLY_REGRESSED)
        self.assertEqual(self.classify(PASSED, FAILED, PASSED).classification, FLAKY)
        # Recovered after failing: not a new regression, so it counts as flaky.
        self.assertEqual(self.classify(FAILED, PASSED).classification, FLAKY)
        self.assertEqual(self.classify(PASSED, FAILED, PASSED, FAILED).classification, FLAKY)

    def test_exact_pass_rate_and_flakiness(self) -> None:
        stats = self.classify(PASSED, FAILED, PASSED)
        self.assertEqual(stats.pass_rate, Fraction(2, 3))
        self.assertEqual(stats.flips, 2)
        self.assertEqual(stats.flakiness, Fraction(1))
        self.assertEqual(stats.to_dict()["pass_rate"], "2/3")

    def test_skipped_runs_are_ignored_for_classification(self) -> None:
        stats = self.classify(PASSED, SKIPPED, PASSED, SKIPPED)
        self.assertEqual(stats.classification, STABLE_PASS)
        self.assertEqual((stats.passed, stats.failed, stats.skipped), (2, 0, 2))
        self.assertEqual(stats.pass_rate, Fraction(1))
        regressed = self.classify(PASSED, SKIPPED, FAILED)
        self.assertEqual(regressed.classification, NEWLY_REGRESSED)
        self.assertEqual(regressed.outcomes, (PASSED, SKIPPED, FAILED))

    def test_never_executed(self) -> None:
        stats = self.classify(SKIPPED, SKIPPED)
        self.assertEqual(stats.classification, NEVER_RUN)
        self.assertIsNone(stats.pass_rate)
        self.assertIsNone(stats.duration_p95)

    def test_duration_p95_nearest_rank(self) -> None:
        times = [str(t) for t in range(1, 21)]
        (stats,) = aggregate_runs(self.runs(*[PASSED] * 20, times=times))
        self.assertEqual(stats.duration_p95, 19.0)
        (single,) = aggregate_runs(self.runs(PASSED, SKIPPED, times=["2.5", "9"]))
        self.assertEqual(single.duration_p95, 2.5)

    def test_test_missing_from_some_runs(self) -> None:
        runs = [
            parse_junit_xml(report(case("a"), case("b"))),
            parse_junit_xml(report(case("a"))),
        ]
        stats = by_id(aggregate_runs(runs))
        self.assertEqual(stats["pkg.mod::b"].outcomes, (PASSED,))
        self.assertEqual(stats["pkg.mod::a"].outcomes, (PASSED, PASSED))

    def test_empty_runs(self) -> None:
        self.assertEqual(aggregate_runs([]), [])
        self.assertEqual(aggregate_runs([parse_junit_xml("<testsuites/>")]), [])


class TestReports(unittest.TestCase):
    def setUp(self) -> None:
        rows = [
            (case("stable"), case("broken", FAILED), case("flip"), case("regress")),
            (case("stable"), case("broken", FAILED), case("flip", FAILED), case("regress")),
            (case("stable"), case("broken", FAILED), case("flip"), case("regress", FAILED)),
        ]
        self.stats = aggregate_runs([parse_junit_xml(report(*row)) for row in rows])

    def test_ranking(self) -> None:
        self.assertEqual(
            [s.test_id for s in self.stats],
            ["pkg.mod::flip", "pkg.mod::regress", "pkg.mod::broken", "pkg.mod::stable"],
        )
        self.assertEqual(
            [s.classification for s in self.stats], [FLAKY, NEWLY_REGRESSED, STABLE_FAIL, STABLE_PASS]
        )

    def test_json_is_deterministic(self) -> None:
        output = to_json(self.stats)
        self.assertEqual(output, to_json(list(self.stats)))
        payload = json.loads(output)
        self.assertEqual(
            payload["summary"],
            {STABLE_PASS: 1, STABLE_FAIL: 1, FLAKY: 1, NEWLY_REGRESSED: 1, NEVER_RUN: 0},
        )
        self.assertEqual(payload["tests"][0]["test_id"], "pkg.mod::flip")
        self.assertEqual(payload["tests"][0]["pass_rate"], "2/3")
        self.assertEqual(output, json.dumps(payload, indent=2, sort_keys=True) + "\n")

    def test_markdown_table(self) -> None:
        lines = to_markdown(self.stats).splitlines()
        self.assertTrue(lines[0].startswith("| Rank | Test | Classification"))
        self.assertEqual(len(lines), 6)
        self.assertEqual(
            lines[2], "| 1 | `pkg.mod::flip` | flaky | 66.7% | 2 | 1 | 0 | 2 | 0.100 |"
        )
        self.assertIn("| 3 | `pkg.mod::broken` | stable_fail | 0.0% | 0 | 3 |", lines[4])

    def test_markdown_empty_and_escaping(self) -> None:
        self.assertIn("_no tests recorded_", to_markdown([]))
        stats = aggregate_runs([[TestResult("a|b", SKIPPED, 0.0)]])
        self.assertIn("`a\\|b` | skipped | n/a |", to_markdown(stats))


if __name__ == "__main__":
    unittest.main()
