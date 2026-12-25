import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d25o6a_070 import (
    ALL_SKIPPED,
    ERROR,
    FAILED,
    FLAKY,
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
    return f'<testsuites><testsuite name="s">{body}</testsuite></testsuites>'


def case(name: str, outcome: str = PASSED, time: str = "0.1") -> str:
    child = {
        PASSED: "",
        FAILED: '<failure message="boom"/>',
        ERROR: "<error/>",
        SKIPPED: "<skipped/>",
    }[outcome]
    return f'<testcase classname="pkg.T" name="{name}" time="{time}">{child}</testcase>'


def runs_of(name: str, *outcomes: str) -> list[list[TestResult]]:
    return [parse_junit_xml(report(case(name, o))) for o in outcomes]


class ParseTests(unittest.TestCase):
    def test_parses_outcomes_and_durations(self) -> None:
        results = parse_junit_xml(
            report(
                case("a"),
                case("b", FAILED, "1.5"),
                case("c", ERROR),
                case("d", SKIPPED),
            )
        )
        self.assertEqual(
            [(r.test_id, r.outcome) for r in results],
            [
                ("pkg.T::a", PASSED),
                ("pkg.T::b", FAILED),
                ("pkg.T::c", ERROR),
                ("pkg.T::d", SKIPPED),
            ],
        )
        self.assertEqual(results[1].duration, 1.5)

    def test_accepts_single_testsuite_root_and_bytes(self) -> None:
        doc = b'<testsuite name="s"><testcase name="only"/></testsuite>'
        self.assertEqual(parse_junit_xml(doc), [TestResult("only", PASSED, 0.0)])

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), [])
        self.assertEqual(parse_junit_xml(report()), [])
        self.assertEqual(aggregate_runs([[], []]), [])

    def test_rejects_entity_payload(self) -> None:
        payload = (
            '<?xml version="1.0"?>\n'
            '<!DOCTYPE lolz [<!ENTITY lol "lol"><!ENTITY lol2 "&lol;&lol;">]>\n'
            '<testsuites><testsuite><testcase name="&lol2;"/></testsuite></testsuites>'
        )
        with self.assertRaises(JUnitParseError):
            parse_junit_xml(payload)
        with self.assertRaises(JUnitParseError):
            parse_junit_xml(payload.encode())

    def test_rejects_doctype_case_insensitively(self) -> None:
        with self.assertRaises(JUnitParseError):
            parse_junit_xml('<!doctype testsuites SYSTEM "file:///etc/passwd"><testsuites/>')

    def test_rejects_malformed_documents(self) -> None:
        for doc in ("<testsuites>", "<html/>", report(case("a", time="soon"))):
            with self.subTest(doc=doc), self.assertRaises(JUnitParseError):
                parse_junit_xml(doc)


class AggregateTests(unittest.TestCase):
    def classify(self, *outcomes: str) -> str:
        (stats,) = aggregate_runs(runs_of("t", *outcomes))
        return stats.classification

    def test_multi_run_transitions(self) -> None:
        self.assertEqual(self.classify(PASSED, PASSED, PASSED), STABLE_PASS)
        self.assertEqual(self.classify(FAILED, ERROR, FAILED), STABLE_FAIL)
        self.assertEqual(self.classify(PASSED, PASSED, FAILED), NEWLY_REGRESSED)
        self.assertEqual(self.classify(PASSED, FAILED, ERROR), NEWLY_REGRESSED)
        self.assertEqual(self.classify(PASSED, FAILED, PASSED), FLAKY)
        self.assertEqual(self.classify(FAILED, PASSED, PASSED), FLAKY)

    def test_skipped_runs_are_ignored(self) -> None:
        (stats,) = aggregate_runs(runs_of("t", PASSED, SKIPPED, FAILED, SKIPPED))
        self.assertEqual(stats.classification, NEWLY_REGRESSED)
        self.assertEqual((stats.passes, stats.failures, stats.skips), (1, 1, 2))
        self.assertEqual(stats.pass_rate, Fraction(1, 2))

    def test_always_skipped(self) -> None:
        (stats,) = aggregate_runs(runs_of("t", SKIPPED, SKIPPED))
        self.assertEqual(stats.classification, ALL_SKIPPED)
        self.assertIsNone(stats.pass_rate)
        self.assertEqual(stats.duration_p95, 0.0)

    def test_exact_pass_rate_and_p95(self) -> None:
        times = [str(t) for t in range(1, 21)]
        outcomes = [FAILED if i % 3 == 0 else PASSED for i in range(20)]
        runs = [[TestResult("t", o, float(t))] for o, t in zip(outcomes, times)]
        (stats,) = aggregate_runs(runs)
        self.assertEqual(stats.pass_rate, Fraction(13, 20))
        self.assertEqual(stats.duration_p95, 19.0)

    def test_ranked_by_flakiness_then_failures(self) -> None:
        history = {
            "stable": (PASSED, PASSED, PASSED),
            "flaky": (PASSED, FAILED, PASSED),
            "broken": (FAILED, FAILED, FAILED),
            "regressed": (PASSED, PASSED, FAILED),
        }
        runs = [
            parse_junit_xml(report(*(case(name, o[i]) for name, o in history.items())))
            for i in range(3)
        ]
        ranked = [s.test_id for s in aggregate_runs(runs)]
        self.assertEqual(
            ranked,
            ["pkg.T::flaky", "pkg.T::regressed", "pkg.T::broken", "pkg.T::stable"],
        )


class RenderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.runs = [
            parse_junit_xml(report(case("b"), case("a|pipe", FAILED))),
            parse_junit_xml(report(case("a|pipe"), case("b", time="0.3"))),
        ]

    def test_json_is_deterministic_and_sorted(self) -> None:
        forward = to_json(aggregate_runs(self.runs))
        self.assertEqual(forward, to_json(list(reversed(aggregate_runs(self.runs)))))
        rows = json.loads(forward)["tests"]
        self.assertEqual([r["test_id"] for r in rows], ["pkg.T::a|pipe", "pkg.T::b"])
        self.assertEqual(rows[0]["pass_rate"], "1/2")
        self.assertEqual(rows[0]["flip_rate"], "1/1")
        self.assertEqual(rows[1]["duration_p95"], 0.3)
        self.assertEqual(list(rows[0]), sorted(rows[0]))

    def test_markdown_table(self) -> None:
        lines = to_markdown(aggregate_runs(self.runs)).splitlines()
        self.assertTrue(lines[0].startswith("| Rank | Test |"))
        self.assertEqual(
            lines[2], "| 1 | `pkg.T::a\\|pipe` | flaky | 1/2 | 1/1 | 1 | 0 | 0.100 |"
        )
        self.assertEqual(
            lines[3], "| 2 | `pkg.T::b` | stable_pass | 1/1 | 0/1 | 0 | 0 | 0.300 |"
        )

    def test_markdown_empty(self) -> None:
        self.assertEqual(len(to_markdown([]).splitlines()), 2)


if __name__ == "__main__":
    unittest.main()
