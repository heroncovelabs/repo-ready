import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d26o8a_107 import (
    FAILED,
    FLAKY,
    NEVER_RUN,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    TestExecution,
    classify_runs,
    parse_junit_run,
    render_json,
    render_markdown,
)


def _report(*cases: str) -> str:
    body = "\n".join(cases)
    return f'<?xml version="1.0"?>\n<testsuites><testsuite name="s">{body}</testsuite></testsuites>'


def _case(name: str, outcome: str, time: str = "1.0") -> str:
    inner = {PASSED: "", FAILED: "<failure message='boom'/>", SKIPPED: "<skipped/>"}[outcome]
    return f'<testcase classname="pkg" name="{name}" time="{time}">{inner}</testcase>'


def _by_id(results):
    return {r.test_id: r for r in results}


class ParseJunitRunTests(unittest.TestCase):
    def test_parses_outcomes_and_durations(self) -> None:
        xml = _report(
            _case("ok", PASSED, "0.5"),
            _case("bad", FAILED),
            '<testcase classname="pkg" name="err"><error/></testcase>',
            _case("skip", SKIPPED),
        )
        self.assertEqual(
            parse_junit_run(xml),
            (
                TestExecution("pkg.ok", PASSED, 0.5),
                TestExecution("pkg.bad", FAILED, 1.0),
                TestExecution("pkg.err", FAILED, None),
                TestExecution("pkg.skip", SKIPPED, 1.0),
            ),
        )

    def test_single_testsuite_root(self) -> None:
        xml = '<testsuite name="s"><testcase name="t"/></testsuite>'
        self.assertEqual(parse_junit_run(xml), (TestExecution("t", PASSED, None),))

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_run("<testsuites/>"), ())
        self.assertEqual(parse_junit_run('<testsuites><testsuite name="e"/></testsuites>'), ())
        self.assertEqual(classify_runs([parse_junit_run("<testsuites/>")]), [])
        self.assertEqual(classify_runs([]), [])

    def test_rejects_entity_payloads(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE t [<!ENTITY x "y">]><testsuites>&x;</testsuites>',
            '<!DOCTYPE testsuites SYSTEM "file:///etc/passwd"><testsuites/>',
            '<!doctype testsuites><testsuites/>',
            '<testsuites><!ENTITY x "y"></testsuites>',
        ]
        for payload in payloads:
            with self.subTest(payload=payload), self.assertRaisesRegex(ValueError, "DOCTYPE"):
                parse_junit_run(payload)

    def test_rejects_malformed_and_unexpected_input(self) -> None:
        with self.assertRaisesRegex(ValueError, "malformed"):
            parse_junit_run("<testsuites>")
        with self.assertRaisesRegex(ValueError, "root"):
            parse_junit_run("<report/>")
        with self.assertRaisesRegex(ValueError, "invalid time"):
            parse_junit_run(_report(_case("t", PASSED, "-1")))
        with self.assertRaises(TypeError):
            parse_junit_run(b"<testsuites/>")  # type: ignore[arg-type]


class ClassifyRunsTests(unittest.TestCase):
    def _classify(self, *histories: tuple[str, list[str]]):
        runs_count = len(histories[0][1])
        runs = [
            parse_junit_run(_report(*(_case(name, h[i]) for name, h in histories)))
            for i in range(runs_count)
        ]
        return _by_id(classify_runs(runs))

    def test_multi_run_transitions(self) -> None:
        results = self._classify(
            ("always_ok", [PASSED, PASSED, PASSED, PASSED]),
            ("always_bad", [FAILED, FAILED, FAILED, FAILED]),
            ("regressed", [PASSED, PASSED, FAILED, FAILED]),
            ("flip", [PASSED, FAILED, PASSED, FAILED]),
            ("recovered", [FAILED, FAILED, PASSED, PASSED]),
        )
        self.assertEqual(results["pkg.always_ok"].classification, STABLE_PASS)
        self.assertEqual(results["pkg.always_bad"].classification, STABLE_FAIL)
        self.assertEqual(results["pkg.regressed"].classification, NEWLY_REGRESSED)
        self.assertEqual(results["pkg.flip"].classification, FLAKY)
        self.assertEqual(results["pkg.recovered"].classification, FLAKY)
        self.assertEqual(results["pkg.flip"].transitions, 3)
        self.assertEqual(results["pkg.regressed"].transitions, 1)
        self.assertEqual(results["pkg.always_ok"].transitions, 0)
        self.assertEqual(results["pkg.flip"].pass_rate, Fraction(1, 2))
        self.assertEqual(results["pkg.always_bad"].pass_rate, Fraction(0))

    def test_skipped_runs_are_ignored_for_classification(self) -> None:
        results = self._classify(
            ("mostly_skipped", [PASSED, SKIPPED, SKIPPED, PASSED]),
            ("regress_skip", [PASSED, SKIPPED, FAILED, SKIPPED]),
            ("never", [SKIPPED, SKIPPED, SKIPPED, SKIPPED]),
        )
        mostly = results["pkg.mostly_skipped"]
        self.assertEqual(mostly.classification, STABLE_PASS)
        self.assertEqual((mostly.passes, mostly.failures, mostly.skips), (2, 0, 2))
        self.assertEqual(mostly.pass_rate, Fraction(1))
        self.assertEqual(results["pkg.regress_skip"].classification, NEWLY_REGRESSED)
        never = results["pkg.never"]
        self.assertEqual(never.classification, NEVER_RUN)
        self.assertIsNone(never.pass_rate)
        self.assertIsNone(never.duration_p95)

    def test_missing_runs_and_exact_pass_rate(self) -> None:
        runs = [
            parse_junit_run(_report(_case("a", PASSED), _case("b", PASSED))),
            parse_junit_run(_report(_case("a", FAILED))),
            parse_junit_run(_report(_case("a", PASSED), _case("b", PASSED))),
        ]
        results = _by_id(classify_runs(runs))
        self.assertEqual(results["pkg.a"].pass_rate, Fraction(2, 3))
        self.assertEqual(results["pkg.b"].history, (PASSED, None, PASSED))
        self.assertEqual(results["pkg.b"].classification, STABLE_PASS)

    def test_duplicate_cases_in_one_run_take_worst_outcome(self) -> None:
        run = parse_junit_run(_report(_case("t", FAILED, "1"), _case("t", PASSED, "3")))
        (result,) = classify_runs([run])
        self.assertEqual(result.history, (FAILED,))
        self.assertEqual(result.duration_p95, 3.0)

    def test_duration_p95_nearest_rank(self) -> None:
        runs = [parse_junit_run(_report(_case("t", PASSED, str(t)))) for t in range(1, 21)]
        runs.append(parse_junit_run(_report(_case("t", SKIPPED, "999"))))
        (result,) = classify_runs(runs)
        self.assertEqual(result.duration_p95, 19.0)


class RenderTests(unittest.TestCase):
    def setUp(self) -> None:
        histories = {
            "stable": [PASSED, PASSED, PASSED],
            "flip": [PASSED, FAILED, PASSED],
            "broken": [FAILED, FAILED, FAILED],
            "regressed": [PASSED, PASSED, FAILED],
            "a|pipe": [PASSED, FAILED, PASSED],
        }
        self.runs = [
            parse_junit_run(_report(*(_case(n, h[i]) for n, h in histories.items())))
            for i in range(3)
        ]

    def test_ranking_by_flakiness_then_failures(self) -> None:
        order = [r.test_id for r in classify_runs(self.runs)]
        self.assertEqual(
            order,
            ["pkg.a|pipe", "pkg.flip", "pkg.regressed", "pkg.broken", "pkg.stable"],
        )

    def test_json_is_deterministic_and_sorted(self) -> None:
        first = render_json(classify_runs(self.runs))
        second = render_json(classify_runs([run[::-1] for run in self.runs]))
        self.assertEqual(first, second)
        payload = json.loads(first)
        self.assertEqual(payload[0]["test_id"], "pkg.a|pipe")
        self.assertEqual(payload[0]["pass_rate"], "2/3")
        self.assertEqual(list(payload[0]), sorted(payload[0]))

    def test_markdown_table(self) -> None:
        lines = render_markdown(classify_runs(self.runs)).splitlines()
        self.assertEqual(len(lines), 7)
        self.assertTrue(lines[0].startswith("| Rank | Test |"))
        self.assertEqual(
            lines[2], "| 1 | pkg.a\\|pipe | flaky | 2 | 1 | 2/3 (66.67%) | 1.000 |"
        )
        self.assertEqual(
            lines[6], "| 5 | pkg.stable | stable_pass | 0 | 0 | 1/1 (100.00%) | 1.000 |"
        )


if __name__ == "__main__":
    unittest.main()
