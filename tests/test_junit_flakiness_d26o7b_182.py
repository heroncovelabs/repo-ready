import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d26o7b_182 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    JunitParseError,
    TestResult,
    UnsafeXmlError,
    aggregate_runs,
    parse_junit_xml,
    to_json,
    to_markdown,
)


def _suite(cases: str) -> str:
    return f'<?xml version="1.0"?><testsuites><testsuite name="s">{cases}</testsuite></testsuites>'


def _run(**outcomes: str) -> list[TestResult]:
    return [TestResult(name, outcome, 1.0) for name, outcome in outcomes.items()]


class ParseTests(unittest.TestCase):
    def test_parses_outcomes_and_durations(self) -> None:
        results = parse_junit_xml(
            _suite(
                '<testcase classname="pkg.A" name="ok" time="0.5"/>'
                '<testcase classname="pkg.A" name="bad" time="1.25"><failure message="x"/></testcase>'
                '<testcase name="err"><error/></testcase>'
                '<testcase classname="pkg.B" name="skip"><skipped/></testcase>'
            )
        )
        self.assertEqual(
            results,
            [
                TestResult("pkg.A::ok", PASSED, 0.5),
                TestResult("pkg.A::bad", FAILED, 1.25),
                TestResult("err", FAILED, 0.0),
                TestResult("pkg.B::skip", SKIPPED, 0.0),
            ],
        )

    def test_single_testsuite_root_and_bytes(self) -> None:
        results = parse_junit_xml(b'<testsuite><testcase name="t" time="2"/></testsuite>')
        self.assertEqual(results, [TestResult("t", PASSED, 2.0)])

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), [])
        self.assertEqual(parse_junit_xml('<testsuite name="e" tests="0"></testsuite>'), [])

    def test_rejects_entity_payloads(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE t [<!ENTITY a "aaaa">]><testsuites>&a;</testsuites>',
            '<!DOCTYPE testsuites SYSTEM "file:///etc/passwd"><testsuites/>',
            '<!doctype testsuites><testsuites/>',
            b'<!DOCTYPE x [<!ENTITY lol "lol">]><testsuite/>',
        ]
        for payload in payloads:
            with self.subTest(payload=payload), self.assertRaises(UnsafeXmlError):
                parse_junit_xml(payload)

    def test_rejects_malformed_documents(self) -> None:
        bad = [
            "<testsuites>",
            "<report/>",
            '<testsuite><testcase name="t" time="abc"/></testsuite>',
            '<testsuite><testcase name="t" time="-1"/></testsuite>',
            '<testsuite><testcase name="t"/><testcase name="t"/></testsuite>',
            '<testsuite><testcase classname="c"/></testsuite>',
            b"\xff\xfe<testsuite/>",
        ]
        for document in bad:
            with self.subTest(document=document), self.assertRaises(JunitParseError):
                parse_junit_xml(document)


class AggregateTests(unittest.TestCase):
    def _by_id(self, runs: list[list[TestResult]]) -> dict[str, object]:
        return {s.test_id: s for s in aggregate_runs(runs)}

    def test_multi_run_transitions(self) -> None:
        runs = [
            _run(steady=PASSED, broken=FAILED, regress=PASSED, flip=PASSED, fixed=FAILED),
            _run(steady=PASSED, broken=FAILED, regress=PASSED, flip=FAILED, fixed=PASSED),
            _run(steady=PASSED, broken=FAILED, regress=FAILED, flip=PASSED, fixed=PASSED),
            _run(steady=PASSED, broken=FAILED, regress=FAILED, flip=FAILED, fixed=PASSED),
        ]
        stats = self._by_id(runs)
        self.assertEqual(stats["steady"].classification, STABLE_PASS)
        self.assertEqual(stats["broken"].classification, STABLE_FAIL)
        self.assertEqual(stats["regress"].classification, NEWLY_REGRESSED)
        self.assertEqual(stats["flip"].classification, FLAKY)
        self.assertEqual(stats["fixed"].classification, FLAKY)
        self.assertEqual(stats["flip"].transitions, 3)
        self.assertEqual(stats["flip"].pass_rate, Fraction(1, 2))
        self.assertEqual(stats["regress"].history, (PASSED, PASSED, FAILED, FAILED))

    def test_skipped_runs_are_ignored(self) -> None:
        runs = [
            _run(t=PASSED, never=SKIPPED),
            _run(t=SKIPPED, never=SKIPPED),
            _run(t=PASSED, never=SKIPPED),
        ]
        stats = aggregate_runs(runs)
        self.assertEqual([s.test_id for s in stats], ["t"])
        self.assertEqual(stats[0].classification, STABLE_PASS)
        self.assertEqual((stats[0].passes, stats[0].skips), (2, 1))
        self.assertEqual(stats[0].pass_rate, Fraction(1))

    def test_skip_between_pass_and_fail_is_regression(self) -> None:
        stats = aggregate_runs([_run(t=PASSED), _run(t=SKIPPED), _run(t=FAILED)])
        self.assertEqual(stats[0].classification, NEWLY_REGRESSED)
        self.assertEqual(stats[0].pass_rate, Fraction(1, 2))

    def test_exact_pass_rate_and_p95(self) -> None:
        runs = [[TestResult("t", PASSED if i % 3 else FAILED, float(i))] for i in range(1, 21)]
        (stats,) = aggregate_runs(runs)
        self.assertEqual(stats.pass_rate, Fraction(14, 20))
        self.assertEqual(stats.duration_p95, 19.0)
        self.assertEqual(aggregate_runs([[TestResult("t", PASSED, 3.0)]])[0].duration_p95, 3.0)

    def test_empty_runs(self) -> None:
        self.assertEqual(aggregate_runs([]), [])
        self.assertEqual(aggregate_runs([[], []]), [])
        self.assertEqual(to_json([]), "[]\n")
        self.assertEqual(len(to_markdown([]).splitlines()), 2)

    def test_ranking_by_flakiness_then_failures_then_id(self) -> None:
        runs = [
            _run(b=PASSED, a=PASSED, f=FAILED, z=PASSED, y=PASSED),
            _run(b=PASSED, a=PASSED, f=FAILED, z=FAILED, y=FAILED),
            _run(b=PASSED, a=PASSED, f=FAILED, z=PASSED, y=PASSED),
        ]
        self.assertEqual([s.test_id for s in aggregate_runs(runs)], ["y", "z", "f", "a", "b"])


class RenderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.runs = [
            parse_junit_xml(
                _suite(
                    '<testcase classname="m" name="a|b" time="0.1"/>'
                    '<testcase classname="m" name="c" time="0.2"><failure/></testcase>'
                )
            ),
            parse_junit_xml(
                _suite(
                    '<testcase classname="m" name="c" time="0.4"/>'
                    '<testcase classname="m" name="a|b" time="0.3"/>'
                )
            ),
        ]

    def test_json_is_sorted_and_deterministic(self) -> None:
        output = to_json(aggregate_runs(self.runs))
        self.assertEqual(output, to_json(aggregate_runs(self.runs)))
        data = json.loads(output)
        self.assertEqual([row["test_id"] for row in data], ["m::c", "m::a|b"])
        self.assertEqual(data[0]["pass_rate"], "1/2")
        self.assertEqual(data[0]["classification"], FLAKY)
        self.assertEqual(data[0]["duration_p95"], 0.4)
        self.assertEqual(list(data[0]), sorted(data[0]))

    def test_markdown_table(self) -> None:
        lines = to_markdown(aggregate_runs(self.runs)).splitlines()
        self.assertEqual(
            lines[0], "| Rank | Test | Classification | Pass rate | Failures | Transitions | p95 (s) |"
        )
        self.assertEqual(lines[2], "| 1 | `m::c` | flaky | 1/2 (50.00%) | 1 | 1 | 0.400 |")
        self.assertEqual(
            lines[3], "| 2 | `m::a\\|b` | stable_pass | 2/2 (100.00%) | 0 | 0 | 0.300 |"
        )


if __name__ == "__main__":
    unittest.main()
