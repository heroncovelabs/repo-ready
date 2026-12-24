import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_m23_a01 import (
    FAILED,
    FLAKY,
    NEVER_RUN,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    JUnitParseError,
    classify_runs,
    parse_junit_xml,
    to_json,
    to_markdown,
)


def _report(**cases: str) -> str:
    """Build a report from ``name=outcome`` pairs (outcome: P, F, E or S)."""
    body = {
        "P": "",
        "F": "<failure message='boom'/>",
        "E": "<error/>",
        "S": "<skipped/>",
    }
    testcases = "".join(
        f"<testcase classname='pkg.mod' name='{name}' time='1.5'>{body[code]}</testcase>"
        for name, code in cases.items()
    )
    return f"<testsuites><testsuite name='s'>{testcases}</testsuite></testsuites>"


def _by_id(stats):
    return {s.test_id: s for s in stats}


class ParseTests(unittest.TestCase):
    def test_parses_outcomes_and_durations(self) -> None:
        results = parse_junit_xml(_report(a="P", b="F", c="E", d="S"))
        self.assertEqual(
            {tid: r.outcome for tid, r in results.items()},
            {
                "pkg.mod.a": PASSED,
                "pkg.mod.b": FAILED,
                "pkg.mod.c": FAILED,
                "pkg.mod.d": SKIPPED,
            },
        )
        self.assertEqual(results["pkg.mod.a"].duration, 1.5)

    def test_single_testsuite_root_and_bytes(self) -> None:
        xml = b"<?xml version='1.0' encoding='UTF-8'?><testsuite><testcase name='t'/></testsuite>"
        results = parse_junit_xml(xml)
        self.assertEqual(results["t"].outcome, PASSED)
        self.assertEqual(results["t"].duration, 0.0)

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), {})
        self.assertEqual(parse_junit_xml("<testsuites><testsuite/></testsuites>"), {})

    def test_duplicate_case_keeps_worst_outcome(self) -> None:
        xml = (
            "<testsuite><testcase name='t' time='2'/>"
            "<testcase name='t' time='1'><failure/></testcase></testsuite>"
        )
        result = parse_junit_xml(xml)["t"]
        self.assertEqual((result.outcome, result.duration), (FAILED, 2.0))

    def test_rejects_entity_payloads(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE lolz [<!ENTITY lol "lol">]>'
            "<testsuites><testsuite name='&lol;'/></testsuites>",
            '<!DOCTYPE x SYSTEM "file:///etc/passwd"><testsuites/>',
            "<!doctype testsuites><testsuites/>",
            '<testsuites><!ENTITY x "y"></testsuites>',
            b'<!DOCTYPE t [<!ENTITY a "b">]><testsuites/>',
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaisesRegex(JUnitParseError, "DOCTYPE/ENTITY"):
                    parse_junit_xml(payload)

    def test_rejects_malformed_input(self) -> None:
        for payload in [
            "",
            "<testsuites>",
            "<html/>",
            "<testsuite><testcase/></testsuite>",
            "<testsuite><testcase name='t' time='abc'/></testsuite>",
            "<testsuite><testcase name='t' time='-1'/></testsuite>",
            b"\xff\xfe<testsuites/>",
        ]:
            with self.subTest(payload=payload):
                with self.assertRaises(JUnitParseError):
                    parse_junit_xml(payload)


class ClassifyTests(unittest.TestCase):
    def test_multi_run_transitions(self) -> None:
        runs = [
            parse_junit_xml(_report(ok="P", bad="F", flip="P", regress="P", fixed="F")),
            parse_junit_xml(_report(ok="P", bad="F", flip="F", regress="P", fixed="F")),
            parse_junit_xml(_report(ok="P", bad="F", flip="P", regress="F", fixed="P")),
            parse_junit_xml(_report(ok="P", bad="F", flip="F", regress="F", fixed="P")),
        ]
        stats = _by_id(classify_runs(runs))
        self.assertEqual(stats["pkg.mod.ok"].classification, STABLE_PASS)
        self.assertEqual(stats["pkg.mod.bad"].classification, STABLE_FAIL)
        self.assertEqual(stats["pkg.mod.flip"].classification, FLAKY)
        self.assertEqual(stats["pkg.mod.regress"].classification, NEWLY_REGRESSED)
        self.assertEqual(stats["pkg.mod.fixed"].classification, FLAKY)

        flip = stats["pkg.mod.flip"]
        self.assertEqual(flip.flips, 3)
        self.assertEqual(flip.flakiness, Fraction(1))
        self.assertEqual(flip.pass_rate, Fraction(1, 2))
        self.assertEqual(stats["pkg.mod.regress"].flakiness, Fraction(1, 3))
        self.assertEqual(stats["pkg.mod.ok"].pass_rate, Fraction(1))
        self.assertEqual(stats["pkg.mod.bad"].pass_rate, Fraction(0))

    def test_skipped_and_missing_runs_are_ignored(self) -> None:
        runs = [
            parse_junit_xml(_report(t="P", never="S")),
            parse_junit_xml(_report(t="S", never="S")),
            parse_junit_xml(_report(never="S")),
            parse_junit_xml(_report(t="F", never="S")),
        ]
        stats = _by_id(classify_runs(runs))
        t = stats["pkg.mod.t"]
        self.assertEqual(t.history, (PASSED, SKIPPED, None, FAILED))
        self.assertEqual((t.passes, t.failures, t.skips), (1, 1, 1))
        self.assertEqual(t.classification, NEWLY_REGRESSED)
        never = stats["pkg.mod.never"]
        self.assertEqual(never.classification, NEVER_RUN)
        self.assertIsNone(never.pass_rate)
        self.assertIsNone(never.duration_p95)
        self.assertEqual(never.flakiness, 0)

    def test_regression_requires_failing_tail(self) -> None:
        runs = [parse_junit_xml(_report(t=code)) for code in "PFP"]
        self.assertEqual(classify_runs(runs)[0].classification, FLAKY)

    def test_empty_runs(self) -> None:
        self.assertEqual(classify_runs([]), [])
        self.assertEqual(classify_runs([parse_junit_xml("<testsuites/>")]), [])

    def test_duration_p95_nearest_rank(self) -> None:
        runs = [
            {"t": parse_junit_xml(f"<testsuite><testcase name='t' time='{i}'/></testsuite>")["t"]}
            for i in range(20, 0, -1)
        ]
        self.assertEqual(classify_runs(runs)[0].duration_p95, 19.0)
        single = [parse_junit_xml("<testsuite><testcase name='t' time='0.25'/></testsuite>")]
        self.assertEqual(classify_runs(single)[0].duration_p95, 0.25)

    def test_ranking_by_flakiness_then_failures_then_id(self) -> None:
        runs = [
            parse_junit_xml(_report(a="P", b="F", c="P", d="P", e="F")),
            parse_junit_xml(_report(a="P", b="F", c="F", d="F", e="P")),
            parse_junit_xml(_report(a="P", b="F", c="P", d="F", e="F")),
        ]
        order = [s.test_id.rsplit(".", 1)[1] for s in classify_runs(runs)]
        # c: flakiness 1, e: 1 with 2 failures; d: 1/2; b: 0 with 3 failures.
        self.assertEqual(order, ["e", "c", "d", "b", "a"])


class RenderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.runs = [
            parse_junit_xml(_report(z="P", a="F", m="S")),
            parse_junit_xml(_report(z="F", a="F", m="S")),
        ]

    def test_json_is_deterministic_and_sorted(self) -> None:
        output = to_json(classify_runs(self.runs))
        self.assertEqual(output, to_json(classify_runs(list(self.runs))))
        data = json.loads(output)
        self.assertEqual(
            [t["test_id"] for t in data["tests"]],
            ["pkg.mod.z", "pkg.mod.a", "pkg.mod.m"],
        )
        self.assertEqual(
            data["tests"][0],
            {
                "classification": NEWLY_REGRESSED,
                "duration_p95": 1.5,
                "executed": 2,
                "failures": 1,
                "flakiness": 1.0,
                "flips": 1,
                "history": "PF",
                "pass_rate": 0.5,
                "passes": 1,
                "rank": 1,
                "skips": 0,
                "test_id": "pkg.mod.z",
            },
        )
        self.assertEqual(output, json.dumps(data, indent=2, sort_keys=True) + "\n")

    def test_markdown_table(self) -> None:
        lines = to_markdown(classify_runs(self.runs)).splitlines()
        self.assertEqual(len(lines), 5)
        self.assertTrue(lines[0].startswith("| Rank | Test | Classification |"))
        self.assertEqual(
            lines[2],
            "| 1 | `pkg.mod.z` | newly_regressed | 1.00 | 1 | 50.00% | 1.500 | `PF` |",
        )
        self.assertIn("| n/a | n/a | `SS` |", lines[4])

    def test_markdown_escapes_pipes_and_handles_empty(self) -> None:
        runs = [parse_junit_xml("<testsuite><testcase name='a|b'/></testsuite>")]
        self.assertIn("`a\\|b`", to_markdown(classify_runs(runs)))
        self.assertEqual(len(to_markdown([]).splitlines()), 2)


if __name__ == "__main__":
    unittest.main()
