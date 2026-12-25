import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d25o3_131 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    TestObservation,
    aggregate_runs,
    analyze_junit_runs,
    parse_junit_run,
    render_json,
    render_markdown,
)


def _run(**outcomes: str) -> str:
    """Build a JUnit report with one case per keyword: P(ass), F(ail), E(rror), S(kip)."""
    bodies = {
        "P": "",
        "F": "<failure message='boom'>trace</failure>",
        "E": "<error message='crash'/>",
        "S": "<skipped/>",
    }
    cases = "".join(
        f'<testcase classname="pkg.mod" name="{name}" time="1.0">{bodies[code]}</testcase>'
        for name, code in outcomes.items()
    )
    return f'<testsuites><testsuite name="s">{cases}</testsuite></testsuites>'


class ParseJunitRunTests(unittest.TestCase):
    def test_parses_outcomes_and_durations(self) -> None:
        xml = (
            '<?xml version="1.0"?><testsuites><testsuite name="a">'
            '<testcase classname="c" name="ok" time="0.25"/>'
            '<testcase classname="c" name="bad"><failure>hunter2</failure></testcase>'
            '<testcase name="err"><error/></testcase>'
            '<testcase classname="c" name="skip" time=""><skipped/></testcase>'
            "</testsuite></testsuites>"
        )
        self.assertEqual(
            parse_junit_run(xml),
            (
                TestObservation("c.ok", PASSED, 0.25),
                TestObservation("c.bad", FAILED, None),
                TestObservation("err", FAILED, None),
                TestObservation("c.skip", SKIPPED, None),
            ),
        )

    def test_empty_suites_yield_no_observations(self) -> None:
        self.assertEqual(parse_junit_run("<testsuites/>"), ())
        self.assertEqual(parse_junit_run('<testsuite name="s" tests="0"></testsuite>'), ())
        self.assertEqual(analyze_junit_runs(["<testsuites/>", "<testsuite/>"]), ())

    def test_namespaced_testsuite_root(self) -> None:
        xml = '<testsuite xmlns="urn:x"><testcase name="t"/></testsuite>'
        self.assertEqual(parse_junit_run(xml), (TestObservation("t", PASSED, None),))

    def test_rejects_entity_and_doctype_payloads(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE x [<!ENTITY a "aaaa">]>'
            "<testsuites><testsuite name='&a;'/></testsuites>",
            '<!DOCTYPE testsuites SYSTEM "file:///etc/passwd"><testsuites/>',
            "<!-- c --><!doctype testsuites><testsuites/>",
            '<testsuites><!ENTITY b "x"></testsuites>',
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaisesRegex(ValueError, "DOCTYPE or ENTITY"):
                    parse_junit_run(payload)

    def test_rejects_malformed_documents_without_leaking_content(self) -> None:
        for payload in ["", "<testsuites><testcase name='hunter2'>", "plain text"]:
            with self.subTest(payload=payload):
                with self.assertRaises(ValueError) as ctx:
                    parse_junit_run(payload)
                self.assertNotIn("hunter2", str(ctx.exception))

    def test_rejects_unexpected_root_and_bad_time(self) -> None:
        with self.assertRaisesRegex(ValueError, "root"):
            parse_junit_run("<report/>")
        for bad in ["abc", "-1", "nan", "inf"]:
            with self.subTest(time=bad):
                with self.assertRaisesRegex(ValueError, "time"):
                    parse_junit_run(f'<testsuite><testcase name="t" time="{bad}"/></testsuite>')

    def test_rejects_non_string_input(self) -> None:
        with self.assertRaises(TypeError):
            parse_junit_run(b"<testsuites/>")  # type: ignore[arg-type]


class AggregateRunsTests(unittest.TestCase):
    def setUp(self) -> None:
        runs = [
            _run(stable="P", broken="F", regress="P", flaky="P", recovered="F", skipped="S"),
            _run(stable="P", broken="E", regress="P", flaky="F", recovered="F", skipped="S"),
            _run(stable="P", broken="F", regress="F", flaky="P", recovered="P", skipped="S"),
            _run(stable="P", broken="F", regress="F", flaky="F", recovered="P", skipped="S"),
        ]
        self.table = analyze_junit_runs(runs)
        self.by_id = {stats.test_id.split(".")[-1]: stats for stats in self.table}

    def test_multi_run_transitions_classification(self) -> None:
        self.assertEqual(
            {name: stats.classification for name, stats in self.by_id.items()},
            {
                "stable": STABLE_PASS,
                "broken": STABLE_FAIL,
                "regress": NEWLY_REGRESSED,
                "flaky": FLAKY,
                "recovered": FLAKY,
            },
        )
        self.assertEqual(self.by_id["flaky"].transitions, 3)
        self.assertEqual(self.by_id["flaky"].flip_rate, Fraction(1))
        self.assertEqual(self.by_id["regress"].transitions, 1)
        self.assertEqual(self.by_id["regress"].flip_rate, Fraction(1, 3))

    def test_exact_pass_rates(self) -> None:
        self.assertEqual(self.by_id["stable"].pass_rate, Fraction(1))
        self.assertEqual(self.by_id["broken"].pass_rate, Fraction(0))
        self.assertEqual(self.by_id["regress"].pass_rate, Fraction(1, 2))

    def test_skipped_tests_are_not_executions(self) -> None:
        self.assertNotIn("skipped", self.by_id)
        obs = [
            [TestObservation("t", PASSED, 1.0)],
            [TestObservation("t", SKIPPED, 50.0)],
            [TestObservation("t", FAILED, 2.0)],
            [TestObservation("t", SKIPPED, None)],
        ]
        (stats,) = aggregate_runs(obs)
        self.assertEqual(stats.classification, NEWLY_REGRESSED)
        self.assertEqual((stats.passed, stats.failed, stats.skipped), (1, 1, 2))
        self.assertEqual(stats.pass_rate, Fraction(1, 2))
        self.assertEqual(stats.flip_rate, Fraction(1))
        self.assertEqual(stats.duration_p95, 2.0)
        self.assertEqual(stats.history_symbols, "PSFS")

    def test_duration_p95_nearest_rank(self) -> None:
        runs = [[TestObservation("t", PASSED, float(i))] for i in range(1, 21)]
        runs.append([TestObservation("t", PASSED, None)])
        (stats,) = aggregate_runs(runs)
        self.assertEqual(stats.duration_p95, 19.0)
        (single,) = aggregate_runs([[TestObservation("u", FAILED, None)]])
        self.assertIsNone(single.duration_p95)
        self.assertEqual(single.flip_rate, Fraction(0))

    def test_ranked_by_flakiness_then_failures(self) -> None:
        self.assertEqual(
            [stats.test_id for stats in self.table],
            [
                "pkg.mod.flaky",
                "pkg.mod.recovered",
                "pkg.mod.regress",
                "pkg.mod.broken",
                "pkg.mod.stable",
            ],
        )


class RenderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.runs = [_run(b="P", a="P"), _run(b="F", a="P"), _run(b="P", a="F")]

    def test_json_is_deterministic_and_sorted(self) -> None:
        first = render_json(analyze_junit_runs(self.runs))
        self.assertEqual(first, render_json(analyze_junit_runs(list(self.runs))))
        rows = json.loads(first)
        self.assertEqual([row["test_id"] for row in rows], ["pkg.mod.b", "pkg.mod.a"])
        self.assertEqual(list(rows[0]), sorted(rows[0]))
        self.assertEqual(rows[0]["classification"], FLAKY)
        self.assertEqual(rows[0]["pass_rate_exact"], "2/3")
        self.assertEqual(rows[0]["pass_rate"], 0.666667)
        self.assertEqual(rows[0]["history"], "PFP")
        self.assertEqual(rows[1]["classification"], NEWLY_REGRESSED)
        self.assertEqual(render_json(()), "[]")

    def test_markdown_table(self) -> None:
        text = render_markdown(analyze_junit_runs(self.runs))
        lines = text.splitlines()
        self.assertTrue(lines[0].startswith("| Rank | Test | Classification |"))
        self.assertEqual(len(lines), 4)
        self.assertEqual(
            lines[2],
            "| 1 | pkg.mod.b | flaky | 66.67% | 100.00% | 1 | 3 | 0 | 1.000 | `PFP` |",
        )
        self.assertTrue(lines[3].startswith("| 2 | pkg.mod.a | newly_regressed |"))

    def test_markdown_escapes_pipes(self) -> None:
        table = aggregate_runs([[TestObservation("a|b", PASSED, None)]])
        self.assertIn("| a\\|b | stable_pass |", render_markdown(table))
        self.assertIn(" | - | `P` |", render_markdown(table))


if __name__ == "__main__":
    unittest.main()
