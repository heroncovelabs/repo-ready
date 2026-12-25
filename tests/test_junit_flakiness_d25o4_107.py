import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d25o4_107 import (
    FAILED,
    PASSED,
    SKIPPED,
    CaseResult,
    UnsafeXMLError,
    aggregate_runs,
    analyze_runs,
    parse_junit_run,
    render_json,
    render_markdown,
)


def _report(*cases: str) -> str:
    return '<testsuites><testsuite name="s">' + "".join(cases) + "</testsuite></testsuites>"


def _pass(name: str, time: str = "1.0") -> str:
    return f'<testcase classname="pkg" name="{name}" time="{time}"/>'


def _fail(name: str, time: str = "1.0") -> str:
    return f'<testcase classname="pkg" name="{name}" time="{time}"><failure message="x"/></testcase>'


def _skip(name: str) -> str:
    return f'<testcase classname="pkg" name="{name}" time="0"><skipped/></testcase>'


def _by_id(stats):
    return {item.test_id: item for item in stats}


class TestParse(unittest.TestCase):
    def test_outcomes_and_durations(self) -> None:
        xml = _report(
            _pass("a", "0.5"),
            _fail("b"),
            '<testcase classname="pkg" name="c"><error/></testcase>',
            _skip("d"),
        )
        self.assertEqual(
            parse_junit_run(xml),
            (
                CaseResult("pkg.a", PASSED, 0.5),
                CaseResult("pkg.b", FAILED, 1.0),
                CaseResult("pkg.c", FAILED, 0.0),
                CaseResult("pkg.d", SKIPPED, 0.0),
            ),
        )

    def test_bytes_and_single_testsuite_root(self) -> None:
        xml = b'<?xml version="1.0"?><testsuite><testcase name="t"/></testsuite>'
        self.assertEqual(parse_junit_run(xml), (CaseResult("t", PASSED, 0.0),))

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_run("<testsuites/>"), ())
        self.assertEqual(parse_junit_run('<testsuite tests="0"></testsuite>'), ())
        self.assertEqual(analyze_runs(["<testsuites/>", "<testsuite/>"]), [])
        self.assertEqual(json.loads(render_json([])), {"tests": []})

    def test_rejects_entity_payloads(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE t [<!ENTITY x "boom">]><testsuites>&x;</testsuites>',
            '<!doctype testsuites SYSTEM "file:///etc/passwd"><testsuites/>',
            "<testsuites><!ENTITY x 'y'></testsuites>",
            b'<!DOCTYPE t [<!ENTITY a "aaaa"><!ENTITY b "&a;&a;">]><testsuites/>',
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaises(UnsafeXMLError):
                    parse_junit_run(payload)

    def test_rejects_malformed_and_unexpected_input(self) -> None:
        for bad in ["", "<testsuites>", "<html/>", _report(_pass("a", "-1")), b"\xff"]:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    parse_junit_run(bad)


class TestAggregate(unittest.TestCase):
    def test_multi_run_transitions(self) -> None:
        runs = [
            _report(_pass("stable"), _fail("broken"), _pass("regress"), _pass("flaky"), _fail("fixed")),
            _report(_pass("stable"), _fail("broken"), _pass("regress"), _fail("flaky"), _pass("fixed")),
            _report(_pass("stable"), _fail("broken"), _fail("regress"), _pass("flaky"), _pass("fixed")),
            _report(_pass("stable"), _fail("broken"), _fail("regress"), _fail("flaky"), _pass("fixed")),
        ]
        stats = _by_id(analyze_runs(runs))
        self.assertEqual(stats["pkg.stable"].classification, "stable_pass")
        self.assertEqual(stats["pkg.broken"].classification, "stable_fail")
        self.assertEqual(stats["pkg.regress"].classification, "newly_regressed")
        self.assertEqual(stats["pkg.flaky"].classification, "flaky")
        self.assertEqual(stats["pkg.fixed"].classification, "flaky")
        self.assertEqual(stats["pkg.flaky"].flips, 3)
        self.assertEqual(stats["pkg.regress"].pass_rate, Fraction(1, 2))
        self.assertEqual(stats["pkg.fixed"].pass_rate, Fraction(3, 4))
        self.assertEqual(stats["pkg.broken"].pass_rate, Fraction(0))

    def test_regression_must_persist_to_latest_run(self) -> None:
        runs = [_report(_pass("t")), _report(_fail("t")), _report(_pass("t"))]
        self.assertEqual(analyze_runs(runs)[0].classification, "flaky")

    def test_skipped_runs_are_ignored(self) -> None:
        runs = [
            _report(_pass("t"), _skip("never")),
            _report(_skip("t"), _skip("never")),
            _report(_fail("t"), _skip("never")),
        ]
        stats = _by_id(analyze_runs(runs))
        t = stats["pkg.t"]
        self.assertEqual(t.classification, "newly_regressed")
        self.assertEqual(t.outcomes, (PASSED, SKIPPED, FAILED))
        self.assertEqual((t.passes, t.failures, t.skips, t.flips), (1, 1, 1, 1))
        self.assertEqual(t.pass_rate, Fraction(1, 2))
        never = stats["pkg.never"]
        self.assertEqual(never.classification, "skipped")
        self.assertIsNone(never.pass_rate)
        self.assertIsNone(never.duration_p95)

    def test_duplicate_entries_in_run_fail_if_any_fails(self) -> None:
        stats = analyze_runs([_report(_pass("t", "2"), _fail("t", "4"))])
        self.assertEqual(stats[0].outcomes, (FAILED,))
        self.assertEqual(stats[0].duration_p95, 4.0)

    def test_duration_p95_nearest_rank(self) -> None:
        runs = [[CaseResult("t", PASSED, float(i))] for i in range(1, 21)]
        self.assertEqual(aggregate_runs(runs)[0].duration_p95, 19.0)
        runs.append([CaseResult("t", PASSED, 21.0)])
        self.assertEqual(aggregate_runs(runs)[0].duration_p95, 20.0)

    def test_ranked_by_flips_then_failures_then_id(self) -> None:
        runs = [
            _report(_pass("z_ok"), _fail("b_fail"), _fail("a_fail"), _pass("flip"), _pass("reg")),
            _report(_pass("z_ok"), _fail("b_fail"), _fail("a_fail"), _fail("flip"), _pass("reg")),
            _report(_pass("z_ok"), _fail("b_fail"), _pass("a_fail"), _pass("flip"), _fail("reg")),
        ]
        order = [item.test_id for item in analyze_runs(runs)]
        self.assertEqual(order, ["pkg.flip", "pkg.a_fail", "pkg.reg", "pkg.b_fail", "pkg.z_ok"])


class TestRender(unittest.TestCase):
    RUNS = [
        _report(_pass("b|pipe", "0.25"), _fail("a")),
        _report(_fail("b|pipe", "0.75"), _fail("a")),
    ]

    def test_json_is_deterministic_and_sorted(self) -> None:
        stats = analyze_runs(self.RUNS)
        text = render_json(stats)
        self.assertEqual(text, render_json(list(reversed(stats))))
        data = json.loads(text)
        self.assertEqual(text, json.dumps(data, indent=2, sort_keys=True))
        self.assertEqual([t["test_id"] for t in data["tests"]], ["pkg.b|pipe", "pkg.a"])
        self.assertEqual(data["tests"][0]["pass_rate"], "1/2")
        self.assertEqual(data["tests"][0]["classification"], "newly_regressed")
        self.assertEqual(data["tests"][0]["duration_p95"], 0.75)

    def test_markdown_table(self) -> None:
        lines = render_markdown(analyze_runs(self.RUNS)).splitlines()
        self.assertEqual(len(lines), 4)
        self.assertTrue(lines[0].startswith("| Rank | Test |"))
        self.assertEqual(
            lines[2], "| 1 | pkg.b\\|pipe | newly_regressed | 1/2 (50.00%) | 1 | 1 | 2 | 0.750 |"
        )
        self.assertEqual(lines[3], "| 2 | pkg.a | stable_fail | 0 (0.00%) | 2 | 0 | 2 | 1.000 |")


if __name__ == "__main__":
    unittest.main()
