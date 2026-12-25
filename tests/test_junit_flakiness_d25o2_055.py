import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d25o2_055 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    JUnitParseError,
    TestOutcome,
    classify_runs,
    parse_junit_xml,
    render_json,
    render_markdown,
)


def _case(name: str, body: str = "", time: str = "0.5") -> str:
    return f'<testcase classname="pkg.Mod" name="{name}" time="{time}">{body}</testcase>'


def _run(*cases: str) -> list[TestOutcome]:
    return parse_junit_xml(
        "<testsuites><testsuite name='s'>" + "".join(cases) + "</testsuite></testsuites>"
    )


PASS = ""
FAIL = "<failure message='boom'/>"
ERROR = "<error/>"
SKIP = "<skipped/>"


class ParseTests(unittest.TestCase):
    def test_parses_statuses_and_durations(self) -> None:
        outcomes = _run(
            _case("ok", PASS, "1.25"),
            _case("bad", FAIL),
            _case("err", ERROR),
            _case("skip", SKIP),
        )
        self.assertEqual(
            outcomes,
            [
                TestOutcome("pkg.Mod.ok", PASSED, 1.25),
                TestOutcome("pkg.Mod.bad", FAILED, 0.5),
                TestOutcome("pkg.Mod.err", FAILED, 0.5),
                TestOutcome("pkg.Mod.skip", SKIPPED, 0.5),
            ],
        )

    def test_single_testsuite_root_and_missing_classname(self) -> None:
        outcomes = parse_junit_xml(b'<testsuite><testcase name="t"/></testsuite>')
        self.assertEqual(outcomes, [TestOutcome("t", PASSED, 0.0)])

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), [])
        self.assertEqual(parse_junit_xml('<testsuite name="s" tests="0"/>'), [])

    def test_rejects_entity_payloads(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE t [<!ENTITY x "y">]>'
            "<testsuites>&x;</testsuites>",
            '<!doctype testsuites SYSTEM "file:///etc/passwd"><testsuites/>',
            '<testsuites><!ENTITY x "y"></testsuites>',
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaises(JUnitParseError):
                    parse_junit_xml(payload)

    def test_rejects_malformed_input(self) -> None:
        for payload in [
            "<testsuites>",
            "<report/>",
            '<testsuite><testcase time="1"/></testsuite>',
            '<testsuite><testcase name="t" time="abc"/></testsuite>',
            '<testsuite><testcase name="t" time="-1"/></testsuite>',
        ]:
            with self.subTest(payload=payload):
                with self.assertRaises(JUnitParseError):
                    parse_junit_xml(payload)


class ClassifyTests(unittest.TestCase):
    def _by_id(self, runs: list[list[TestOutcome]]) -> dict:
        return {r.test_id: r for r in classify_runs(runs)}

    def test_multi_run_transitions(self) -> None:
        runs = [
            _run(_case("stable", PASS), _case("broken", FAIL), _case("flip", PASS),
                 _case("regress", PASS), _case("recover", FAIL)),
            _run(_case("stable", PASS), _case("broken", FAIL), _case("flip", FAIL),
                 _case("regress", PASS), _case("recover", PASS)),
            _run(_case("stable", PASS), _case("broken", FAIL), _case("flip", PASS),
                 _case("regress", FAIL), _case("recover", PASS)),
        ]
        report = self._by_id(runs)
        self.assertEqual(report["pkg.Mod.stable"].classification, STABLE_PASS)
        self.assertEqual(report["pkg.Mod.broken"].classification, STABLE_FAIL)
        self.assertEqual(report["pkg.Mod.flip"].classification, FLAKY)
        self.assertEqual(report["pkg.Mod.regress"].classification, NEWLY_REGRESSED)
        self.assertEqual(report["pkg.Mod.recover"].classification, FLAKY)

        flip = report["pkg.Mod.flip"]
        self.assertEqual(flip.transitions, 2)
        self.assertEqual(flip.flakiness, Fraction(1))
        self.assertEqual(flip.pass_rate, Fraction(2, 3))
        self.assertEqual(report["pkg.Mod.regress"].flakiness, Fraction(1, 2))
        self.assertEqual(report["pkg.Mod.broken"].pass_rate, Fraction(0))

    def test_ranking_by_flakiness_then_failures_then_id(self) -> None:
        runs = [
            _run(_case("b_flip", PASS), _case("a_flip", FAIL), _case("fail", FAIL),
                 _case("pass", PASS)),
            _run(_case("b_flip", FAIL), _case("a_flip", PASS), _case("fail", FAIL),
                 _case("pass", PASS)),
        ]
        ids = [r.test_id for r in classify_runs(runs)]
        self.assertEqual(
            ids, ["pkg.Mod.a_flip", "pkg.Mod.b_flip", "pkg.Mod.fail", "pkg.Mod.pass"]
        )

    def test_skipped_outcomes_are_ignored(self) -> None:
        runs = [
            _run(_case("t", PASS), _case("never", SKIP)),
            _run(_case("t", SKIP, "9.0"), _case("never", SKIP)),
            _run(_case("t", FAIL)),
        ]
        report = self._by_id(runs)
        self.assertNotIn("pkg.Mod.never", report)
        t = report["pkg.Mod.t"]
        self.assertEqual((t.passes, t.failures, t.skips), (1, 1, 1))
        self.assertEqual(t.classification, NEWLY_REGRESSED)
        self.assertEqual(t.pass_rate, Fraction(1, 2))
        self.assertEqual(t.duration_p95, 0.5)

    def test_duration_p95_nearest_rank(self) -> None:
        runs = [_run(_case("t", PASS, str(i))) for i in range(1, 21)]
        self.assertEqual(classify_runs(runs)[0].duration_p95, 19.0)

    def test_no_runs_and_empty_runs(self) -> None:
        self.assertEqual(classify_runs([]), [])
        self.assertEqual(classify_runs([_run(), parse_junit_xml("<testsuites/>")]), [])


class RenderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.report = classify_runs(
            [
                _run(_case("flip", PASS, "1"), _case("ok", PASS)),
                _run(_case("flip", FAIL, "2"), _case("ok", PASS)),
            ]
        )

    def test_json_is_sorted_and_deterministic(self) -> None:
        rendered = render_json(self.report)
        reordered = classify_runs(
            [
                _run(_case("ok", PASS), _case("flip", PASS, "1")),
                _run(_case("ok", PASS), _case("flip", FAIL, "2")),
            ]
        )
        self.assertEqual(rendered, render_json(reordered))
        data = json.loads(rendered)
        self.assertEqual(
            data["tests"][0],
            {
                "classification": NEWLY_REGRESSED,
                "duration_p95": 2.0,
                "failures": 1,
                "flakiness": "1",
                "pass_rate": "1/2",
                "passes": 1,
                "skips": 0,
                "test_id": "pkg.Mod.flip",
                "transitions": 1,
            },
        )
        self.assertEqual(rendered, json.dumps(data, indent=2, sort_keys=True) + "\n")
        self.assertEqual(render_json([]), '{\n  "tests": []\n}\n')

    def test_markdown_table(self) -> None:
        self.assertEqual(
            render_markdown(self.report),
            "| Test | Classification | Flakiness | Failures | Pass rate | p95 (s) |\n"
            "| --- | --- | ---: | ---: | ---: | ---: |\n"
            "| `pkg.Mod.flip` | newly_regressed | 1.00 | 1 | 50.00% | 2.000 |\n"
            "| `pkg.Mod.ok` | stable_pass | 0.00 | 0 | 100.00% | 0.500 |\n",
        )


if __name__ == "__main__":
    unittest.main()
