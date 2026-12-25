import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d24e1_113 import (
    FAILED,
    FLAKY,
    NEVER_RUN,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    CaseResult,
    classify_runs,
    parse_junit_run,
    render_json,
    render_markdown,
)


def _report(*cases: str) -> str:
    body = "".join(cases)
    return f'<?xml version="1.0"?><testsuites><testsuite name="s">{body}</testsuite></testsuites>'


def _case(name: str, outcome: str = PASSED, time: str = "1.0") -> str:
    child = {PASSED: "", FAILED: "<failure message='boom'/>", SKIPPED: "<skipped/>"}[outcome]
    return f'<testcase classname="pkg.T" name="{name}" time="{time}">{child}</testcase>'


class ParseJunitRunTests(unittest.TestCase):
    def test_parses_outcomes_and_durations_sorted_by_id(self) -> None:
        xml = _report(
            _case("b", FAILED, "0.5"),
            _case("a", PASSED, "2"),
            '<testcase classname="pkg.T" name="c"><error/></testcase>',
            _case("d", SKIPPED),
        )
        self.assertEqual(
            parse_junit_run(xml),
            (
                CaseResult("pkg.T.a", PASSED, 2.0),
                CaseResult("pkg.T.b", FAILED, 0.5),
                CaseResult("pkg.T.c", FAILED, 0.0),
                CaseResult("pkg.T.d", SKIPPED, 1.0),
            ),
        )

    def test_single_testsuite_root_and_namespaces(self) -> None:
        xml = '<testsuite xmlns="urn:x"><testcase name="t" time="3"/></testsuite>'
        self.assertEqual(parse_junit_run(xml), (CaseResult("t", PASSED, 3.0),))

    def test_empty_suites_yield_no_results(self) -> None:
        self.assertEqual(parse_junit_run("<testsuites/>"), ())
        self.assertEqual(parse_junit_run('<testsuite name="s" tests="0"></testsuite>'), ())

    def test_duplicate_cases_merge_worst_outcome(self) -> None:
        xml = _report(_case("a", PASSED, "1"), _case("a", FAILED, "2"), _case("a", SKIPPED, "0.5"))
        self.assertEqual(parse_junit_run(xml), (CaseResult("pkg.T.a", FAILED, 3.5),))

    def test_rejects_doctype_and_entity_payloads(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE t [<!ENTITY x "y">]><testsuites>&x;</testsuites>',
            '<!doctype testsuites><testsuites/>',
            '<testsuites><!ENTITY x SYSTEM "file:///etc/passwd"></testsuites>',
            '<!DOCTYPE lol [<!ENTITY a "aaaa"><!ENTITY b "&a;&a;">]><testsuites>&b;</testsuites>',
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaisesRegex(ValueError, "DOCTYPE or ENTITY"):
                    parse_junit_run(payload)

    def test_rejects_malformed_or_unexpected_input(self) -> None:
        for bad in ["", "   ", "<testsuites>", "<report/>"]:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    parse_junit_run(bad)
        with self.assertRaises(ValueError):
            parse_junit_run(_report(_case("a", time="-1")))
        with self.assertRaises(ValueError):
            parse_junit_run(_report(_case("a", time="nan")))
        with self.assertRaises(TypeError):
            parse_junit_run(b"<testsuites/>")  # type: ignore[arg-type]

    def test_error_message_omits_document_content(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            parse_junit_run("<testsuites><testcase name='hunter2'>")
        self.assertNotIn("hunter2", str(ctx.exception))


def _run(**outcomes: str) -> tuple[CaseResult, ...]:
    return tuple(CaseResult(name, outcome, 1.0) for name, outcome in outcomes.items())


class ClassifyRunsTests(unittest.TestCase):
    def test_multi_run_transitions(self) -> None:
        runs = [
            _run(ok=PASSED, broken=FAILED, regress=PASSED, flip=PASSED, fixed=FAILED),
            _run(ok=PASSED, broken=FAILED, regress=PASSED, flip=FAILED, fixed=FAILED),
            _run(ok=PASSED, broken=FAILED, regress=FAILED, flip=PASSED, fixed=PASSED),
            _run(ok=PASSED, broken=FAILED, regress=FAILED, flip=FAILED, fixed=PASSED),
        ]
        by_id = {s.test_id: s for s in classify_runs(runs)}
        self.assertEqual(by_id["ok"].classification, STABLE_PASS)
        self.assertEqual(by_id["broken"].classification, STABLE_FAIL)
        self.assertEqual(by_id["regress"].classification, NEWLY_REGRESSED)
        self.assertEqual(by_id["flip"].classification, FLAKY)
        self.assertEqual(by_id["fixed"].classification, FLAKY)
        self.assertEqual(by_id["flip"].flips, 3)
        self.assertEqual(by_id["regress"].flips, 1)
        self.assertEqual(by_id["ok"].pass_rate, Fraction(1))
        self.assertEqual(by_id["broken"].pass_rate, Fraction(0))
        self.assertEqual(by_id["flip"].pass_rate, Fraction(1, 2))

    def test_regression_only_in_latest_run(self) -> None:
        runs = [_run(t=PASSED), _run(t=PASSED), _run(t=FAILED)]
        (stats,) = classify_runs(runs)
        self.assertEqual(stats.classification, NEWLY_REGRESSED)
        self.assertEqual(stats.pass_rate, Fraction(2, 3))

    def test_skipped_and_absent_runs_are_ignored(self) -> None:
        runs = [_run(t=PASSED, s=SKIPPED), _run(t=SKIPPED, s=SKIPPED), _run(s=SKIPPED), _run(t=FAILED, s=SKIPPED)]
        by_id = {s.test_id: s for s in classify_runs(runs)}
        t = by_id["t"]
        self.assertEqual(t.classification, NEWLY_REGRESSED)
        self.assertEqual(t.history, (PASSED, SKIPPED, None, FAILED))
        self.assertEqual((t.passes, t.failures, t.skips, t.executed), (1, 1, 1, 2))
        self.assertEqual(t.pass_rate, Fraction(1, 2))
        s = by_id["s"]
        self.assertEqual(s.classification, NEVER_RUN)
        self.assertIsNone(s.pass_rate)
        self.assertIsNone(s.duration_p95)

    def test_duration_p95_nearest_rank_over_executed_runs(self) -> None:
        runs = [(CaseResult("t", PASSED, float(i)),) for i in range(1, 21)]
        runs.append((CaseResult("t", SKIPPED, 999.0),))
        (stats,) = classify_runs(runs)
        self.assertEqual(stats.duration_p95, 19.0)
        (single,) = classify_runs([(CaseResult("t", FAILED, 0.25),)])
        self.assertEqual(single.duration_p95, 0.25)

    def test_ranking_by_flips_then_failures_then_id(self) -> None:
        runs = [
            _run(b=FAILED, a=FAILED, c=PASSED, d=PASSED, e=PASSED),
            _run(b=FAILED, a=FAILED, c=FAILED, d=PASSED, e=FAILED),
            _run(b=FAILED, a=FAILED, c=PASSED, d=PASSED, e=FAILED),
        ]
        order = [s.test_id for s in classify_runs(runs)]
        self.assertEqual(order, ["c", "e", "a", "b", "d"])

    def test_no_runs_and_empty_runs(self) -> None:
        self.assertEqual(classify_runs([]), ())
        self.assertEqual(classify_runs([(), ()]), ())

    def test_duplicate_test_in_one_run_rejected(self) -> None:
        with self.assertRaises(ValueError):
            classify_runs([(CaseResult("t", PASSED, 1.0), CaseResult("t", FAILED, 1.0))])


class RenderTests(unittest.TestCase):
    def setUp(self) -> None:
        reports = [
            _report(_case("flaky", PASSED, "1"), _case("ok", PASSED, "0.1"), _case("skip", SKIPPED)),
            _report(_case("flaky", FAILED, "3"), _case("ok", PASSED, "0.2"), _case("skip", SKIPPED)),
            _report(_case("flaky", PASSED, "2"), _case("ok", PASSED, "0.3"), _case("skip", SKIPPED)),
        ]
        self.runs = [parse_junit_run(r) for r in reports]
        self.stats = classify_runs(self.runs)

    def test_json_is_sorted_and_deterministic(self) -> None:
        text = render_json(self.stats)
        shuffled = [tuple(reversed(run)) for run in self.runs]
        self.assertEqual(text, render_json(classify_runs(shuffled)))
        data = json.loads(text)
        self.assertEqual(
            data["summary"],
            {FLAKY: 1, NEWLY_REGRESSED: 0, NEVER_RUN: 1, STABLE_FAIL: 0, STABLE_PASS: 1},
        )
        first = data["tests"][0]
        self.assertEqual(
            first,
            {
                "classification": FLAKY,
                "duration_p95": 3.0,
                "failures": 1,
                "flips": 2,
                "history": [PASSED, FAILED, PASSED],
                "pass_rate": "2/3",
                "passes": 2,
                "rank": 1,
                "skips": 0,
                "test_id": "pkg.T.flaky",
            },
        )
        self.assertEqual([t["test_id"] for t in data["tests"]], ["pkg.T.flaky", "pkg.T.ok", "pkg.T.skip"])
        self.assertEqual(text, json.dumps(data, indent=2, sort_keys=True) + "\n")

    def test_markdown_table(self) -> None:
        self.assertEqual(
            render_markdown(self.stats),
            "| Rank | Test | Classification | Pass rate | Failures | Flips | p95 (s) |\n"
            "| ---: | --- | --- | ---: | ---: | ---: | ---: |\n"
            "| 1 | `pkg.T.flaky` | flaky | 2/3 (66.67%) | 1 | 2 | 3.000 |\n"
            "| 2 | `pkg.T.ok` | stable_pass | 3/3 (100.00%) | 0 | 0 | 0.300 |\n"
            "| 3 | `pkg.T.skip` | skipped | n/a | 0 | 0 | n/a |\n",
        )

    def test_markdown_escapes_pipes(self) -> None:
        stats = classify_runs([(CaseResult("a|b\nc", PASSED, 1.0),)])
        self.assertIn("`a\\|b c`", render_markdown(stats))

    def test_empty_report(self) -> None:
        self.assertEqual(json.loads(render_json(())), {"summary": dict.fromkeys(
            [FLAKY, NEWLY_REGRESSED, NEVER_RUN, STABLE_FAIL, STABLE_PASS], 0), "tests": []})
        self.assertEqual(render_markdown(()).count("\n"), 2)


if __name__ == "__main__":
    unittest.main()
