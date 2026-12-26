import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d26o8b_107 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    JUnitSecurityError,
    TestResult,
    classify_runs,
    parse_junit_xml,
    render_json,
    render_markdown,
)


def _report(*cases: str) -> str:
    body = "".join(cases)
    return f'<?xml version="1.0"?><testsuites><testsuite name="s">{body}</testsuite></testsuites>'


def _case(name: str, outcome: str = PASSED, time: str = "1.0") -> str:
    inner = {PASSED: "", FAILED: "<failure message='boom'/>", SKIPPED: "<skipped/>"}[outcome]
    return f'<testcase classname="pkg.mod" name="{name}" time="{time}">{inner}</testcase>'


def _run(**outcomes: str) -> list[TestResult]:
    return parse_junit_xml(_report(*(_case(name, outcome) for name, outcome in outcomes.items())))


class ParseTests(unittest.TestCase):
    def test_parses_outcomes_and_durations(self) -> None:
        xml = _report(
            _case("a", PASSED, "0.5"),
            _case("b", FAILED, "2"),
            _case("c", SKIPPED),
            '<testcase name="d"><error message="x"/></testcase>',
        )
        self.assertEqual(
            parse_junit_xml(xml.encode("utf-8")),
            [
                TestResult("pkg.mod::a", PASSED, 0.5),
                TestResult("pkg.mod::b", FAILED, 2.0),
                TestResult("pkg.mod::c", SKIPPED, 1.0),
                TestResult("d", FAILED, 0.0),
            ],
        )

    def test_single_testsuite_root(self) -> None:
        xml = '<testsuite name="s"><testcase name="a"/></testsuite>'
        self.assertEqual(parse_junit_xml(xml), [TestResult("a", PASSED, 0.0)])

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), [])
        self.assertEqual(parse_junit_xml('<testsuite name="s" tests="0"></testsuite>'), [])
        self.assertEqual(classify_runs([[], []]), [])

    def test_rejects_entity_declarations(self) -> None:
        payload = (
            '<?xml version="1.0"?>'
            '<!DOCTYPE lolz [<!ENTITY lol "lol"><!ENTITY lol2 "&lol;&lol;">]>'
            '<testsuites><testsuite name="&lol2;"/></testsuites>'
        )
        with self.assertRaises(JUnitSecurityError):
            parse_junit_xml(payload)
        with self.assertRaises(JUnitSecurityError):
            parse_junit_xml(payload.encode("utf-8"))
        with self.assertRaises(JUnitSecurityError):
            parse_junit_xml('<!doctype testsuites SYSTEM "file:///etc/passwd"><testsuites/>')

    def test_rejects_malformed_input(self) -> None:
        for bad in ("<testsuites>", "<html/>", '<testsuite><testcase name="a" time="x"/></testsuite>'):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_junit_xml(bad)


class ClassifyTests(unittest.TestCase):
    def test_multi_run_transitions(self) -> None:
        runs = [
            _run(ok=PASSED, broken=FAILED, flip=PASSED, regress=PASSED),
            _run(ok=PASSED, broken=FAILED, flip=FAILED, regress=PASSED),
            _run(ok=PASSED, broken=FAILED, flip=PASSED, regress=FAILED),
            _run(ok=PASSED, broken=FAILED, flip=FAILED, regress=FAILED),
        ]
        by_id = {s.test_id.split("::")[1]: s for s in classify_runs(runs)}
        self.assertEqual(by_id["ok"].classification, STABLE_PASS)
        self.assertEqual(by_id["broken"].classification, STABLE_FAIL)
        self.assertEqual(by_id["flip"].classification, FLAKY)
        self.assertEqual(by_id["flip"].transitions, 3)
        self.assertEqual(by_id["flip"].pass_rate, Fraction(1, 2))
        self.assertEqual(by_id["regress"].classification, NEWLY_REGRESSED)
        self.assertEqual(by_id["regress"].transitions, 1)
        self.assertEqual(by_id["broken"].pass_rate, Fraction(0))

    def test_recovered_test_is_flaky(self) -> None:
        runs = [_run(t=PASSED), _run(t=FAILED), _run(t=PASSED)]
        [summary] = classify_runs(runs)
        self.assertEqual(summary.classification, FLAKY)
        self.assertEqual(summary.pass_rate, Fraction(2, 3))

    def test_skipped_runs_are_ignored(self) -> None:
        runs = [_run(t=PASSED, gone=SKIPPED), _run(t=SKIPPED, gone=SKIPPED), _run(t=FAILED)]
        [summary] = classify_runs(runs)
        self.assertEqual(summary.classification, NEWLY_REGRESSED)
        self.assertEqual((summary.passes, summary.failures, summary.skipped), (1, 1, 1))
        self.assertEqual(summary.transitions, 1)

    def test_duplicate_case_in_run_counts_as_failure(self) -> None:
        run = parse_junit_xml(_report(_case("t", PASSED), _case("t", FAILED)))
        [summary] = classify_runs([run])
        self.assertEqual(summary.classification, STABLE_FAIL)

    def test_duration_p95_nearest_rank(self) -> None:
        runs = [
            parse_junit_xml(_report(_case("t", PASSED, str(seconds))))
            for seconds in range(1, 21)
        ]
        [summary] = classify_runs(runs)
        self.assertEqual(summary.duration_p95, 19.0)
        [single] = classify_runs(runs[:1])
        self.assertEqual(single.duration_p95, 1.0)

    def test_ranking_by_flakiness_then_failures(self) -> None:
        runs = [
            _run(a=PASSED, b=FAILED, c=PASSED, d=FAILED),
            _run(a=PASSED, b=FAILED, c=FAILED, d=PASSED),
            _run(a=PASSED, b=FAILED, c=PASSED, d=FAILED),
        ]
        order = [s.test_id for s in classify_runs(runs)]
        self.assertEqual(order, ["pkg.mod::d", "pkg.mod::c", "pkg.mod::b", "pkg.mod::a"])


class RenderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.runs = [_run(b=PASSED, a=FAILED), _run(a=PASSED, b=FAILED)]

    def test_json_is_deterministic_and_sorted(self) -> None:
        first = render_json(classify_runs(self.runs))
        second = render_json(classify_runs(list(reversed(self.runs))))
        payload = json.loads(first)
        self.assertEqual([t["test_id"] for t in payload["tests"]], ["pkg.mod::a", "pkg.mod::b"])
        self.assertEqual(payload["tests"][0]["pass_rate"], "1/2")
        self.assertEqual(payload["tests"][0]["classification"], FLAKY)
        self.assertEqual(list(payload["tests"][0]), sorted(payload["tests"][0]))
        self.assertEqual(json.loads(second)["tests"][0]["test_id"], "pkg.mod::a")
        self.assertEqual(first, render_json(classify_runs(self.runs)))

    def test_markdown_table(self) -> None:
        lines = render_markdown(classify_runs(self.runs)).splitlines()
        self.assertTrue(lines[0].startswith("| Rank | Test | Classification"))
        self.assertEqual(
            lines[2],
            "| 1 | `pkg.mod::a` | flaky | 50.00% | 1 | 1 | 2 | 0 | 1.000 |",
        )
        self.assertEqual(len(lines), 4)

    def test_markdown_escapes_pipes(self) -> None:
        run = parse_junit_xml('<testsuite><testcase name="a|b"/></testsuite>')
        self.assertIn("`a\\|b`", render_markdown(classify_runs([run])))


if __name__ == "__main__":
    unittest.main()
