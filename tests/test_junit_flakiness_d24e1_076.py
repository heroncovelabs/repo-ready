import json
import unittest

from repo_ready.junit_flakiness_d24e1_076 import (
    JUnitParseError,
    TestResult,
    classify_runs,
    duration_p95,
    parse_junit_xml,
    render_json,
    render_markdown,
)


def report(*cases: str) -> str:
    return "<testsuites><testsuite name='s'>" + "".join(cases) + "</testsuite></testsuites>"


def case(name: str, kind: str = "", time: str = "1.0") -> str:
    inner = {"": "", "fail": "<failure/>", "error": "<error/>", "skip": "<skipped/>"}[kind]
    return f"<testcase classname='c' name='{name}' time='{time}'>{inner}</testcase>"


def by_name(records):
    return {r["name"]: r for r in records}


class TestParse(unittest.TestCase):
    def test_outcomes(self) -> None:
        res = parse_junit_xml(
            report(case("a"), case("b", "fail"), case("c", "error"), case("d", "skip"))
        )
        self.assertEqual([r.outcome for r in res], ["pass", "fail", "fail", "skipped"])
        self.assertEqual(res[0].name, "c.a")

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), [])
        self.assertEqual(parse_junit_xml(b"<testsuite name='x'/>"), [])
        self.assertEqual(classify_runs([[], []]), [])

    def test_entity_rejected(self) -> None:
        evil = '<?xml version="1.0"?><!DOCTYPE r [<!ENTITY x "boom">]><testsuites>&x;</testsuites>'
        with self.assertRaises(JUnitParseError):
            parse_junit_xml(evil)
        with self.assertRaises(JUnitParseError):
            parse_junit_xml(evil.encode("utf-16"))
        with self.assertRaises(JUnitParseError):
            parse_junit_xml("<!doctype x><testsuites/>")

    def test_malformed(self) -> None:
        for bad in ("<testsuites>", "<other/>", report("<testcase name='a' time='x'/>")):
            with self.assertRaises(JUnitParseError):
                parse_junit_xml(bad)


class TestClassify(unittest.TestCase):
    def runs(self, *outcomes_per_run):
        return [
            parse_junit_xml(report(*(case(n, k, t) for n, k, t in run)))
            for run in outcomes_per_run
        ]

    def test_transitions(self) -> None:
        runs = self.runs(
            [("sp", "", "1"), ("sf", "fail", "1"), ("fl", "", "1"), ("nr", "", "1")],
            [("sp", "", "1"), ("sf", "fail", "1"), ("fl", "fail", "1"), ("nr", "", "1")],
            [("sp", "", "1"), ("sf", "fail", "1"), ("fl", "", "1"), ("nr", "fail", "1")],
        )
        got = by_name(classify_runs(runs))
        self.assertEqual(got["c.sp"]["category"], "stable_pass")
        self.assertEqual(got["c.sf"]["category"], "stable_fail")
        self.assertEqual(got["c.fl"]["category"], "flaky")
        self.assertEqual(got["c.nr"]["category"], "newly_regressed")
        self.assertEqual(got["c.fl"]["pass_rate"], "2/3")
        self.assertEqual(got["c.fl"]["pass_rate_value"], 0.666667)

    def test_fail_then_pass_is_flaky(self) -> None:
        runs = self.runs([("t", "fail", "1")], [("t", "", "1")])
        self.assertEqual(classify_runs(runs)[0]["category"], "flaky")

    def test_skipped_ignored(self) -> None:
        runs = self.runs(
            [("t", "", "1"), ("only", "skip", "1")],
            [("t", "skip", "1"), ("only", "skip", "1")],
            [("t", "", "1"), ("only", "skip", "1")],
        )
        got = by_name(classify_runs(runs))
        self.assertNotIn("c.only", got)
        self.assertEqual(got["c.t"]["category"], "stable_pass")
        self.assertEqual(got["c.t"]["runs"], 2)
        self.assertEqual(got["c.t"]["skipped"], 1)

    def test_p95(self) -> None:
        self.assertEqual(duration_p95([]), 0.0)
        self.assertEqual(duration_p95([float(i) for i in range(1, 21)]), 19.0)
        self.assertEqual(duration_p95([5.0]), 5.0)


class TestRender(unittest.TestCase):
    def setUp(self) -> None:
        def mk(n: str, k: str) -> TestResult:
            return TestResult(n, k, 0.5)

        self.records = classify_runs(
            [
                [mk("a", "pass"), mk("b", "fail"), mk("c", "pass"), mk("d|x", "pass")],
                [mk("a", "pass"), mk("b", "fail"), mk("c", "fail"), mk("d|x", "fail")],
                [mk("a", "pass"), mk("b", "fail"), mk("c", "pass"), mk("d|x", "pass")],
            ]
        )

    def test_ranking_and_determinism(self) -> None:
        self.assertEqual([r["name"] for r in self.records], ["c", "d|x", "b", "a"])
        rev = list(reversed(self.records))
        self.assertEqual(render_json(self.records), render_json(rev))
        self.assertEqual(render_markdown(self.records), render_markdown(rev))

    def test_json(self) -> None:
        data = json.loads(render_json(self.records))
        self.assertEqual(data["summary"]["flaky"], 2)
        self.assertEqual(data["summary"]["stable_fail"], 1)
        self.assertEqual(len(data["tests"]), 4)

    def test_markdown(self) -> None:
        md = render_markdown(self.records)
        self.assertIn("d\\|x", md)
        self.assertIn("| c | flaky | 3 | 1 | 2/3 | 0.500 |", md)


if __name__ == "__main__":
    unittest.main()
