import json
import unittest

from repo_ready import junit_flakiness_d24e1_088 as jf


def suite(*cases: str) -> str:
    return "<testsuites><testsuite>" + "".join(cases) + "</testsuite></testsuites>"


def case(name: str, outcome: str = "pass", time: str = "1.0") -> str:
    inner = {"pass": "", "fail": "<failure/>", "error": "<error/>", "skip": "<skipped/>"}[outcome]
    return f'<testcase classname="c" name="{name}" time="{time}">{inner}</testcase>'


def by_name(report):
    return {t["name"]: t for t in report["tests"]}


class JUnitFlakinessTests(unittest.TestCase):
    def test_parse_outcomes(self) -> None:
        parsed = jf.parse_junit(suite(case("b", "fail"), case("a"), case("s", "skip"), case("e", "error")))
        self.assertEqual([p["name"] for p in parsed], ["c::a", "c::b", "c::e", "c::s"])
        self.assertEqual([p["outcome"] for p in parsed], ["pass", "fail", "fail", "skip"])

    def test_multi_run_transitions(self) -> None:
        runs = [
            suite(case("flaky"), case("good"), case("bad", "fail"), case("reg")),
            suite(case("flaky", "fail"), case("good"), case("bad", "fail"), case("reg")),
            suite(case("flaky"), case("good"), case("bad", "fail"), case("reg", "fail")),
            suite(case("flaky", "fail"), case("good"), case("bad", "fail"), case("reg", "fail")),
        ]
        tests = by_name(jf.analyze(runs))
        self.assertEqual(tests["c::flaky"]["classification"], "flaky")
        self.assertEqual(tests["c::good"]["classification"], "stable_pass")
        self.assertEqual(tests["c::bad"]["classification"], "stable_fail")
        self.assertEqual(tests["c::reg"]["classification"], "newly_regressed")
        self.assertEqual(tests["c::flaky"]["pass_rate"], "2/4")
        self.assertEqual(tests["c::good"]["pass_rate_value"], 1.0)

    def test_fail_then_pass_is_flaky(self) -> None:
        report = jf.analyze([suite(case("t", "fail")), suite(case("t"))])
        self.assertEqual(by_name(report)["c::t"]["classification"], "flaky")

    def test_skipped_ignored(self) -> None:
        report = jf.analyze([suite(case("t"), case("only", "skip")), suite(case("t", "skip"), case("only", "skip"))])
        tests = by_name(report)
        self.assertEqual(tests["c::t"]["classification"], "stable_pass")
        self.assertEqual(tests["c::t"]["pass_rate"], "1/1")
        self.assertEqual(tests["c::t"]["skipped"], 1)
        self.assertEqual(tests["c::only"]["classification"], "skipped")
        self.assertEqual(tests["c::only"]["pass_rate"], "n/a")

    def test_empty_suites(self) -> None:
        self.assertEqual(jf.parse_junit("<testsuites/>"), [])
        report = jf.analyze(["<testsuites/>", "<testsuite/>"])
        self.assertEqual(report["tests"], [])
        self.assertEqual(report["run_count"], 2)
        self.assertEqual(jf.analyze([])["run_count"], 0)
        self.assertIn("| Test |", jf.to_markdown(report))

    def test_entity_rejected(self) -> None:
        bad = '<!DOCTYPE x [<!ENTITY a "b">]><testsuites>&a;</testsuites>'
        with self.assertRaises(jf.JUnitParseError):
            jf.parse_junit(bad)
        with self.assertRaises(jf.JUnitParseError):
            jf.parse_junit(bad.encode("utf-16"))
        with self.assertRaises(jf.JUnitParseError):
            jf.analyze([suite(case("a")), bad])

    def test_malformed_and_wrong_root(self) -> None:
        with self.assertRaises(jf.JUnitParseError):
            jf.parse_junit("<testsuites>")
        with self.assertRaises(jf.JUnitParseError):
            jf.parse_junit("<other/>")

    def test_p95(self) -> None:
        self.assertEqual(jf.percentile95([]), 0.0)
        self.assertEqual(jf.percentile95([float(i) for i in range(1, 21)]), 19.0)
        runs = [suite(case("t", time=str(i))) for i in range(1, 21)]
        self.assertEqual(by_name(jf.analyze(runs))["c::t"]["duration_p95"], 19.0)

    def test_ranking_and_determinism(self) -> None:
        runs = [
            suite(case("a"), case("b"), case("c", "fail")),
            suite(case("a", "fail"), case("b"), case("c", "fail")),
            suite(case("a"), case("b", "fail"), case("c", "fail")),
        ]
        report = jf.analyze(runs)
        self.assertEqual([t["name"] for t in report["tests"]], ["c::a", "c::b", "c::c"])
        self.assertEqual(jf.to_json(report), jf.to_json(jf.analyze(runs)))
        self.assertEqual(json.loads(jf.to_json(report)), report)
        md = jf.to_markdown(report)
        self.assertLess(md.index("c::a"), md.index("c::c"))
        self.assertEqual(md, jf.to_markdown(jf.analyze(runs)))


if __name__ == "__main__":
    unittest.main()
