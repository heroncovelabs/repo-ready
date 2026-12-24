import json
import unittest

from repo_ready import junit_flakiness_d24a6_237 as jf

INNER = {"pass": "", "fail": "<failure/>", "error": "<error/>", "skip": "<skipped/>"}


def suite(*cases):
    body = ""
    for name, outcome, t in cases:
        body += '<testcase classname="c" name="%s" time="%s">%s</testcase>' % (
            name, t, INNER[outcome])
    return '<testsuites><testsuite name="s">%s</testsuite></testsuites>' % body


class TestFlakiness(unittest.TestCase):
    def by_id(self, report):
        return {t["test_id"]: t for t in report["tests"]}

    def test_multi_run_transitions(self):
        runs = [
            suite(("a", "pass", 1), ("b", "fail", 1), ("c", "pass", 1), ("d", "pass", 1)),
            suite(("a", "pass", 2), ("b", "fail", 1), ("c", "fail", 1), ("d", "fail", 1)),
            suite(("a", "pass", 3), ("b", "error", 1), ("c", "pass", 1), ("d", "pass", 1)),
            suite(("a", "pass", 4), ("b", "fail", 1), ("c", "pass", 1), ("d", "fail", 1)),
        ]
        t = self.by_id(jf.analyze_runs(runs))
        self.assertEqual(t["c.a"]["classification"], "stable_pass")
        self.assertEqual(t["c.b"]["classification"], "stable_fail")
        self.assertEqual(t["c.c"]["classification"], "flaky")
        self.assertEqual(t["c.c"]["pass_rate"], 0.75)
        self.assertEqual(t["c.d"]["classification"], "flaky")
        self.assertEqual(t["c.a"]["duration_p95"], 4.0)

    def test_newly_regressed(self):
        runs = [suite(("a", "pass", 1)), suite(("a", "pass", 1)), suite(("a", "fail", 1))]
        t = self.by_id(jf.analyze_runs(runs))
        self.assertEqual(t["c.a"]["classification"], "newly_regressed")

    def test_skipped(self):
        runs = [suite(("a", "skip", 0), ("b", "skip", 0)),
                suite(("a", "pass", 1), ("b", "skip", 0))]
        t = self.by_id(jf.analyze_runs(runs))
        self.assertEqual(t["c.a"]["classification"], "stable_pass")
        self.assertEqual(t["c.a"]["skips"], 1)
        self.assertEqual(t["c.b"]["classification"], "skipped")
        self.assertIsNone(t["c.b"]["pass_rate"])

    def test_empty_suites(self):
        r = jf.analyze_runs(["<testsuites/>", '<testsuite name="x"/>'])
        self.assertEqual(r["tests"], [])
        self.assertEqual(r["run_count"], 2)
        self.assertEqual(jf.analyze_runs([])["tests"], [])

    def test_entity_rejected(self):
        evil = '<!DOCTYPE a [<!ENTITY x "y">]><testsuites>&x;</testsuites>'
        with self.assertRaises(jf.JUnitParseError):
            jf.parse_junit_xml(evil)
        with self.assertRaises(jf.JUnitParseError):
            jf.analyze_runs([evil.encode()])

    def test_malformed(self):
        with self.assertRaises(jf.JUnitParseError):
            jf.parse_junit_xml("<testsuites>")
        with self.assertRaises(jf.JUnitParseError):
            jf.parse_junit_xml("<html/>")

    def test_deterministic_output_and_ranking(self):
        runs = [suite(("a", "pass", 1), ("b", "pass", 1), ("c", "fail", 1)),
                suite(("a", "pass", 1), ("b", "fail", 1), ("c", "fail", 1))]
        r1, r2 = jf.analyze_runs(runs), jf.analyze_runs(runs)
        self.assertEqual(jf.to_json(r1), jf.to_json(r2))
        self.assertEqual(json.loads(jf.to_json(r1))["run_count"], 2)
        self.assertEqual(r1["tests"][0]["test_id"], "c.b")
        md = jf.to_markdown(r1)
        self.assertTrue(md.startswith("| Test |"))
        self.assertIn("| c.b | newly_regressed | 50.0% |", md)


if __name__ == "__main__":
    unittest.main()
