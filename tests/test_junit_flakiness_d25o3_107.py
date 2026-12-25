import json
import unittest

from repo_ready import junit_flakiness_d25o3_107 as jf

_INNER = {
    "pass": "",
    "fail": "<failure/>",
    "error": "<error/>",
    "skip": "<skipped/>",
}


def suite(*cases):
    body = ""
    for name, status, t in cases:
        body += (
            f'<testcase classname="c" name="{name}" time="{t}">'
            f"{_INNER[status]}</testcase>"
        )
    return f"<testsuites><testsuite>{body}</testsuite></testsuites>"


class TestJUnitFlakiness(unittest.TestCase):
    def classes(self, docs):
        return {r["name"]: r for r in jf.analyze_xml_runs(docs)}

    def test_transitions(self):
        docs = [
            suite(("a", "pass", 1), ("b", "fail", 1), ("c", "pass", 1), ("d", "pass", 1)),
            suite(("a", "pass", 2), ("b", "fail", 1), ("c", "fail", 1), ("d", "fail", 1)),
            suite(("a", "pass", 3), ("b", "fail", 1), ("c", "pass", 1), ("d", "fail", 1)),
        ]
        r = self.classes(docs)
        self.assertEqual(r["c.a"]["classification"], jf.STABLE_PASS)
        self.assertEqual(r["c.b"]["classification"], jf.STABLE_FAIL)
        self.assertEqual(r["c.c"]["classification"], jf.FLAKY)
        self.assertEqual(r["c.d"]["classification"], jf.NEWLY_REGRESSED)
        self.assertEqual(r["c.c"]["pass_rate_fraction"], "2/3")
        self.assertEqual(r["c.a"]["duration_p95"], 3.0)

    def test_skipped(self):
        r = self.classes([suite(("a", "skip", 0)), suite(("a", "pass", 1))])
        self.assertEqual(r["c.a"]["classification"], jf.STABLE_PASS)
        self.assertEqual(r["c.a"]["skipped"], 1)
        r = self.classes([suite(("a", "skip", 0))])
        self.assertEqual(r["c.a"]["classification"], jf.NO_DATA)

    def test_error_counts_as_fail(self):
        r = self.classes([suite(("a", "error", 1))])
        self.assertEqual(r["c.a"]["classification"], jf.STABLE_FAIL)

    def test_empty_suites(self):
        self.assertEqual(jf.parse_junit("<testsuites/>"), [])
        self.assertEqual(jf.analyze_xml_runs(["<testsuite/>"]), [])
        self.assertEqual(jf.analyze_runs([]), [])

    def test_entity_rejected(self):
        bad = '<?xml version="1.0"?><!DOCTYPE x [<!ENTITY e "v">]><testsuite/>'
        with self.assertRaises(jf.JUnitParseError):
            jf.parse_junit(bad)
        with self.assertRaises(jf.JUnitParseError):
            jf.parse_junit("<!ENTITY e 'v'><testsuite/>")

    def test_malformed(self):
        with self.assertRaises(jf.JUnitParseError):
            jf.parse_junit("<testsuite>")

    def test_output_deterministic_and_ranked(self):
        docs = [
            suite(("a", "pass", 1), ("b", "pass", 1), ("z", "fail", 1)),
            suite(("a", "fail", 1), ("b", "pass", 1), ("z", "fail", 1)),
        ]
        recs = jf.analyze_xml_runs(docs)
        self.assertEqual(recs[0]["name"], "c.a")
        self.assertEqual(jf.to_json(recs), jf.to_json(jf.analyze_xml_runs(docs)))
        self.assertEqual(json.loads(jf.to_json(recs))[0]["name"], "c.a")
        md = jf.to_markdown(recs)
        self.assertTrue(md.startswith("| Test |"))
        self.assertIn("| c.a | newly_regressed | 1/2 |", md)


if __name__ == "__main__":
    unittest.main()
