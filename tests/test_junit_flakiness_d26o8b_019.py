import json
import unittest

from repo_ready import junit_flakiness_d26o8b_019 as m


def suite(*cases):
    body = ""
    for name, status, t in cases:
        inner = {"p": "", "f": "<failure/>", "s": "<skipped/>"}[status]
        body += f'<testcase classname="c" name="{name}" time="{t}">{inner}</testcase>'
    return f"<testsuites><testsuite>{body}</testsuite></testsuites>"


class TestFlakiness(unittest.TestCase):
    def by_name(self, recs):
        return {r["test"]: r for r in recs}

    def test_transitions(self):
        runs = [
            suite(("a", "p", 1), ("b", "f", 1), ("c", "p", 1), ("d", "p", 1)),
            suite(("a", "p", 2), ("b", "f", 1), ("c", "f", 1), ("d", "f", 1)),
            suite(("a", "p", 3), ("b", "f", 1), ("c", "p", 1), ("d", "f", 1)),
        ]
        r = self.by_name(m.classify_runs(runs))
        self.assertEqual(r["c.a"]["classification"], m.STABLE_PASS)
        self.assertEqual(r["c.b"]["classification"], m.STABLE_FAIL)
        self.assertEqual(r["c.c"]["classification"], m.FLAKY)
        self.assertEqual(r["c.d"]["classification"], m.NEWLY_REGRESSED)
        self.assertEqual(r["c.c"]["pass_rate"], "2/3")
        self.assertEqual(r["c.a"]["duration_p95"], 3.0)

    def test_ranking_and_output(self):
        runs = [suite(("a", "p", 1), ("b", "p", 1)), suite(("a", "p", 1), ("b", "f", 1)),
                suite(("a", "p", 1), ("b", "p", 1))]
        recs = m.classify_runs(runs)
        self.assertEqual(recs[0]["test"], "c.b")
        self.assertEqual(json.loads(m.to_json(recs))[0]["test"], "c.b")
        self.assertIn("| c.b | flaky |", m.to_markdown(recs))
        self.assertEqual(m.to_json(recs), m.to_json(m.classify_runs(runs)))

    def test_skipped(self):
        recs = m.classify_runs([suite(("a", "s", 1), ("b", "p", 1)),
                                suite(("a", "p", 1), ("b", "s", 1))])
        r = self.by_name(recs)
        self.assertEqual(r["c.a"]["skipped"], 1)
        self.assertEqual(r["c.a"]["runs"], 1)
        recs = m.classify_runs([suite(("a", "s", 1))])
        self.assertEqual(recs, [])

    def test_empty(self):
        self.assertEqual(m.classify_runs([]), [])
        self.assertEqual(m.classify_runs(["<testsuites/>"]), [])

    def test_entity_rejected(self):
        xml = '<?xml version="1.0"?><!DOCTYPE x [<!ENTITY e "v">]><testsuites>&e;</testsuites>'
        with self.assertRaises(m.JUnitFlakinessError):
            m.parse_junit_xml(xml)
        with self.assertRaises(m.JUnitFlakinessError):
            m.parse_junit_xml(xml.encode("utf-16"))
        with self.assertRaises(m.JUnitFlakinessError):
            m.parse_junit_xml("<testsuites><!ENTITY e 'v'></testsuites>")

    def test_malformed(self):
        with self.assertRaises(m.JUnitFlakinessError):
            m.parse_junit_xml("<testsuites>")
        with self.assertRaises(m.JUnitFlakinessError):
            m.parse_junit_xml("<other/>")


if __name__ == "__main__":
    unittest.main()
