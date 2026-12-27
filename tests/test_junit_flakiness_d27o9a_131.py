import json
import unittest

from repo_ready import junit_flakiness_d27o9a_131 as m


def suite(*cases):
    body = ""
    for name, status, t in cases:
        inner = {"p": "", "f": "<failure/>", "e": "<error/>", "s": "<skipped/>"}[status]
        body += f'<testcase classname="c" name="{name}" time="{t}">{inner}</testcase>'
    return f"<testsuites><testsuite>{body}</testsuite></testsuites>"


def by_name(report):
    return {t["test"]: t for t in report["tests"]}


class TestFlakiness(unittest.TestCase):
    def test_transitions(self):
        runs = [
            suite(("a", "p", 1), ("b", "f", 1), ("c", "p", 1), ("d", "p", 1)),
            suite(("a", "p", 1), ("b", "f", 1), ("c", "p", 1), ("d", "f", 1)),
            suite(("a", "p", 2), ("b", "e", 1), ("c", "f", 1), ("d", "p", 1)),
        ]
        r = m.analyze_runs(runs)
        t = by_name(r)
        self.assertEqual(t["c.a"]["classification"], m.STABLE_PASS)
        self.assertEqual(t["c.b"]["classification"], m.STABLE_FAIL)
        self.assertEqual(t["c.c"]["classification"], m.NEWLY_REGRESSED)
        self.assertEqual(t["c.d"]["classification"], m.FLAKY)
        self.assertEqual(t["c.d"]["pass_rate"], "2/3")
        self.assertEqual(t["c.a"]["duration_p95"], 2.0)
        self.assertEqual([x["test"] for x in r["tests"]], ["c.c", "c.d", "c.b", "c.a"])

    def test_skipped(self):
        r = m.analyze_runs([suite(("a", "s", 0), ("b", "p", 1)), suite(("a", "p", 1), ("b", "s", 0))])
        t = by_name(r)
        self.assertEqual(t["c.a"]["skipped"], 1)
        self.assertEqual(t["c.a"]["classification"], m.STABLE_PASS)
        r = m.analyze_runs([suite(("a", "s", 0))])
        self.assertEqual(r["skipped_only"], ["c.a"])
        self.assertEqual(r["tests"], [])

    def test_empty(self):
        r = m.analyze_runs(["<testsuites/>", "<testsuite/>"])
        self.assertEqual(r["tests"], [])
        self.assertEqual(r["run_count"], 2)
        self.assertEqual(m.analyze_runs([])["tests"], [])

    def test_entity_rejected(self):
        for doc in (
            '<!DOCTYPE x [<!ENTITY e "v">]><testsuites>&e;</testsuites>',
            '<?xml version="1.0"?><!ENTITY e "v"><testsuites/>',
            b'<!DOCTYPE x><testsuites/>',
        ):
            with self.assertRaises(m.JUnitFlakinessError):
                m.parse_junit(doc)

    def test_doctype_text_in_cdata_and_comment_allowed(self):
        doc = (
            "<testsuite><!-- <!DOCTYPE x> --><testcase name=\"a\">"
            "<system-out><![CDATA[<!DOCTYPE html><!ENTITY e>]]></system-out>"
            "</testcase></testsuite>"
        )
        self.assertEqual(m.parse_junit(doc)[0].status, m.PASSED)

    def test_malformed(self):
        for doc in ("<a", "<other/>", "<testsuite><testcase/></testsuite>",
                    '<testsuite><testcase name="x" time="bad"/></testsuite>'):
            with self.assertRaises(m.JUnitFlakinessError):
                m.parse_junit(doc)

    def test_outputs_deterministic(self):
        runs = [suite(("b", "p", 1), ("a", "f", 1)), suite(("b", "f", 1), ("a", "p", 1))]
        r = m.analyze_runs(runs)
        self.assertEqual(m.to_json(r), m.to_json(m.analyze_runs(runs)))
        self.assertEqual(json.loads(m.to_json(r))["run_count"], 2)
        md = m.to_markdown(r)
        self.assertIn("| c.a | flaky | 1/2 (50.0%) | 1 | 0.5 | 1.0 |", md)
        self.assertLess(md.index("c.a"), md.index("c.b"))


if __name__ == "__main__":
    unittest.main()
