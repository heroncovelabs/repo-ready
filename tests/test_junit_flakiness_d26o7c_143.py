import json
import unittest

from repo_ready import junit_flakiness_d26o7c_143 as m


def suite(*cases):
    body = ""
    for name, status, t in cases:
        inner = {"p": "", "f": "<failure/>", "s": "<skipped/>"}[status]
        body += f'<testcase classname="c" name="{name}" time="{t}">{inner}</testcase>'
    return f"<testsuites><testsuite>{body}</testsuite></testsuites>"


def by_name(report):
    return {t["test"]: t for t in report["tests"]}


class TestFlakiness(unittest.TestCase):
    def test_transitions(self):
        runs = [
            suite(("a", "p", 1), ("b", "f", 1), ("c", "p", 1), ("d", "p", 1)),
            suite(("a", "p", 2), ("b", "f", 1), ("c", "f", 1), ("d", "f", 1)),
            suite(("a", "p", 3), ("b", "f", 1), ("c", "p", 1), ("d", "f", 1)),
        ]
        r = by_name(m.analyze_runs(runs))
        self.assertEqual(r["c.a"]["classification"], m.STABLE_PASS)
        self.assertEqual(r["c.b"]["classification"], m.STABLE_FAIL)
        self.assertEqual(r["c.c"]["classification"], m.FLAKY)
        self.assertEqual(r["c.d"]["classification"], m.NEWLY_REGRESSED)
        self.assertEqual(r["c.c"]["pass_rate"], "2/3")
        self.assertEqual(r["c.a"]["duration_p95"], 3.0)

    def test_skipped(self):
        r = by_name(m.analyze_runs([suite(("a", "s", 0)), suite(("a", "p", 1))]))
        self.assertEqual(r["c.a"]["skipped"], 1)
        self.assertEqual(r["c.a"]["pass_rate"], "1/1")
        r = by_name(m.analyze_runs([suite(("a", "s", 0))]))
        self.assertIsNone(r["c.a"]["pass_rate"])

    def test_empty(self):
        rep = m.analyze_runs(["<testsuites/>", "<testsuite/>"])
        self.assertEqual(rep["tests"], [])
        self.assertEqual(rep["run_count"], 2)
        self.assertEqual(m.analyze_runs([])["tests"], [])

    def test_entity_rejected(self):
        bad = '<?xml version="1.0"?><!DOCTYPE x [<!ENTITY e "v">]><testsuites>&e;</testsuites>'
        with self.assertRaises(m.JUnitFlakinessError):
            m.parse_junit_xml(bad)
        with self.assertRaises(m.JUnitFlakinessError):
            m.parse_junit_xml(bad.encode())

    def test_entity_after_comment_rejected(self):
        bad = '<!-- c --><!DOCTYPE x [<!ENTITY e "v">]><testsuites/>'
        with self.assertRaises(m.JUnitFlakinessError):
            m.parse_junit_xml(bad)

    def test_doctype_text_in_cdata_allowed(self):
        xml = (
            '<testsuite><testcase name="a"><system-out><![CDATA[<!DOCTYPE html>'
            "]]></system-out></testcase><!-- <!ENTITY x> --></testsuite>"
        )
        self.assertEqual(len(m.parse_junit_xml(xml)), 1)

    def test_malformed(self):
        for bad in ("<a/>", "<testsuites>", '<testsuite><testcase name="x" time="z"/></testsuite>'):
            with self.assertRaises(m.JUnitFlakinessError):
                m.parse_junit_xml(bad)

    def test_output_ranking_deterministic(self):
        runs = [suite(("z", "f", 1), ("a", "p", 1), ("m", "p", 1)),
                suite(("z", "f", 1), ("a", "f", 1), ("m", "p", 1))]
        rep = m.analyze_runs(runs)
        self.assertEqual([t["test"] for t in rep["tests"]], ["c.a", "c.z", "c.m"])
        self.assertEqual(m.to_json(rep), m.to_json(m.analyze_runs(runs)))
        self.assertEqual(json.loads(m.to_json(rep))["run_count"], 2)
        md = m.to_markdown(rep)
        self.assertTrue(md.startswith("| Test |"))
        self.assertLess(md.index("c.a"), md.index("c.z"))


if __name__ == "__main__":
    unittest.main()
