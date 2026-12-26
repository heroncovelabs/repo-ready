import json
import unittest

from repo_ready import junit_flakiness_d26o8b_043 as m


def doc(*cases):
    body = ""
    for name, status, t in cases:
        inner = {"p": "", "f": "<failure/>", "s": "<skipped/>"}[status]
        body += f'<testcase classname="c" name="{name}" time="{t}">{inner}</testcase>'
    return f"<testsuites><testsuite>{body}</testsuite></testsuites>"


def kinds(report):
    return {t["test"]: t["classification"] for t in report["tests"]}


class TestFlakiness(unittest.TestCase):
    def test_transitions(self):
        runs = [
            doc(("a", "p", 1), ("b", "f", 1), ("c", "p", 1), ("d", "p", 1)),
            doc(("a", "p", 1), ("b", "f", 1), ("c", "f", 1), ("d", "f", 1)),
            doc(("a", "p", 2), ("b", "f", 1), ("c", "p", 1), ("d", "f", 1)),
        ]
        r = m.analyze_xml_runs(runs)
        self.assertEqual(
            kinds(r),
            {
                "c.a": "stable_pass",
                "c.b": "stable_fail",
                "c.c": "flaky",
                "c.d": "newly_regressed",
            },
        )
        c = next(t for t in r["tests"] if t["test"] == "c.c")
        self.assertEqual(c["pass_rate"], "2/3")
        self.assertEqual(r["tests"][0]["test"], "c.c")

    def test_p95(self):
        runs = [doc(("a", "p", i)) for i in range(1, 21)]
        r = m.analyze_xml_runs(runs)
        self.assertEqual(r["tests"][0]["duration_p95"], 19.0)

    def test_skipped(self):
        r = m.analyze_xml_runs([doc(("a", "s", 0), ("b", "p", 1)), doc(("a", "s", 0), ("b", "s", 0))])
        self.assertEqual(r["skipped_only"], ["c.a"])
        b = r["tests"][0]
        self.assertEqual((b["runs"], b["skipped"]), (1, 1))

    def test_empty(self):
        r = m.analyze_xml_runs(["<testsuites/>", "<testsuite/>"])
        self.assertEqual(r["tests"], [])
        self.assertIn("| Test |", m.render_markdown(r))

    def test_entity_rejected(self):
        bad = '<?xml version="1.0"?><!DOCTYPE x [<!ENTITY e "v">]><testsuites>&e;</testsuites>'
        with self.assertRaises(m.JUnitFlakinessError):
            m.parse_junit_xml(bad)
        with self.assertRaises(m.JUnitFlakinessError):
            m.parse_junit_xml(bad.encode())
        with self.assertRaises(m.JUnitFlakinessError):
            m.parse_junit_xml("<testsuites><!ENTITY e 'v'></testsuites>")

    def test_malformed(self):
        with self.assertRaises(m.JUnitFlakinessError):
            m.parse_junit_xml("<testsuites>")
        with self.assertRaises(m.JUnitFlakinessError):
            m.parse_junit_xml("<other/>")

    def test_deterministic_output(self):
        runs = [doc(("b", "f", 1), ("a", "p", 1))]
        r = m.analyze_xml_runs(runs)
        self.assertEqual(m.render_json(r), m.render_json(m.analyze_xml_runs(runs)))
        self.assertEqual(json.loads(m.render_json(r))["run_count"], 1)
        self.assertIn("c.b", m.render_markdown(r))


if __name__ == "__main__":
    unittest.main()
