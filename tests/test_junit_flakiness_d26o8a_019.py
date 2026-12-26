import json
import unittest

from repo_ready import junit_flakiness_d26o8a_019 as m


def suite(*cases):
    body = ""
    for name, status, t in cases:
        inner = {"p": "", "f": "<failure/>", "s": "<skipped/>"}[status]
        body += f'<testcase classname="C" name="{name}" time="{t}">{inner}</testcase>'
    return f'<testsuites><testsuite name="s">{body}</testsuite></testsuites>'


def by_name(report):
    return {t["test"]: t for t in report["tests"]}


class TestFlakiness(unittest.TestCase):
    def test_transitions(self):
        runs = [
            suite(("a", "p", 1), ("b", "f", 1), ("c", "p", 1), ("d", "p", 1)),
            suite(("a", "p", 1), ("b", "f", 1), ("c", "p", 1), ("d", "f", 2)),
            suite(("a", "p", 1), ("b", "f", 1), ("c", "p", 1), ("d", "p", 3)),
            suite(("a", "p", 1), ("b", "f", 1), ("c", "f", 1), ("d", "f", 4)),
        ]
        r = by_name(m.analyze_runs(runs))
        self.assertEqual(r["C.a"]["classification"], m.STABLE_PASS)
        self.assertEqual(r["C.b"]["classification"], m.STABLE_FAIL)
        self.assertEqual(r["C.c"]["classification"], m.NEWLY_REGRESSED)
        self.assertEqual(r["C.d"]["classification"], m.FLAKY)
        self.assertEqual(r["C.d"]["pass_rate"], "2/4")
        self.assertEqual(r["C.d"]["duration_p95"], 4.0)

    def test_single_transition(self):
        runs = [
            suite(("r", "p", 1), ("g", "f", 1)),
            suite(("r", "p", 1), ("g", "f", 1)),
            suite(("r", "f", 1), ("g", "p", 1)),
            suite(("r", "f", 1), ("g", "p", 1)),
        ]
        r = by_name(m.analyze_runs(runs))
        self.assertEqual(r["C.r"]["classification"], m.NEWLY_REGRESSED)
        self.assertEqual(r["C.g"]["classification"], m.STABLE_PASS)

    def test_skipped_excluded(self):
        runs = [suite(("a", "p", 1)), suite(("a", "s", 0)), suite(("a", "p", 1))]
        t = by_name(m.analyze_runs(runs))["C.a"]
        self.assertEqual(t["classification"], m.STABLE_PASS)
        self.assertEqual(t["skipped"], 1)
        self.assertEqual(t["pass_rate"], "2/2")

    def test_empty_suites(self):
        rep = m.analyze_runs(["<testsuites/>", "<testsuite name='x'/>"])
        self.assertEqual(rep["tests"], [])
        self.assertEqual(rep["run_count"], 2)
        self.assertIn("| Test |", m.render_markdown(rep))

    def test_entity_rejected(self):
        bad = '<?xml version="1.0"?><!DOCTYPE x [<!ENTITY e "v">]><testsuites>&e;</testsuites>'
        with self.assertRaises(m.JUnitParseError):
            m.parse_junit_xml(bad)
        with self.assertRaises(m.JUnitParseError):
            m.parse_junit_xml(bad.encode())

    def test_malformed(self):
        with self.assertRaises(m.JUnitParseError):
            m.parse_junit_xml("<testsuites>")
        with self.assertRaises(m.JUnitParseError):
            m.parse_junit_xml("<other/>")

    def test_ranking_and_determinism(self):
        runs = [
            suite(("x", "p", 1), ("y", "f", 1), ("z", "p", 1)),
            suite(("x", "f", 1), ("y", "f", 1), ("z", "p", 1)),
            suite(("x", "p", 1), ("y", "f", 1), ("z", "p", 1)),
        ]
        rep = m.analyze_runs(runs)
        self.assertEqual([t["test"] for t in rep["tests"]], ["C.x", "C.y", "C.z"])
        self.assertEqual(m.render_json(rep), m.render_json(m.analyze_runs(runs)))
        self.assertEqual(json.loads(m.render_json(rep))["summary"]["flaky"], 1)
        self.assertIn("| C.x | flaky |", m.render_markdown(rep))


if __name__ == "__main__":
    unittest.main()
