import json
import unittest

from repo_ready.junit_flakiness_d24e1_049 import (
    analyze_reports,
    parse_junit_xml,
    to_json,
    to_markdown,
)

CHILD = {"p": "", "f": "<failure/>", "e": "<error/>", "s": "<skipped/>"}


def report(*cases):
    body = ""
    for name, status, time in cases:
        body += (
            f'<testcase classname="c" name="{name}" time="{time}">'
            f"{CHILD[status]}</testcase>"
        )
    return f"<testsuites><testsuite>{body}</testsuite></testsuites>"


class TestJunitFlakiness(unittest.TestCase):
    def by_id(self, stats):
        return {s.identifier: s for s in stats}

    def test_transitions(self):
        runs = [
            report(("a", "p", 1), ("b", "f", 1), ("c", "p", 1), ("d", "p", 1)),
            report(("a", "p", 1), ("b", "f", 1), ("c", "f", 2), ("d", "f", 1)),
            report(("a", "p", 3), ("b", "e", 1), ("c", "p", 1), ("d", "f", 1)),
        ]
        s = self.by_id(analyze_reports(runs))
        self.assertEqual(s["c.a"].classification, "stable_pass")
        self.assertEqual(s["c.b"].classification, "stable_fail")
        self.assertEqual(s["c.c"].classification, "flaky")
        self.assertEqual(s["c.d"].classification, "newly_regressed")
        self.assertEqual(s["c.c"].pass_rate, "2/3")
        self.assertEqual(s["c.a"].duration_p95, 3.0)

    def test_skipped(self):
        runs = [
            report(("a", "p", 1), ("z", "s", 0)),
            report(("a", "s", 0), ("z", "s", 0)),
            report(("a", "f", 1), ("z", "s", 0)),
        ]
        s = self.by_id(analyze_reports(runs))
        self.assertEqual(s["c.a"].classification, "newly_regressed")
        self.assertEqual(s["c.a"].skips, 1)
        self.assertEqual(s["c.a"].pass_rate, "1/2")
        self.assertEqual(s["c.z"].classification, "skipped")

    def test_empty(self):
        self.assertEqual(parse_junit_xml("  "), [])
        self.assertEqual(analyze_reports([]), [])
        self.assertEqual(analyze_reports(["", "<testsuites/>"]), [])
        self.assertEqual(json.loads(to_json([]))["tests"], [])

    def test_entity_rejected(self):
        evil = '<?xml version="1.0"?><!DOCTYPE x [<!ENTITY e "boom">]><testsuite/>'
        with self.assertRaises(ValueError):
            parse_junit_xml(evil)
        with self.assertRaises(ValueError):
            parse_junit_xml('<testsuite><!ENTITY e "x"></testsuite>')
        with self.assertRaises(ValueError):
            parse_junit_xml("<testsuite>")

    def test_deterministic_output_and_ranking(self):
        runs = [
            report(("a", "p", 1), ("b", "p", 1), ("c", "f", 1)),
            report(("a", "f", 1), ("b", "p", 1), ("c", "f", 1)),
            report(("a", "p", 1), ("b", "p", 1), ("c", "f", 1)),
        ]
        stats = analyze_reports(runs)
        self.assertEqual([s.identifier for s in stats], ["c.a", "c.c", "c.b"])
        self.assertEqual(to_json(stats), to_json(analyze_reports(runs)))
        md = to_markdown(stats).splitlines()
        self.assertTrue(md[2].startswith("| c.a | flaky | 2/3 |"))
        self.assertEqual(len(md), 5)


if __name__ == "__main__":
    unittest.main()
