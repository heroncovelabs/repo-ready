import json
import unittest

from repo_ready import junit_flakiness_d26o8b_131 as m


def suite(*cases):
    body = ""
    for name, status, t in cases:
        inner = {"p": "", "f": "<failure/>", "e": "<error/>", "s": "<skipped/>"}[status]
        body += f'<testcase classname="C" name="{name}" time="{t}">{inner}</testcase>'
    return f'<testsuites><testsuite name="s">{body}</testsuite></testsuites>'


def by_name(rows):
    return {r["test"]: r for r in rows}


class TestFlakiness(unittest.TestCase):
    def test_transitions(self):
        runs = [
            suite(("a", "p", 1), ("b", "f", 1), ("c", "p", 1), ("d", "p", 1)),
            suite(("a", "p", 1), ("b", "f", 1), ("c", "p", 1), ("d", "f", 3)),
            suite(("a", "p", 1), ("b", "f", 1), ("c", "f", 2), ("d", "p", 1)),
        ]
        rows = by_name(m.analyze(runs))
        self.assertEqual(rows["C.a"]["classification"], "stable_pass")
        self.assertEqual(rows["C.b"]["classification"], "stable_fail")
        self.assertEqual(rows["C.c"]["classification"], "newly_regressed")
        self.assertEqual(rows["C.d"]["classification"], "flaky")
        self.assertAlmostEqual(rows["C.d"]["pass_rate"], 0.666667)
        self.assertEqual(rows["C.d"]["duration_p95"], 3.0)

    def test_skipped_ignored(self):
        rows = by_name(m.analyze([suite(("a", "p", 1)), suite(("a", "s", 0)), suite(("a", "f", 1))]))
        self.assertEqual(rows["C.a"]["classification"], "newly_regressed")
        self.assertEqual(rows["C.a"]["skipped"], 1)
        only = by_name(m.analyze([suite(("z", "s", 0))]))
        self.assertIsNone(only["C.z"]["pass_rate"])

    def test_empty_suites(self):
        self.assertEqual(m.analyze(["<testsuites/>", "<testsuite/>"]), [])
        self.assertEqual(m.analyze([]), [])

    def test_entity_rejected(self):
        bad = '<!DOCTYPE x [<!ENTITY e "v">]><testsuites>&e;</testsuites>'
        with self.assertRaises(m.JUnitFlakinessError):
            m.parse_junit_xml(bad)
        with self.assertRaises(m.JUnitFlakinessError):
            m.parse_junit_xml(bad.encode("utf-16"))
        with self.assertRaises(m.JUnitFlakinessError):
            m.parse_junit_xml("<testsuites><!ENTITY e 'v'></testsuites>")

    def test_malformed(self):
        for bad in ("<testsuites>", "<other/>", '<testsuite><testcase name="a" time="x"/></testsuite>',
                    "<testsuite><testcase/></testsuite>"):
            with self.assertRaises(m.JUnitFlakinessError):
                m.parse_junit_xml(bad)

    def test_output_sorted_and_deterministic(self):
        runs = [suite(("a", "p", 1), ("b", "p", 1), ("c", "f", 1)),
                suite(("a", "p", 1), ("b", "f", 1), ("c", "f", 1))]
        rows = m.analyze(runs)
        self.assertEqual([r["test"] for r in rows], ["C.b", "C.c", "C.a"])
        self.assertEqual(m.to_json(rows), m.to_json(m.analyze(runs)))
        self.assertEqual(json.loads(m.to_json(rows))[0]["test"], "C.b")
        md = m.to_markdown(rows)
        self.assertIn("| C.b | newly_regressed | 50.00% |", md)
        self.assertEqual(md.splitlines()[0][:6], "| Test")


if __name__ == "__main__":
    unittest.main()
