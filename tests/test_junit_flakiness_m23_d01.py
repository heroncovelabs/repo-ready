import json
import unittest

from repo_ready import junit_flakiness_m23_d01 as m


def doc(*cases):
    body = ""
    for name, status, t in cases:
        inner = {"p": "", "f": "<failure/>", "s": "<skipped/>"}[status]
        body += f'<testcase classname="c" name="{name}" time="{t}">{inner}</testcase>'
    return f'<testsuites><testsuite name="s">{body}</testsuite></testsuites>'


class TestFlakiness(unittest.TestCase):
    def test_transitions(self):
        runs = [
            doc(("a", "p", 1), ("b", "f", 1), ("c", "p", 1), ("d", "p", 2)),
            doc(("a", "p", 1), ("b", "f", 1), ("c", "f", 1), ("d", "f", 4)),
            doc(("a", "p", 1), ("b", "f", 1), ("c", "p", 1), ("d", "f", 3)),
        ]
        rows = {r["test"]: r for r in m.analyze(runs)}
        self.assertEqual(rows["c.a"]["classification"], m.STABLE_PASS)
        self.assertEqual(rows["c.b"]["classification"], m.STABLE_FAIL)
        self.assertEqual(rows["c.c"]["classification"], m.FLAKY)
        self.assertEqual(rows["c.c"]["pass_rate"], "66.67")
        self.assertEqual(rows["c.d"]["classification"], m.FLAKY)
        self.assertEqual(rows["c.d"]["duration_p95"], 4)

    def test_newly_regressed_and_ranking(self):
        runs = [doc(("a", "p", 1), ("f", "p", 1)), doc(("a", "f", 1), ("f", "f", 1)),
                doc(("a", "f", 1), ("f", "p", 1))]
        rows = m.analyze(runs)
        self.assertEqual(rows[0]["test"], "c.f")
        by = {r["test"]: r for r in rows}
        self.assertEqual(by["c.a"]["classification"], m.FLAKY)
        rows = m.analyze([doc(("a", "p", 1)), doc(("a", "p", 1)), doc(("a", "f", 1))])
        self.assertEqual(rows[0]["classification"], m.NEWLY_REGRESSED)

    def test_skipped(self):
        rows = m.analyze([doc(("a", "s", 1), ("b", "s", 1)), doc(("a", "p", 1), ("b", "s", 1))])
        self.assertEqual([r["test"] for r in rows], ["c.a"])
        self.assertEqual(rows[0]["skipped"], 1)
        self.assertEqual(rows[0]["classification"], m.STABLE_PASS)

    def test_empty(self):
        self.assertEqual(m.analyze([]), [])
        self.assertEqual(m.analyze(["<testsuites/>"]), [])
        self.assertIn("| Test |", m.to_markdown([]))

    def test_entity_rejected(self):
        bad = '<!DOCTYPE x [<!ENTITY e "boom">]><testsuites>&e;</testsuites>'
        with self.assertRaises(m.JUnitFlakinessError):
            m.parse_junit_xml(bad)
        with self.assertRaises(m.JUnitFlakinessError):
            m.parse_junit_xml(bad.encode())
        with self.assertRaises(m.JUnitFlakinessError):
            m.parse_junit_xml("<testsuites><!ENTITY e 'x'></testsuites>")

    def test_malformed(self):
        for bad in ("<a/>", "<testsuites", '<testsuite><testcase time="x" name="a"/></testsuite>'):
            with self.assertRaises(m.JUnitFlakinessError):
                m.parse_junit_xml(bad)

    def test_outputs_deterministic(self):
        runs = [doc(("b", "f", 1), ("a", "p", 1)), doc(("b", "p", 1), ("a", "p", 1))]
        rows = m.analyze(runs)
        self.assertEqual(m.to_json(rows), m.to_json(m.analyze(runs)))
        self.assertEqual(json.loads(m.to_json(rows))[0]["test"], "c.b")
        self.assertIn("| c.b | flaky | 50.00 |", m.to_markdown(rows))


if __name__ == "__main__":
    unittest.main()
