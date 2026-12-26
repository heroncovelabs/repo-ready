import json
import unittest

from repo_ready import junit_flakiness_d26o7a_131 as m


def suite(*cases):
    body = ""
    for name, status, t in cases:
        inner = {"p": "", "f": "<failure/>", "s": "<skipped/>"}[status]
        body += f'<testcase classname="c" name="{name}" time="{t}">{inner}</testcase>'
    return f"<testsuites><testsuite>{body}</testsuite></testsuites>"


def by_id(report):
    return {t["id"]: t for t in report["tests"]}


class FlakinessTests(unittest.TestCase):
    def test_transitions(self):
        runs = [
            suite(("a", "p", 1), ("b", "f", 1), ("c", "p", 1), ("d", "p", 1)),
            suite(("a", "p", 1), ("b", "f", 1), ("c", "f", 1), ("d", "f", 1)),
            suite(("a", "p", 2), ("b", "f", 1), ("c", "p", 1), ("d", "f", 1)),
        ]
        r = by_id(m.analyze_runs(runs))
        self.assertEqual(r["c.a"]["classification"], "stable_pass")
        self.assertEqual(r["c.b"]["classification"], "stable_fail")
        self.assertEqual(r["c.c"]["classification"], "flaky")
        self.assertEqual(r["c.d"]["classification"], "newly_regressed")
        self.assertEqual(r["c.c"]["pass_rate"], round(2 / 3, 6))
        self.assertEqual(r["c.a"]["duration_p95"], 2)

    def test_skipped(self):
        r = by_id(m.analyze_runs([suite(("a", "s", 0)), suite(("a", "p", 1))]))
        self.assertEqual(r["c.a"]["skipped"], 1)
        self.assertEqual(r["c.a"]["pass_rate"], 1.0)
        r = by_id(m.analyze_runs([suite(("a", "s", 0))]))
        self.assertIsNone(r["c.a"]["pass_rate"])

    def test_empty(self):
        rep = m.analyze_runs(["<testsuites/>"])
        self.assertEqual(rep["tests"], [])
        self.assertEqual(m.analyze_runs([])["run_count"], 0)

    def test_entity_rejected(self):
        bad = '<!DOCTYPE x [<!ENTITY e "v">]><testsuites>&e;</testsuites>'
        with self.assertRaises(m.JUnitFlakinessError):
            m.parse_junit(bad)
        with self.assertRaises(m.JUnitFlakinessError):
            m.parse_junit(bad.encode())
        with self.assertRaises(m.JUnitFlakinessError):
            m.parse_junit("<testsuites><!ENTITY e 'v'></testsuites>")

    def test_doctype_text_in_cdata_and_comment_allowed(self):
        doc = (
            "<testsuites><!-- <!DOCTYPE x> --><testsuite>"
            '<testcase name="a"><system-out><![CDATA[<!DOCTYPE html>]]>'
            "</system-out></testcase></testsuite></testsuites>"
        )
        self.assertEqual(len(m.parse_junit(doc)), 1)

    def test_malformed(self):
        for bad in ("<a", "<foo/>", '<testsuite><testcase/></testsuite>',
                    '<testsuite><testcase name="x" time="z"/></testsuite>'):
            with self.assertRaises(m.JUnitFlakinessError):
                m.parse_junit(bad)

    def test_output_deterministic_and_ranked(self):
        runs = [suite(("z", "p", 1), ("a", "p", 1), ("f", "f", 1)),
                suite(("z", "f", 1), ("a", "f", 1), ("f", "f", 1)),
                suite(("z", "p", 1), ("a", "p", 1), ("f", "f", 1))]
        rep = m.analyze_runs(runs)
        self.assertEqual(m.to_json(rep), m.to_json(m.analyze_runs(runs)))
        self.assertEqual(json.loads(m.to_json(rep))["run_count"], 3)
        self.assertEqual([t["id"] for t in rep["tests"]], ["c.a", "c.z", "c.f"])
        md = m.to_markdown(rep).splitlines()
        self.assertTrue(md[2].startswith("| c.a | flaky"))


if __name__ == "__main__":
    unittest.main()
