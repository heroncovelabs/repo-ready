import json
import unittest

from repo_ready import junit_flakiness_d27o10c_205 as m


def doc(*cases):
    body = ""
    for name, status, t in cases:
        inner = {"p": "", "f": "<failure/>", "s": "<skipped/>"}[status]
        body += f'<testcase classname="c" name="{name}" time="{t}">{inner}</testcase>'
    return f'<testsuites><testsuite name="s">{body}</testsuite></testsuites>'


def cats(docs):
    return {r["id"]: r["category"] for r in m.build_report(docs)}


class T(unittest.TestCase):
    def test_transitions(self):
        docs = [
            doc(("a", "p", 1), ("b", "f", 1), ("c", "p", 1), ("d", "p", 1)),
            doc(("a", "p", 2), ("b", "f", 1), ("c", "p", 1), ("d", "f", 1)),
            doc(("a", "p", 3), ("b", "f", 1), ("c", "f", 1), ("d", "p", 1)),
        ]
        self.assertEqual(
            cats(docs),
            {"c.a": "stable_pass", "c.b": "stable_fail",
             "c.c": "newly_regressed", "c.d": "flaky"},
        )
        recs = m.build_report(docs)
        self.assertEqual(recs[0]["id"], "c.d")
        a = [r for r in recs if r["id"] == "c.a"][0]
        self.assertEqual(a["pass_rate"], "3/3")
        self.assertEqual(a["duration_p95"], 3.0)

    def test_skipped(self):
        docs = [doc(("a", "s", 0), ("b", "p", 1)), doc(("a", "p", 1), ("b", "s", 0))]
        recs = m.build_report(docs)
        self.assertEqual({r["id"]: r["skipped"] for r in recs}, {"c.a": 1, "c.b": 1})
        self.assertEqual(cats([doc(("a", "s", 0))]), {})

    def test_empty(self):
        self.assertEqual(m.parse_junit_xml("<testsuites/>"), [])
        self.assertEqual(m.build_report([]), [])
        self.assertEqual(m.build_report(["<testsuite/>"]), [])

    def test_entity_rejected(self):
        bad = '<!DOCTYPE x [<!ENTITY e "v">]><testsuites>&e;</testsuites>'
        with self.assertRaises(m.JUnitFlakinessError):
            m.parse_junit_xml(bad)
        with self.assertRaises(m.JUnitFlakinessError):
            m.parse_junit_xml(bad.encode("utf-16"))
        with self.assertRaises(m.JUnitFlakinessError):
            m.parse_junit_xml("<testsuites><!ENTITY e 'v'></testsuites>")

    def test_cdata_doctype_allowed(self):
        x = ('<testsuite><testcase name="a"><system-out><![CDATA[<!DOCTYPE html>]]>'
             "</system-out></testcase></testsuite>")
        self.assertEqual(m.parse_junit_xml(x)[0].status, "passed")

    def test_unknown_child_and_duplicates(self):
        with self.assertRaises(m.JUnitFlakinessError):
            m.parse_junit_xml('<testsuite><testcase name="a"><rerunFailure/></testcase></testsuite>')
        with self.assertRaises(m.JUnitFlakinessError):
            m.parse_junit_xml(doc(("a", "p", 1), ("a", "f", 1)))

    def test_malformed(self):
        for bad in ("<a", "<foo/>", "<testsuite><testcase/></testsuite>"):
            with self.assertRaises(m.JUnitFlakinessError):
                m.parse_junit_xml(bad)

    def test_output(self):
        recs = m.build_report([doc(("a|b", "p", 1)), doc(("a|b", "f", 1))])
        self.assertEqual(json.loads(m.to_json(recs))[0]["category"], "newly_regressed")
        self.assertIn("c.a\\|b", m.to_markdown(recs))
        self.assertEqual(m.to_json(recs), m.to_json(list(recs)))


if __name__ == "__main__":
    unittest.main()
