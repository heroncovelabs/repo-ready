import json
import unittest

from repo_ready import junit_flakiness_d27o9a_167 as jf


def doc(*cases):
    body = ""
    for name, status, t in cases:
        inner = {"pass": "", "fail": "<failure/>", "skip": "<skipped/>"}[status]
        body += f'<testcase classname="c" name="{name}" time="{t}">{inner}</testcase>'
    return f'<testsuites><testsuite name="s">{body}</testsuite></testsuites>'


class TestFlakiness(unittest.TestCase):
    def classes(self, docs):
        rep = jf.analyze(docs)
        return {t["test_id"]: t for t in rep["tests"]}, rep

    def test_transitions(self):
        docs = [
            doc(("a", "pass", 1), ("b", "fail", 1), ("c", "pass", 1), ("d", "fail", 2)),
            doc(("a", "pass", 1), ("b", "fail", 1), ("c", "fail", 1), ("d", "pass", 1)),
            doc(("a", "pass", 1), ("b", "fail", 1), ("c", "pass", 1), ("d", "fail", 1)),
        ]
        t, _ = self.classes(docs)
        self.assertEqual(t["c.a"]["classification"], "stable_pass")
        self.assertEqual(t["c.b"]["classification"], "stable_fail")
        self.assertEqual(t["c.c"]["classification"], "flaky")
        self.assertEqual(t["c.c"]["pass_rate_fraction"], "2/3")
        self.assertEqual(t["c.d"]["duration_p95"], 2.0)

    def test_newly_regressed(self):
        t, _ = self.classes([doc(("a", "pass", 1)), doc(("a", "pass", 1)), doc(("a", "fail", 1))])
        self.assertEqual(t["c.a"]["classification"], "newly_regressed")

    def test_skipped(self):
        t, rep = self.classes(
            [doc(("a", "skip", 1), ("b", "pass", 1)), doc(("a", "skip", 1), ("b", "skip", 1))]
        )
        self.assertEqual(rep["skipped_only"], ["c.a"])
        self.assertEqual(t["c.b"]["skipped"], 1)
        self.assertEqual(t["c.b"]["classification"], "stable_pass")

    def test_empty_suites(self):
        rep = jf.analyze(["<testsuites/>", "<testsuite name='x'/>"])
        self.assertEqual(rep["tests"], [])
        self.assertEqual(rep["run_count"], 2)

    def test_entity_rejected(self):
        bad = '<!DOCTYPE x [<!ENTITY e "boom">]><testsuites>&e;</testsuites>'
        with self.assertRaises(jf.JUnitError):
            jf.parse_junit_xml(bad)
        with self.assertRaises(jf.JUnitError):
            jf.parse_junit_xml(bad.encode())
        with self.assertRaises(jf.JUnitError):
            jf.parse_junit_xml("<testsuites><!ENTITY e 'x'></testsuites>")

    def test_malformed(self):
        for bad in ("<a/>", "<testsuites>", doc(("a", "pass", "x"))):
            with self.assertRaises(jf.JUnitError):
                jf.parse_junit_xml(bad)

    def test_output_deterministic_and_ranked(self):
        docs = [
            doc(("z", "pass", 1), ("f", "fail", 1), ("a", "pass", 1)),
            doc(("z", "fail", 1), ("f", "fail", 1), ("a", "pass", 1)),
            doc(("z", "pass", 1), ("f", "fail", 1), ("a", "pass", 1)),
        ]
        rep = jf.analyze(docs)
        self.assertEqual([t["test_id"] for t in rep["tests"]], ["c.z", "c.f", "c.a"])
        self.assertEqual(jf.to_json(rep), jf.to_json(jf.analyze(docs)))
        self.assertEqual(json.loads(jf.to_json(rep)), rep)
        md = jf.to_markdown(rep).splitlines()
        self.assertTrue(md[2].startswith("| c.z "))


if __name__ == "__main__":
    unittest.main()
