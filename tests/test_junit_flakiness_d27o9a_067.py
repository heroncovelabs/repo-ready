import json
import unittest

from repo_ready.junit_flakiness_d27o9a_067 import (
    JUnitError,
    classify_runs,
    parse_junit_xml,
    to_json,
    to_markdown,
)


def run(*cases):
    body = ""
    for name, status, t in cases:
        inner = {"p": "", "f": "<failure/>", "s": "<skipped/>"}[status]
        body += f'<testcase classname="c" name="{name}" time="{t}">{inner}</testcase>'
    return f'<testsuites><testsuite name="s">{body}</testsuite></testsuites>'


def by_id(results):
    return {r["id"]: r for r in results}


class TestFlakiness(unittest.TestCase):
    def test_transitions(self):
        runs = [
            run(("a", "p", 1), ("b", "f", 1), ("c", "p", 1), ("d", "f", 1)),
            run(("a", "p", 2), ("b", "f", 1), ("c", "p", 1), ("d", "p", 1)),
            run(("a", "p", 3), ("b", "f", 1), ("c", "f", 1), ("d", "f", 1)),
        ]
        r = by_id(classify_runs(runs))
        self.assertEqual(r["c.a"]["classification"], "stable_pass")
        self.assertEqual(r["c.b"]["classification"], "stable_fail")
        self.assertEqual(r["c.c"]["classification"], "newly_regressed")
        self.assertEqual(r["c.d"]["classification"], "flaky")
        self.assertEqual(r["c.d"]["pass_rate"], "1/3")
        self.assertEqual(r["c.a"]["duration_p95"], 3.0)

    def test_skipped(self):
        r = by_id(classify_runs([run(("a", "s", 0)), run(("a", "p", 1))]))
        self.assertEqual(r["c.a"]["skipped"], 1)
        self.assertEqual(r["c.a"]["pass_rate"], "1/1")
        r = by_id(classify_runs([run(("a", "s", 0))]))
        self.assertIsNone(r["c.a"]["pass_rate"])

    def test_empty(self):
        self.assertEqual(parse_junit_xml("<testsuites/>"), [])
        self.assertEqual(classify_runs(["<testsuite/>"]), [])
        self.assertEqual(classify_runs([]), [])

    def test_entity_rejected(self):
        for doc in (
            '<!DOCTYPE x [<!ENTITY e "v">]><testsuites>&e;</testsuites>',
            '<?xml version="1.0"?><!ENTITY e "v"><testsuites/>',
        ):
            with self.assertRaises(JUnitError):
                parse_junit_xml(doc)

    def test_cdata_doctype_text_allowed(self):
        doc = (
            '<testsuites><testsuite><testcase name="a">'
            "<system-out><![CDATA[<!DOCTYPE html>]]></system-out>"
            "</testcase></testsuite></testsuites>"
        )
        self.assertEqual(len(parse_junit_xml(doc)), 1)

    def test_bytes_encoding_honoured(self):
        doc = '<?xml version="1.0" encoding="ISO-8859-1"?><testsuite><testcase name="caf\xe9"/></testsuite>'
        self.assertEqual(parse_junit_xml(doc.encode("latin-1"))[0]["id"], "caf\xe9")
        with self.assertRaises(JUnitError):
            parse_junit_xml(b'<testsuite><testcase name="\xff"/></testsuite>')
        with self.assertRaises(JUnitError):
            parse_junit_xml(b'<!DOCTYPE x><testsuites/>')

    def test_malformed(self):
        with self.assertRaises(JUnitError):
            parse_junit_xml("<testsuites>")
        with self.assertRaises(JUnitError):
            parse_junit_xml("<other/>")

    def test_output_sorted_and_deterministic(self):
        runs = [run(("a", "p", 1), ("b", "f", 1)), run(("a", "f", 1), ("b", "p", 1))]
        res = classify_runs(runs)
        self.assertEqual(to_json(res), to_json(classify_runs(runs)))
        self.assertEqual([x["id"] for x in res], ["c.b", "c.a"])
        self.assertEqual(json.loads(to_json(res))[0]["flakiness"], 1.0)
        md = to_markdown(res)
        self.assertIn("| c.b | flaky | 1/2 (50.0%) |", md)


if __name__ == "__main__":
    unittest.main()
