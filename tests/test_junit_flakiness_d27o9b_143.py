import json
import unittest

from repo_ready.junit_flakiness_d27o9b_143 import (
    JUnitError,
    classify_runs,
    parse_junit_xml,
    to_json,
    to_markdown,
)


def run(**cases):
    out = ['<testsuites><testsuite name="s">']
    for name, (status, t) in cases.items():
        inner = {"pass": "", "fail": "<failure/>", "error": "<error/>", "skip": "<skipped/>"}[status]
        out.append(f'<testcase classname="c" name="{name}" time="{t}">{inner}</testcase>')
    out.append("</testsuite></testsuites>")
    return "".join(out)


class TestFlakiness(unittest.TestCase):
    def test_transitions(self):
        runs = [
            run(a=("pass", 1), b=("fail", 1), c=("pass", 1), d=("pass", 1)),
            run(a=("pass", 2), b=("error", 1), c=("fail", 1), d=("fail", 1)),
            run(a=("pass", 3), b=("fail", 1), c=("pass", 1), d=("fail", 1)),
        ]
        res = classify_runs(runs)
        cat = {t["test"]: t for t in res["tests"]}
        self.assertEqual(cat["c.a"]["category"], "stable_pass")
        self.assertEqual(cat["c.b"]["category"], "stable_fail")
        self.assertEqual(cat["c.c"]["category"], "flaky")
        self.assertEqual(cat["c.c"]["pass_rate"], "2/3")
        self.assertEqual(cat["c.d"]["category"], "newly_regressed")
        self.assertEqual(cat["c.a"]["duration_p95"], 3.0)
        self.assertEqual([t["test"] for t in res["tests"][:2]], ["c.d", "c.c"])

    def test_newly_regressed(self):
        res = classify_runs([run(a=("pass", 1)), run(a=("pass", 1)), run(a=("fail", 1))])
        self.assertEqual(res["tests"][0]["category"], "newly_regressed")

    def test_persistent_regression_and_duplicates(self):
        res = classify_runs([run(a=("pass", 1)), run(a=("pass", 1)), run(a=("fail", 1)), run(a=("fail", 1))])
        self.assertEqual(res["tests"][0]["category"], "newly_regressed")
        res = classify_runs([run(a=("fail", 1)), run(a=("pass", 1)), run(a=("fail", 1))])
        self.assertEqual(res["tests"][0]["category"], "flaky")
        dup = '<testsuite><testcase name="a"/><testcase name="a"/></testsuite>'
        with self.assertRaises(JUnitError):
            classify_runs([dup])

    def test_skipped(self):
        res = classify_runs([run(a=("skip", 1), b=("pass", 1)), run(a=("skip", 1), b=("skip", 1))])
        self.assertEqual(res["skipped_only"], ["c.a"])
        self.assertEqual(res["tests"][0]["skipped"], 1)
        self.assertEqual(res["tests"][0]["runs"], 1)

    def test_empty(self):
        res = classify_runs(["<testsuites/>", '<testsuite name="x"/>'])
        self.assertEqual(res["tests"], [])
        self.assertEqual(parse_junit_xml("<testsuites/>"), [])
        self.assertEqual(len(to_markdown(res).splitlines()), 2)

    def test_entity_rejected(self):
        bad = '<?xml version="1.0"?><!DOCTYPE x [<!ENTITY e "v">]><testsuites>&e;</testsuites>'
        with self.assertRaises(JUnitError):
            parse_junit_xml(bad)
        with self.assertRaises(JUnitError):
            parse_junit_xml(bad.encode())
        with self.assertRaises(JUnitError):
            parse_junit_xml('<!ENTITY a "b"><testsuites/>')

    def test_malformed(self):
        for bad in ("<testsuites>", "<other/>", '<testsuite><testcase name="a" time="x"/></testsuite>',
                    '<testsuite><testcase time="1"/></testsuite>'):
            with self.assertRaises(JUnitError):
                parse_junit_xml(bad)

    def test_deterministic_output(self):
        runs = [run(a=("pass", 1), b=("fail", 1)), run(a=("fail", 1), b=("pass", 1))]
        j = to_json(classify_runs(runs))
        self.assertEqual(j, to_json(classify_runs(runs)))
        self.assertEqual(json.loads(j)["run_count"], 2)
        self.assertIn("| c.b | flaky | 1/2 |", to_markdown(classify_runs(runs)))


if __name__ == "__main__":
    unittest.main()
