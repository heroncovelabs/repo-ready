import json
import unittest

from repo_ready.junit_flakiness_d26o7c_167 import (
    classify_runs,
    parse_junit_run,
    to_json,
    to_markdown,
)


def run(**cases):
    out = []
    for name, (status, t) in cases.items():
        inner = {"passed": "", "failed": "<failure/>", "skipped": "<skipped/>"}[status]
        out.append(f'<testcase classname="c" name="{name}" time="{t}">{inner}</testcase>')
    return "<testsuites><testsuite>" + "".join(out) + "</testsuite></testsuites>"


class TestFlakiness(unittest.TestCase):
    def test_transitions(self):
        runs = [
            run(a=("passed", 1), b=("failed", 1), c=("passed", 1), d=("passed", 1)),
            run(a=("passed", 2), b=("failed", 1), c=("failed", 1), d=("failed", 1)),
            run(a=("passed", 3), b=("failed", 1), c=("passed", 1), d=("failed", 1)),
        ]
        rows = {r["test"]: r for r in classify_runs(runs)}
        self.assertEqual(rows["c.a"]["classification"], "stable_pass")
        self.assertEqual(rows["c.b"]["classification"], "stable_fail")
        self.assertEqual(rows["c.c"]["classification"], "flaky")
        self.assertEqual(rows["c.d"]["classification"], "newly_regressed")
        self.assertEqual(rows["c.c"]["pass_rate"], "2/3")
        self.assertEqual(rows["c.a"]["duration_p95_s"], 3.0)

    def test_newly_regressed(self):
        runs = [run(a=("passed", 1)), run(a=("passed", 1)), run(a=("failed", 1))]
        self.assertEqual(classify_runs(runs)[0]["classification"], "newly_regressed")

    def test_skipped_ignored(self):
        runs = [run(a=("passed", 1)), run(a=("skipped", 9)), run(a=("passed", 1))]
        row = classify_runs(runs)[0]
        self.assertEqual(row["classification"], "stable_pass")
        self.assertEqual(row["skipped"], 1)
        self.assertEqual(row["pass_rate"], "2/2")
        only = classify_runs([run(a=("skipped", 1))])[0]
        self.assertIsNone(only["pass_rate"])

    def test_empty(self):
        self.assertEqual(classify_runs([]), [])
        self.assertEqual(classify_runs(["", "<testsuites/>"]), [])
        self.assertEqual(parse_junit_run(""), {})

    def test_entity_rejected(self):
        xml = '<!DOCTYPE x [<!ENTITY e "v">]><testsuites>&e;</testsuites>'
        with self.assertRaises(ValueError):
            parse_junit_run(xml)
        with self.assertRaises(ValueError):
            parse_junit_run('<testsuites><!ENTITY e "v"></testsuites>')

    def test_cdata_doctype_text_allowed(self):
        xml = (
            '<testsuite><testcase name="a"><failure><![CDATA[<!DOCTYPE html>]]>'
            "</failure></testcase></testsuite>"
        )
        self.assertEqual(parse_junit_run(xml)["a"][0], "failed")

    def test_structure_fail_closed(self):
        for xml in (
            "<html/>",
            "<testsuite><testcase/></testsuite>",
            '<testsuite><testcase name="a"/><testcase name="a"/></testsuite>',
        ):
            with self.assertRaises(ValueError):
                parse_junit_run(xml)

    def test_malformed(self):
        with self.assertRaises(ValueError):
            parse_junit_run("<a>")
        with self.assertRaises(ValueError):
            parse_junit_run('<testcase name="a" time="x"/>')

    def test_ranking_and_output(self):
        runs = [
            run(a=("passed", 1), b=("failed", 1), c=("passed", 1)),
            run(a=("passed", 1), b=("failed", 1), c=("failed", 1)),
            run(a=("passed", 1), b=("failed", 1), c=("passed", 1)),
        ]
        rows = classify_runs(runs)
        self.assertEqual([r["test"] for r in rows], ["c.c", "c.b", "c.a"])
        self.assertEqual(to_json(rows), to_json(classify_runs(runs)))
        self.assertEqual(json.loads(to_json(rows))[0]["test"], "c.c")
        self.assertIn("| c.c | flaky | 2/3 |", to_markdown(rows))


if __name__ == "__main__":
    unittest.main()
