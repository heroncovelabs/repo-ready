import json
import unittest

from repo_ready.junit_flakiness_d27n2_132 import (
    JUnitFlakinessError,
    analyze_runs,
    parse_junit,
    render_json,
    render_markdown,
)


def run(**tests):
    """tests: name=(status, time)."""
    cases = []
    for name, (status, time) in tests.items():
        body = {"failed": "<failure/>", "skipped": "<skipped/>", "passed": ""}[status]
        cases.append(f'<testcase classname="c" name="{name}" time="{time}">{body}</testcase>')
    return '<testsuites><testsuite name="s">' + "".join(cases) + "</testsuite></testsuites>"


def by_name(rows):
    return {r["test"]: r for r in rows}


class TestFlakiness(unittest.TestCase):
    def test_transitions(self) -> None:
        runs = [
            run(a=("passed", 1), b=("failed", 1), c=("passed", 1), d=("passed", 1)),
            run(a=("passed", 2), b=("failed", 1), c=("passed", 1), d=("failed", 1)),
            run(a=("passed", 3), b=("failed", 1), c=("failed", 1), d=("passed", 1)),
        ]
        rows = by_name(analyze_runs(runs))
        self.assertEqual(rows["c.a"]["classification"], "stable_pass")
        self.assertEqual(rows["c.b"]["classification"], "stable_fail")
        self.assertEqual(rows["c.c"]["classification"], "newly_regressed")
        self.assertEqual(rows["c.d"]["classification"], "flaky")
        self.assertEqual(rows["c.d"]["pass_rate"], "0.6667")
        self.assertEqual(rows["c.a"]["duration_p95"], 3.0)
        self.assertEqual(analyze_runs(runs)[0]["test"], "c.d")

    def test_skipped(self) -> None:
        rows = by_name(analyze_runs([run(a=("skipped", 0), b=("passed", 1)), run(a=("skipped", 0), b=("skipped", 0))]))
        self.assertEqual(rows["c.a"]["skipped"], 2)
        self.assertIsNone(rows["c.a"]["pass_rate"])
        self.assertEqual(rows["c.b"]["runs"], 1)
        self.assertEqual(rows["c.b"]["skipped"], 1)

    def test_empty(self) -> None:
        self.assertEqual(analyze_runs([]), [])
        self.assertEqual(analyze_runs(["<testsuites/>", "<testsuite/>"]), [])
        self.assertIn("_No tests found._", render_markdown([]))

    def test_entity_rejected(self) -> None:
        bad = '<?xml version="1.0"?><!DOCTYPE x [<!ENTITY e "boom">]><testsuites>&e;</testsuites>'
        for payload in (bad, bad.encode(), '<!ENTITY e "x"><testsuites/>'):
            with self.assertRaises(JUnitFlakinessError):
                parse_junit(payload)

    def test_malformed(self) -> None:
        for payload in ("<testsuites>", "<other/>", '<testsuite><testcase/></testsuite>',
                        '<testsuite><testcase name="a" time="-1"/></testsuite>'):
            with self.assertRaises(JUnitFlakinessError):
                parse_junit(payload)

    def test_render_deterministic(self) -> None:
        rows = analyze_runs([run(a=("passed", 1)), run(a=("failed", 1))])
        self.assertEqual(render_json(rows), render_json(rows))
        self.assertEqual(json.loads(render_json(rows))[0]["classification"], "newly_regressed")
        md = render_markdown(rows)
        self.assertIn("| c.a | newly_regressed | 2 | 1 | 1 | 0 | 0.5000 | 1 | 1.0 |", md)


if __name__ == "__main__":
    unittest.main()
