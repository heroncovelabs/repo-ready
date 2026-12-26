import json
import unittest

from repo_ready.junit_flakiness_d26o7a_155 import (
    FLAKY,
    NEWLY_REGRESSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    JUnitParseError,
    analyze_runs,
    parse_junit_xml,
    render_json,
    render_markdown,
)

BODIES = {"pass": "", "fail": "<failure/>", "error": "<error/>", "skip": "<skipped/>"}


def run(**cases):
    parts = []
    for name, spec in cases.items():
        outcome, time = spec if isinstance(spec, tuple) else (spec, 1)
        parts.append(
            f'<testcase classname="c" name="{name}" time="{time}">{BODIES[outcome]}</testcase>'
        )
    return f'<testsuites><testsuite name="s">{"".join(parts)}</testsuite></testsuites>'


class JUnitFlakinessTests(unittest.TestCase):
    def by_name(self, runs):
        return {r["test"]: r for r in analyze_runs(runs)}

    def test_transitions_across_runs(self):
        runs = [
            run(a="pass", b="pass", c="fail", d="pass"),
            run(a="pass", b="fail", c="fail", d="fail"),
            run(a="pass", b="fail", c="fail", d="pass"),
        ]
        got = self.by_name(runs)
        self.assertEqual(got["c::a"]["classification"], STABLE_PASS)
        self.assertEqual(got["c::b"]["classification"], NEWLY_REGRESSED)
        self.assertEqual(got["c::c"]["classification"], STABLE_FAIL)
        self.assertEqual(got["c::d"]["classification"], FLAKY)
        self.assertEqual(got["c::d"]["pass_rate"], "2/3")

    def test_fail_then_pass_is_flaky(self):
        got = self.by_name([run(a="fail"), run(a="pass")])
        self.assertEqual(got["c::a"]["classification"], FLAKY)

    def test_skipped_ignored(self):
        got = self.by_name(
            [run(a="pass", b="skip"), run(a="skip", b="skip"), run(a="pass", b="skip")]
        )
        self.assertEqual(got["c::a"]["classification"], STABLE_PASS)
        self.assertEqual(got["c::a"]["skipped"], 1)
        self.assertEqual(got["c::b"]["classification"], SKIPPED)
        self.assertIsNone(got["c::b"]["pass_rate"])

    def test_empty_suites(self):
        self.assertEqual(parse_junit_xml("<testsuites/>"), [])
        self.assertEqual(
            analyze_runs(["<testsuite/>", "<testsuites><testsuite/></testsuites>"]), []
        )
        self.assertEqual(analyze_runs([]), [])

    def test_p95_nearest_rank(self):
        runs = [run(a=("pass", i)) for i in range(1, 21)]
        self.assertEqual(self.by_name(runs)["c::a"]["duration_p95"], 19)

    def test_entity_and_doctype_rejected(self):
        bomb = '<?xml version="1.0"?><!DOCTYPE x [<!ENTITY a "b">]><testsuites>&a;</testsuites>'
        with self.assertRaises(JUnitParseError):
            parse_junit_xml(bomb)
        with self.assertRaises(JUnitParseError):
            parse_junit_xml(bomb.encode())
        with self.assertRaises(JUnitParseError):
            analyze_runs([run(a="pass"), bomb])

    def test_malformed_and_wrong_root(self):
        with self.assertRaises(JUnitParseError):
            parse_junit_xml("<testsuites>")
        with self.assertRaises(JUnitParseError):
            parse_junit_xml("<html/>")

    def test_deterministic_ranked_output(self):
        runs = [
            run(z="pass", a="pass", f="pass", g="fail"),
            run(z="fail", a="pass", f="fail", g="fail"),
        ]
        recs = analyze_runs(runs)
        self.assertEqual([r["test"] for r in recs], ["c::f", "c::z", "c::g", "c::a"])
        out = render_json(list(reversed(recs)))
        self.assertEqual(out, render_json(recs))
        self.assertEqual(json.loads(out)[0]["test"], "c::f")
        md = render_markdown(recs)
        self.assertEqual(md, render_markdown(list(reversed(recs))))
        self.assertTrue(md.splitlines()[2].startswith("| c::f | newly_regressed | 1/2 |"))


if __name__ == "__main__":
    unittest.main()
