import json
import unittest

from repo_ready.junit_flakiness_d25o2_194 import (
    FLAKY,
    NEWLY_REGRESSED,
    STABLE_FAIL,
    STABLE_PASS,
    JUnitParseError,
    analyze_runs,
    parse_junit_xml,
    to_json,
    to_markdown,
)


def report(*cases: tuple[str, str, float]) -> str:
    body = ""
    for name, status, t in cases:
        inner = {"failed": "<failure/>", "skipped": "<skipped/>", "passed": ""}[status]
        body += f'<testcase classname="c" name="{name}" time="{t}">{inner}</testcase>'
    return f'<testsuites><testsuite name="s">{body}</testsuite></testsuites>'


def run(*cases):
    return parse_junit_xml(report(*cases))


class TestJUnit(unittest.TestCase):
    def test_multi_run_transitions(self) -> None:
        runs = [
            run(("a", "passed", 1), ("b", "failed", 1), ("c", "passed", 1), ("d", "passed", 1)),
            run(("a", "passed", 2), ("b", "failed", 1), ("c", "failed", 1), ("d", "failed", 1)),
            run(("a", "passed", 3), ("b", "failed", 1), ("c", "failed", 1), ("d", "passed", 1)),
        ]
        by = {s.name: s for s in analyze_runs(runs)}
        self.assertEqual(by["c.a"].classification, STABLE_PASS)
        self.assertEqual(by["c.b"].classification, STABLE_FAIL)
        self.assertEqual(by["c.c"].classification, NEWLY_REGRESSED)
        self.assertEqual(by["c.d"].classification, FLAKY)
        self.assertEqual(by["c.d"].pass_rate_exact, "2/3")
        self.assertEqual(by["c.d"].transitions, 2)
        self.assertEqual(by["c.a"].p95_duration_s, 3)

    def test_skipped_ignored(self) -> None:
        runs = [run(("a", "passed", 1), ("s", "skipped", 0)), run(("a", "skipped", 0), ("s", "skipped", 0))]
        by = {s.name: s for s in analyze_runs(runs)}
        self.assertNotIn("c.s", by)
        self.assertEqual(by["c.a"].runs, 1)
        self.assertEqual(by["c.a"].skipped, 1)

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), [])
        self.assertEqual(parse_junit_xml('<testsuite name="x"/>'), [])
        self.assertEqual(analyze_runs([]), [])
        self.assertEqual(analyze_runs([[], []]), [])

    def test_entity_rejected(self) -> None:
        evil = '<!DOCTYPE x [<!ENTITY e "boom">]><testsuites>&e;</testsuites>'
        with self.assertRaises(JUnitParseError):
            parse_junit_xml(evil)
        with self.assertRaises(JUnitParseError):
            parse_junit_xml(evil.encode())
        with self.assertRaises(JUnitParseError):
            parse_junit_xml('<!ENTITY e "x"><testsuites/>')

    def test_malformed_and_bad_root(self) -> None:
        with self.assertRaises(JUnitParseError):
            parse_junit_xml("<testsuites>")
        with self.assertRaises(JUnitParseError):
            parse_junit_xml("<other/>")

    def test_output_deterministic_and_ranked(self) -> None:
        runs = [
            run(("z", "passed", 1), ("y", "failed", 1), ("f", "passed", 1)),
            run(("z", "passed", 1), ("y", "failed", 1), ("f", "failed", 1)),
        ]
        out = analyze_runs(runs)
        self.assertEqual([s.name for s in out], ["c.f", "c.y", "c.z"])
        self.assertEqual(to_json(out), to_json(list(reversed(out))))
        self.assertEqual(json.loads(to_json(out))[0]["name"], "c.f")
        md = to_markdown(out)
        self.assertEqual(md, to_markdown(list(reversed(out))))
        self.assertIn("| c.f | newly_regressed | 2 | 1 | 1/2 | 1.000 |", md)


if __name__ == "__main__":
    unittest.main()
