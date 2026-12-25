import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d25o1_175 import (
    FLAKY,
    NEWLY_REGRESSED,
    STABLE_FAIL,
    STABLE_PASS,
    analyze_runs,
    parse_junit_run,
    percentile_95,
    to_json,
    to_markdown,
)

P, F, S = "passed", "failed", "skipped"


def run(**cases):
    """Build a report; each value is a (status, time) pair."""
    body = []
    for name, (status, time) in cases.items():
        child = {F: "<failure/>", S: "<skipped/>"}.get(status, "")
        body.append(
            f'<testcase classname="c" name="{name}" time="{time}">{child}</testcase>'
        )
    return "<testsuites><testsuite>" + "".join(body) + "</testsuite></testsuites>"


class JunitFlakinessTests(unittest.TestCase):
    def by_id(self, stats):
        return {s.identifier: s for s in stats}

    def test_multi_run_transitions(self):
        runs = [
            run(a=(P, 1), b=(F, 1), c=(P, 1), d=(F, 1)),
            run(a=(P, 1), b=(F, 1), c=(P, 1), d=(P, 1)),
            run(a=(P, 1), b=(F, 1), c=(F, 1), d=(F, 1)),
        ]
        got = self.by_id(analyze_runs(runs))
        self.assertEqual(got["c.a"].classification, STABLE_PASS)
        self.assertEqual(got["c.b"].classification, STABLE_FAIL)
        self.assertEqual(got["c.c"].classification, NEWLY_REGRESSED)
        self.assertEqual(got["c.d"].classification, FLAKY)
        self.assertEqual(got["c.d"].pass_rate, Fraction(1, 3))

    def test_skipped_ignored_for_rate(self):
        got = self.by_id(analyze_runs([run(a=(P, 1)), run(a=(S, 0)), run(a=(F, 1))]))
        self.assertEqual(got["c.a"].skips, 1)
        self.assertEqual(got["c.a"].pass_rate, Fraction(1, 2))
        self.assertEqual(got["c.a"].classification, NEWLY_REGRESSED)
        only = self.by_id(analyze_runs([run(a=(S, 0))]))["c.a"]
        self.assertIsNone(only.pass_rate)
        self.assertEqual(only.classification, STABLE_PASS)

    def test_empty_suites(self):
        self.assertEqual(analyze_runs([]), [])
        self.assertEqual(analyze_runs(["", "  ", "<testsuites/>"]), [])
        self.assertEqual(parse_junit_run("<testsuite/>"), [])

    def test_entity_and_doctype_rejected(self):
        evil = (
            '<!DOCTYPE x [<!ENTITY e "boom">]>'
            '<testsuite><testcase name="&e;"/></testsuite>'
        )
        with self.assertRaises(ValueError):
            parse_junit_run(evil)
        with self.assertRaises(ValueError):
            analyze_runs([run(a=(P, 1)), evil])
        with self.assertRaises(ValueError):
            parse_junit_run("<a><!ENTITY e 'x'></a>")
        with self.assertRaises(ValueError):
            parse_junit_run("<a>")

    def test_p95(self):
        self.assertIsNone(percentile_95([]))
        self.assertEqual(percentile_95([float(n) for n in range(1, 21)]), 19.0)
        self.assertEqual(percentile_95([5.0]), 5.0)

    def test_ranking_and_output_deterministic(self):
        runs = [
            run(z=(P, 1), flaky=(P, 2), bad=(F, 1)),
            run(z=(P, 1), flaky=(F, 2), bad=(F, 1)),
        ]
        stats = analyze_runs(runs)
        self.assertEqual([s.identifier for s in stats], ["c.flaky", "c.bad", "c.z"])
        self.assertEqual(to_json(stats, 2), to_json(analyze_runs(list(runs)), 2))
        data = json.loads(to_json(stats, 2))
        self.assertEqual(data["counts"][NEWLY_REGRESSED], 1)
        self.assertEqual(data["tests"][0]["pass_rate_exact"], "1/2")
        md = to_markdown(stats).splitlines()
        self.assertIn("c.flaky", md[2])
        self.assertIn("1/2 (50.0%)", md[2])
        self.assertEqual(len(md), 5)


if __name__ == "__main__":
    unittest.main()
