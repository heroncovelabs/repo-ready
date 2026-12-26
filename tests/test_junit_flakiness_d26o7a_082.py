import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d26o7a_082 import (
    FLAKY,
    NEWLY_REGRESSED,
    STABLE_FAIL,
    STABLE_PASS,
    JUnitSecurityError,
    analyze_runs,
    nearest_rank_p95,
    parse_junit_xml,
    to_json,
    to_markdown,
)


def suite(*cases: str, name: str = "unit") -> str:
    return f'<?xml version="1.0"?><testsuites><testsuite name="{name}">{"".join(cases)}</testsuite></testsuites>'


def ok(name: str, t: float = 0.1, cls: str = "pkg.mod") -> str:
    return f'<testcase classname="{cls}" name="{name}" time="{t}"/>'


def bad(name: str, t: float = 0.1, cls: str = "pkg.mod") -> str:
    return f'<testcase classname="{cls}" name="{name}" time="{t}"><failure message="x"/></testcase>'


def skip(name: str, cls: str = "pkg.mod") -> str:
    return f'<testcase classname="{cls}" name="{name}" time="0"><skipped/></testcase>'


def find(report, identifier):
    return next(t for t in report.tests if t.identifier == identifier)


class TestC1Parsing(unittest.TestCase):
    def test_parses_testsuites_into_cases_with_status_and_duration(self):
        cases = parse_junit_xml(suite(ok("a", 0.5), bad("b", 1.25), skip("c")))
        self.assertEqual([c.identifier for c in cases], ["pkg.mod.a", "pkg.mod.b", "pkg.mod.c"])
        self.assertEqual([c.status for c in cases], ["passed", "failed", "skipped"])
        self.assertEqual(cases[1].duration, 1.25)

    def test_accepts_single_testsuite_root_and_bytes(self):
        xml = b'<testsuite name="u"><testcase name="t" time="2"/></testsuite>'
        cases = parse_junit_xml(xml)
        self.assertEqual(len(cases), 1)
        self.assertEqual(cases[0].identifier, "t")
        self.assertEqual(cases[0].duration, 2.0)

    def test_rejects_doctype_fail_closed(self):
        xml = '<?xml version="1.0"?><!DOCTYPE testsuites><testsuites/>'
        with self.assertRaises(JUnitSecurityError):
            parse_junit_xml(xml)

    def test_rejects_doctype_in_bytes(self):
        with self.assertRaises(JUnitSecurityError):
            parse_junit_xml(b'<!DOCTYPE testsuites SYSTEM "http://x/y"><testsuites/>')

    def test_rejects_malformed_xml_and_unknown_root(self):
        with self.assertRaises(ValueError):
            parse_junit_xml("<testsuites><testsuite>")
        with self.assertRaises(ValueError):
            parse_junit_xml("<html/>")

    def test_rejects_invalid_time_attribute(self):
        with self.assertRaises(ValueError):
            parse_junit_xml('<testsuite><testcase name="t" time="nan"/></testsuite>')


class TestC2Classification(unittest.TestCase):
    def test_stable_pass_and_stable_fail(self):
        runs = [("r1", suite(ok("a"), bad("b"))), ("r2", suite(ok("a"), bad("b")))]
        report = analyze_runs(runs)
        self.assertEqual(find(report, "pkg.mod.a").category, STABLE_PASS)
        self.assertEqual(find(report, "pkg.mod.b").category, STABLE_FAIL)

    def test_flaky_when_passes_and_failures_alternate(self):
        runs = [("r1", suite(ok("a"))), ("r2", suite(bad("a"))), ("r3", suite(ok("a")))]
        test = find(analyze_runs(runs), "pkg.mod.a")
        self.assertEqual(test.category, FLAKY)
        self.assertEqual(test.transitions, 2)

    def test_newly_regressed_when_pass_turns_into_persistent_failure(self):
        runs = [("r1", suite(ok("a"))), ("r2", suite(ok("a"))), ("r3", suite(bad("a"))), ("r4", suite(bad("a")))]
        self.assertEqual(find(analyze_runs(runs), "pkg.mod.a").category, NEWLY_REGRESSED)

    def test_fail_then_pass_is_flaky_not_regressed(self):
        runs = [("r1", suite(bad("a"))), ("r2", suite(ok("a")))]
        self.assertEqual(find(analyze_runs(runs), "pkg.mod.a").category, FLAKY)

    def test_exact_pass_rate_and_duration_p95(self):
        durations = [float(i) for i in range(1, 21)]  # 1..20
        runs = []
        for i, d in enumerate(durations):
            runs.append((f"r{i}", suite(bad("a", d) if i % 3 == 0 else ok("a", d))))
        test = find(analyze_runs(runs), "pkg.mod.a")
        # failures at indices 0,3,6,9,12,15,18 -> 7 failed, 13 passed of 20
        self.assertEqual(test.pass_rate, Fraction(13, 20))
        self.assertEqual(test.duration_p95, 19.0)  # nearest rank: ceil(0.95*20)=19

    def test_nearest_rank_p95_edges(self):
        self.assertIsNone(nearest_rank_p95([]))
        self.assertEqual(nearest_rank_p95([5.0]), 5.0)
        self.assertEqual(nearest_rank_p95([float(i) for i in range(1, 101)]), 95.0)

    def test_unclassified_skipped_only_tests_are_listed_separately(self):
        runs = [("r1", suite(skip("s"))), ("r2", suite(skip("s")))]
        report = analyze_runs(runs)
        self.assertEqual(report.tests, ())
        self.assertEqual(report.skipped_only, ("pkg.mod.s",))


class TestC3Output(unittest.TestCase):
    def test_json_is_deterministic_regardless_of_testcase_order(self):
        runs_a = [("r1", suite(ok("a"), bad("b"), ok("c"))), ("r2", suite(bad("a"), bad("b"), ok("c")))]
        runs_b = [("r1", suite(bad("b"), ok("c"), ok("a"))), ("r2", suite(ok("c"), bad("a"), bad("b")))]
        out_a = to_json(analyze_runs(runs_a))
        out_b = to_json(analyze_runs(runs_b))
        self.assertEqual(out_a, out_b)
        data = json.loads(out_a)
        self.assertEqual([t["identifier"] for t in data["tests"]], sorted(t["identifier"] for t in data["tests"]))
        self.assertEqual(data["tests"][0]["pass_rate_exact"], "1/2")

    def test_triage_ranks_by_flakiness_then_failures(self):
        runs = [
            ("r1", suite(ok("flaky"), ok("hard"), ok("steady"))),
            ("r2", suite(bad("flaky"), bad("hard"), ok("steady"))),
            ("r3", suite(ok("flaky"), bad("hard"), ok("steady"))),
        ]
        report = analyze_runs(runs)
        self.assertEqual([t.identifier for t in report.ranked],
                         ["pkg.mod.flaky", "pkg.mod.hard", "pkg.mod.steady"])
        md = to_markdown(report)
        rows = [line for line in md.splitlines() if line.startswith("| ") and "pkg.mod." in line]
        self.assertTrue(rows[0].startswith("| 1 | pkg.mod.flaky |"))
        self.assertTrue(rows[1].startswith("| 2 | pkg.mod.hard |"))
        self.assertIn("| flaky |", rows[0])

    def test_markdown_escapes_pipes_in_identifiers(self):
        runs = [("r1", suite(ok("a|b"))), ("r2", suite(bad("a|b")))]
        self.assertIn(r"a\|b", to_markdown(analyze_runs(runs)))


class TestC4Edges(unittest.TestCase):
    def test_multi_run_transition_counts_across_four_runs(self):
        runs = [("r1", suite(ok("a"))), ("r2", suite(bad("a"))),
                ("r3", suite(bad("a"))), ("r4", suite(ok("a")))]
        test = find(analyze_runs(runs), "pkg.mod.a")
        self.assertEqual(test.transitions, 2)
        self.assertEqual(test.flakiness, Fraction(2, 3))
        self.assertEqual(test.category, FLAKY)

    def test_skipped_runs_are_excluded_from_history_and_counted(self):
        runs = [("r1", suite(ok("a"))), ("r2", suite(skip("a"))), ("r3", suite(ok("a")))]
        test = find(analyze_runs(runs), "pkg.mod.a")
        self.assertEqual(test.statuses, ("passed", "passed"))
        self.assertEqual(test.skipped, 1)
        self.assertEqual(test.category, STABLE_PASS)
        self.assertEqual(test.pass_rate, Fraction(1))

    def test_skipped_run_does_not_hide_transition(self):
        runs = [("r1", suite(ok("a"))), ("r2", suite(skip("a"))), ("r3", suite(bad("a")))]
        self.assertEqual(find(analyze_runs(runs), "pkg.mod.a").category, NEWLY_REGRESSED)

    def test_empty_suites_and_no_runs_produce_empty_report(self):
        report = analyze_runs([("r1", "<testsuites/>"), ("r2", '<testsuite name="x"/>')])
        self.assertEqual(report.tests, ())
        self.assertEqual(report.run_ids, ("r1", "r2"))
        self.assertEqual(json.loads(to_json(report))["tests"], [])
        self.assertEqual(analyze_runs([]).tests, ())

    def test_entity_declaration_in_run_is_rejected_before_parsing(self):
        bomb = ('<!DOCTYPE testsuites [<!ENTITY a "x"><!ENTITY b "&a;&a;">]>'
                '<testsuites><testsuite><testcase name="&b;"/></testsuite></testsuites>')
        with self.assertRaises(JUnitSecurityError):
            analyze_runs([("r1", suite(ok("a"))), ("r2", bomb)])

    def test_external_entity_reference_is_rejected(self):
        xml = ('<!DOCTYPE t [<!ENTITY ext SYSTEM "file:///etc/passwd">]>'
               '<testsuite><testcase name="&ext;"/></testsuite>')
        with self.assertRaises(JUnitSecurityError):
            parse_junit_xml(xml)

    def test_comments_and_cdata_are_not_treated_as_declarations(self):
        xml = '<testsuite><!-- note --><testcase name="t"><system-out><![CDATA[<b>]]></system-out></testcase></testsuite>'
        self.assertEqual([c.identifier for c in parse_junit_xml(xml)], ["t"])


if __name__ == "__main__":
    unittest.main()
