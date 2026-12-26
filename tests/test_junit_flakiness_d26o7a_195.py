import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d26o7a_195 import (
    FLAKY,
    NEWLY_REGRESSED,
    STABLE_FAIL,
    STABLE_PASS,
    CaseResult,
    analyze_runs,
    parse_junit_run,
    to_json,
    to_markdown,
)


def _run(**outcomes):
    """Build a run from name=(status, duration) pairs."""
    return tuple(CaseResult(name, status, dur) for name, (status, dur) in outcomes.items())


def _suite(*cases: str) -> str:
    return '<?xml version="1.0"?><testsuites><testsuite name="s">' + "".join(cases) + "</testsuite></testsuites>"


def _ok(name, t="0.1"):
    return f'<testcase classname="m" name="{name}" time="{t}"/>'


def _fail(name, t="0.1"):
    return f'<testcase classname="m" name="{name}" time="{t}"><failure message="x"/></testcase>'


def _skip(name, t="0"):
    return f'<testcase classname="m" name="{name}" time="{t}"><skipped/></testcase>'


class TestXmlParsing(unittest.TestCase):
    def test_parses_testsuites_outcomes_and_durations(self):
        xml = _suite(_ok("a", "0.5"), _fail("b", "1.25"), _skip("c"))
        cases = parse_junit_run(xml)
        self.assertEqual(
            [(c.identifier, c.status, c.duration) for c in cases],
            [("m.a", "passed", 0.5), ("m.b", "failed", 1.25), ("m.c", "skipped", 0.0)],
        )

    def test_rejects_doctype_fail_closed(self):
        payload = '<!DOCTYPE t [<!ENTITY xxe SYSTEM "file:///etc/passwd">]><t/>'
        with self.assertRaisesRegex(ValueError, "DOCTYPE/ENTITY"):
            parse_junit_run(payload)

    def test_rejects_entity_declaration_anywhere(self):
        payload = _suite(_ok("a")).replace(
            "<testsuite", '<!ENTITY a "aaaa"><testsuite', 1
        )
        with self.assertRaisesRegex(ValueError, "DOCTYPE/ENTITY"):
            parse_junit_run(payload)

    def test_rejects_doctype_after_comment_and_bom(self):
        payload = "\ufeff<!-- c --><!DOCTYPE t><t/>"
        with self.assertRaises(ValueError):
            parse_junit_run(payload)

    def test_rejects_entity_reference_without_declaration(self):
        payload = _suite(_ok("a")).replace('name="a"', 'name="&xxe;"')
        with self.assertRaises(ValueError):
            parse_junit_run(payload)

    def test_malformed_xml_raises_without_echoing_content(self):
        with self.assertRaises(ValueError) as ctx:
            parse_junit_run("<testsuites><testcase name='secret-token'")
        self.assertNotIn("secret-token", str(ctx.exception))

    def test_invalid_time_rejected(self):
        for bad in ("nan", "-1", "inf", "soon"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    parse_junit_run(_suite(f'<testcase name="a" time="{bad}"/>'))

    def test_type_error_on_non_string(self):
        with self.assertRaises(TypeError):
            parse_junit_run(b"<x/>")


class TestEmptyAndSkipped(unittest.TestCase):
    def test_empty_document_has_no_cases(self):
        self.assertEqual(parse_junit_run(""), ())
        self.assertEqual(parse_junit_run("   \n"), ())

    def test_suite_without_testcases_is_empty(self):
        self.assertEqual(parse_junit_run(_suite()), ())
        report = analyze_runs([parse_junit_run(_suite())])
        self.assertEqual(report.run_count, 1)
        self.assertEqual(report.tests, ())
        self.assertEqual(report.skipped_only, ())

    def test_no_runs_at_all(self):
        report = analyze_runs([])
        self.assertEqual(report.run_count, 0)
        self.assertEqual(report.tests, ())

    def test_skipped_only_test_is_not_classified(self):
        report = analyze_runs(
            [parse_junit_run(_suite(_skip("s"))), parse_junit_run(_suite(_skip("s")))]
        )
        self.assertEqual(report.tests, ())
        self.assertEqual(report.skipped_only, ("m.s",))

    def test_skips_excluded_from_pass_rate(self):
        runs = [
            parse_junit_run(_suite(_ok("t"))),
            parse_junit_run(_suite(_skip("t"))),
            parse_junit_run(_suite(_ok("t"))),
            parse_junit_run(_suite(_fail("t"))),
        ]
        (t,) = analyze_runs(runs).tests
        self.assertEqual((t.runs_seen, t.executed, t.skipped), (4, 3, 1))
        self.assertEqual(t.pass_rate, Fraction(2, 3))
        self.assertEqual(t.classification, NEWLY_REGRESSED)

    def test_duplicate_identifier_in_one_run_failed_wins(self):
        cases = parse_junit_run(_suite(_ok("d"), _fail("d")))
        self.assertEqual([(c.identifier, c.status) for c in cases], [("m.d", "failed")])
        cases = parse_junit_run(_suite(_skip("d"), _skip("d")))
        self.assertEqual([c.status for c in cases], ["skipped"])


class TestTransitions(unittest.TestCase):
    def _classify(self, *statuses):
        runs = []
        for status in statuses:
            if status == "passed":
                runs.append(_run(t=("passed", 1.0)))
            elif status == "failed":
                runs.append(_run(t=("failed", 1.0)))
            else:
                runs.append(_run(t=("skipped", 0.0)))
        (t,) = analyze_runs(runs).tests
        return t

    def test_always_passing_is_stable_pass(self):
        t = self._classify("passed", "passed", "passed")
        self.assertEqual(t.classification, STABLE_PASS)
        self.assertEqual(t.pass_rate, Fraction(1))
        self.assertEqual(t.transitions, 0)
        self.assertEqual(t.flakiness, Fraction(0))

    def test_always_failing_is_stable_fail(self):
        t = self._classify("failed", "failed")
        self.assertEqual(t.classification, STABLE_FAIL)
        self.assertEqual(t.pass_rate, Fraction(0))

    def test_pass_then_fail_is_newly_regressed(self):
        t = self._classify("passed", "passed", "failed")
        self.assertEqual(t.classification, NEWLY_REGRESSED)
        self.assertEqual(t.transitions, 1)

    def test_single_failing_run_is_not_newly_regressed(self):
        self.assertEqual(self._classify("failed").classification, STABLE_FAIL)

    def test_fail_then_recover_is_flaky(self):
        t = self._classify("failed", "passed")
        self.assertEqual(t.classification, FLAKY)
        self.assertEqual(t.pass_rate, Fraction(1, 2))

    def test_alternating_is_flaky_with_exact_flakiness(self):
        t = self._classify("passed", "failed", "passed", "failed", "passed")
        self.assertEqual(t.classification, FLAKY)
        self.assertEqual(t.transitions, 4)
        self.assertEqual(t.flakiness, Fraction(1))
        self.assertEqual(t.pass_rate, Fraction(3, 5))

    def test_regression_after_flakiness_is_flaky_not_new(self):
        t = self._classify("passed", "failed", "passed", "failed")
        self.assertEqual(t.classification, FLAKY)

    def test_partial_transitions_flakiness_fraction(self):
        t = self._classify("passed", "passed", "failed", "failed", "passed")
        self.assertEqual(t.transitions, 2)
        self.assertEqual(t.flakiness, Fraction(2, 4))

    def test_absent_runs_count_only_in_runs_seen(self):
        runs = [_run(a=("passed", 1.0)), _run(b=("failed", 1.0)), _run(a=("failed", 2.0))]
        report = analyze_runs(runs)
        a = next(t for t in report.tests if t.identifier == "a")
        b = next(t for t in report.tests if t.identifier == "b")
        self.assertEqual((a.runs_seen, a.classification), (2, NEWLY_REGRESSED))
        self.assertEqual((b.runs_seen, b.classification), (1, STABLE_FAIL))


class TestDurationP95(unittest.TestCase):
    def test_nearest_rank_p95(self):
        runs = [_run(t=("passed", float(i))) for i in range(1, 21)]
        (t,) = analyze_runs(runs).tests
        self.assertEqual(t.duration_p95, 19.0)

    def test_p95_ignores_skipped_durations(self):
        runs = [_run(t=("passed", 2.0)), _run(t=("skipped", 999.0)), _run(t=("passed", 4.0))]
        (t,) = analyze_runs(runs).tests
        self.assertEqual(t.duration_p95, 4.0)

    def test_p95_single_value(self):
        (t,) = analyze_runs([_run(t=("failed", 0.25))]).tests
        self.assertEqual(t.duration_p95, 0.25)


class TestRankingAndRendering(unittest.TestCase):
    def _report(self):
        runs = [
            _run(flaky=("passed", 1.0), hard=("failed", 1.0), ok=("passed", 1.0), reg=("passed", 1.0)),
            _run(flaky=("failed", 1.0), hard=("failed", 1.0), ok=("passed", 1.0), reg=("failed", 1.0)),
            _run(flaky=("passed", 1.0), hard=("failed", 1.0), ok=("passed", 1.0), reg=("failed", 1.0)),
        ]
        return analyze_runs(runs)

    def test_ranking_by_flakiness_then_failures(self):
        ids = [t.identifier for t in self._report().tests]
        self.assertEqual(ids, ["flaky", "reg", "hard", "ok"])

    def test_json_is_sorted_and_deterministic(self):
        report = self._report()
        out = to_json(report)
        self.assertEqual(out, to_json(self._report()))
        data = json.loads(out)
        self.assertEqual(data["run_count"], 3)
        flaky = data["tests"][0]
        self.assertEqual(flaky["pass_rate"], "2/3")
        self.assertEqual(flaky["flakiness"], "1/1")
        self.assertEqual(list(flaky), sorted(flaky))
        self.assertTrue(out.endswith("\n"))

    def test_markdown_table_order_and_content(self):
        md = to_markdown(self._report())
        rows = [line for line in md.splitlines() if line.startswith("| ") and line[2].isdigit()]
        self.assertEqual(len(rows), 4)
        self.assertIn("| 1 | flaky | flaky | 2/3 | 1/1 | 1 | 3 |", rows[0])
        self.assertIn("| 2 | reg | flaky | 1/3 | 1/2 | 2 | 3 | 1.000 |", rows[1])
        self.assertEqual(md, to_markdown(self._report()))

    def test_markdown_escapes_pipes_and_lists_skipped_only(self):
        report = analyze_runs([_run(**{"a|b": ("passed", 1.0), "s": ("skipped", 0.0)})])
        md = to_markdown(report)
        self.assertIn("a\\|b", md)
        self.assertIn("Skipped only (not classified): s", md)


if __name__ == "__main__":
    unittest.main()
