import json
import unittest

from repo_ready.junit_flakiness_d26o7a_107 import (
    FLAKY,
    NEWLY_REGRESSED,
    STABLE_FAIL,
    STABLE_PASS,
    analyze_runs,
    parse_junit_xml,
)


def _run(*cases: str) -> str:
    return '<?xml version="1.0"?><testsuites><testsuite name="s">' + "".join(
        cases
    ) + "</testsuite></testsuites>"


def _ok(name: str, t: str = "0.1") -> str:
    return f'<testcase classname="pkg.T" name="{name}" time="{t}"/>'


def _bad(name: str, t: str = "0.1") -> str:
    return (
        f'<testcase classname="pkg.T" name="{name}" time="{t}">'
        "<failure>boom</failure></testcase>"
    )


def _skip(name: str) -> str:
    return f'<testcase classname="pkg.T" name="{name}"><skipped/></testcase>'


def _by_id(report, identifier):
    return next(t for t in report.tests if t.identifier == identifier)


class ParseAndEntityRejectionTests(unittest.TestCase):
    def test_parses_outcomes_and_durations(self):
        cases = parse_junit_xml(_run(_ok("a", "1.5"), _bad("b"), _skip("c")))
        self.assertEqual(
            [(c.identifier, c.status, c.duration) for c in cases],
            [("pkg.T.a", "pass", 1.5), ("pkg.T.b", "fail", 0.1), ("pkg.T.c", "skip", None)],
        )

    def test_rejects_doctype_fail_closed(self):
        payload = '<?xml version="1.0"?><!DOCTYPE r [<!ENTITY x "y">]><r/>'
        with self.assertRaises(ValueError):
            parse_junit_xml(payload)

    def test_rejects_entity_declaration_anywhere(self):
        payload = (
            "<testsuites><testsuite>"
            '<testcase name="a"><system-out><!ENTITY e SYSTEM "file:///etc/passwd"></system-out>'
            "</testcase></testsuite></testsuites>"
        )
        with self.assertRaises(ValueError):
            parse_junit_xml(payload)

    def test_rejects_entity_reference_expansion_attempt_in_run_list(self):
        payload = '<!doctype testsuites [<!ENTITY a "AAAA">]><testsuites>&a;</testsuites>'
        with self.assertRaises(ValueError):
            analyze_runs([_run(_ok("a")), payload])

    def test_rejects_malformed_xml_without_echoing_content(self):
        with self.assertRaises(ValueError) as ctx:
            parse_junit_xml("<testsuites><testcase name='hunter2'>")
        self.assertNotIn("hunter2", str(ctx.exception))

    def test_rejects_negative_time(self):
        with self.assertRaises(ValueError):
            parse_junit_xml(_run(_ok("a", "-1")))

    def test_rejects_non_string(self):
        with self.assertRaises(TypeError):
            parse_junit_xml(b"<testsuites/>")


class ClassificationTransitionTests(unittest.TestCase):
    def test_stable_pass(self):
        report = analyze_runs([_run(_ok("a")), _run(_ok("a")), _run(_ok("a"))])
        t = _by_id(report, "pkg.T.a")
        self.assertEqual(t.classification, STABLE_PASS)
        self.assertEqual(t.pass_rate, 1.0)
        self.assertEqual(t.flakiness, 0.0)

    def test_stable_fail(self):
        report = analyze_runs([_run(_bad("a")), _run(_bad("a"))])
        self.assertEqual(_by_id(report, "pkg.T.a").classification, STABLE_FAIL)
        self.assertEqual(_by_id(report, "pkg.T.a").pass_rate, 0.0)

    def test_newly_regressed_single_pass_to_fail_transition(self):
        report = analyze_runs([_run(_ok("a")), _run(_ok("a")), _run(_bad("a")), _run(_bad("a"))])
        t = _by_id(report, "pkg.T.a")
        self.assertEqual(t.classification, NEWLY_REGRESSED)
        self.assertEqual(t.pass_rate, 0.5)

    def test_flaky_alternating_outcomes(self):
        report = analyze_runs([_run(_ok("a")), _run(_bad("a")), _run(_ok("a")), _run(_ok("a"))])
        t = _by_id(report, "pkg.T.a")
        self.assertEqual(t.classification, FLAKY)
        self.assertEqual(t.pass_rate, 0.75)
        self.assertEqual(t.flakiness, 2 / 3)

    def test_recovered_test_is_flaky_not_regressed(self):
        report = analyze_runs([_run(_bad("a")), _run(_ok("a"))])
        self.assertEqual(_by_id(report, "pkg.T.a").classification, FLAKY)

    def test_fail_then_pass_then_fail_is_flaky(self):
        report = analyze_runs([_run(_ok("a")), _run(_bad("a")), _run(_ok("a")), _run(_bad("a"))])
        self.assertEqual(_by_id(report, "pkg.T.a").classification, FLAKY)

    def test_order_matters_pass_to_fail_vs_fail_to_pass(self):
        regressed = analyze_runs([_run(_ok("a")), _run(_bad("a"))])
        recovered = analyze_runs([_run(_bad("a")), _run(_ok("a"))])
        self.assertEqual(_by_id(regressed, "pkg.T.a").classification, NEWLY_REGRESSED)
        self.assertEqual(_by_id(recovered, "pkg.T.a").classification, FLAKY)

    def test_test_absent_from_some_runs_uses_seen_runs(self):
        report = analyze_runs([_run(_ok("a")), _run(), _run(_bad("a"))])
        t = _by_id(report, "pkg.T.a")
        self.assertEqual(t.runs_seen, 2)
        self.assertEqual(t.classification, NEWLY_REGRESSED)
        self.assertEqual(report.run_count, 3)


class SkippedAndEmptyTests(unittest.TestCase):
    def test_skipped_runs_excluded_from_pass_rate(self):
        report = analyze_runs([_run(_ok("a")), _run(_skip("a")), _run(_ok("a"))])
        t = _by_id(report, "pkg.T.a")
        self.assertEqual(t.classification, STABLE_PASS)
        self.assertEqual(t.executed, 2)
        self.assertEqual(t.skipped, 1)
        self.assertEqual(t.pass_rate, 1.0)

    def test_skipped_only_test_is_not_classified(self):
        report = analyze_runs([_run(_skip("a")), _run(_skip("a"))])
        self.assertEqual(report.tests, ())
        self.assertEqual(report.skipped_only, ("pkg.T.a",))

    def test_skipped_run_does_not_break_transition(self):
        report = analyze_runs([_run(_ok("a")), _run(_skip("a")), _run(_bad("a"))])
        self.assertEqual(_by_id(report, "pkg.T.a").classification, NEWLY_REGRESSED)

    def test_empty_suite_contributes_nothing(self):
        self.assertEqual(parse_junit_xml("<testsuites><testsuite name='x'/></testsuites>"), ())
        report = analyze_runs(["<testsuites/>", "   "])
        self.assertEqual(report.run_count, 2)
        self.assertEqual(report.tests, ())
        self.assertEqual(report.skipped_only, ())

    def test_no_runs(self):
        report = analyze_runs([])
        self.assertEqual(report.run_count, 0)
        self.assertEqual(report.tests, ())

    def test_p95_nearest_rank(self):
        runs = [_run(_ok("a", str(v))) for v in range(1, 21)]
        t = _by_id(analyze_runs(runs), "pkg.T.a")
        self.assertEqual(t.duration_p95, 19.0)

    def test_p95_none_without_durations(self):
        report = analyze_runs(['<testsuites><testcase name="a" classname="pkg.T"/></testsuites>'])
        self.assertIsNone(_by_id(report, "pkg.T.a").duration_p95)


class DeterministicOutputTests(unittest.TestCase):
    def setUp(self):
        self.runs = [
            _run(_ok("steady"), _bad("broken"), _ok("wobbly"), _skip("never")),
            _run(_ok("steady"), _bad("broken"), _bad("wobbly")),
            _run(_ok("steady"), _bad("broken"), _ok("wobbly")),
        ]

    def test_json_is_sorted_and_stable(self):
        a = analyze_runs(self.runs).to_json()
        b = analyze_runs(list(self.runs)).to_json()
        self.assertEqual(a, b)
        data = json.loads(a)
        self.assertEqual(data["skipped_only"], ["pkg.T.never"])
        self.assertEqual(data["counts"][FLAKY], 1)
        self.assertEqual(data["counts"][STABLE_FAIL], 1)
        self.assertEqual(data["counts"][STABLE_PASS], 1)
        self.assertEqual(list(data), sorted(data))

    def test_markdown_ranked_by_flakiness_then_failures(self):
        md = analyze_runs(self.runs).to_markdown()
        rows = [line for line in md.splitlines() if line.startswith("| ") and "pkg.T." in line]
        order = [r.split("|")[2].strip() for r in rows]
        # wobbly (flakiness 1.0) ranks above broken (0.0, 3 failures)
        self.assertEqual(order, ["pkg.T.wobbly", "pkg.T.broken", "pkg.T.steady"])
        self.assertIn("Skipped in every run: pkg.T.never", md)

    def test_ranking_tiebreak_by_failure_count_then_identifier(self):
        report = analyze_runs([_run(_bad("z"), _bad("a")), _run(_bad("z"), _bad("a"))])
        self.assertEqual([t.identifier for t in report.ranked()], ["pkg.T.a", "pkg.T.z"])


if __name__ == "__main__":
    unittest.main()
