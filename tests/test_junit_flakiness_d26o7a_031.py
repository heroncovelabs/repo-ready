import json
import unittest

from repo_ready.junit_flakiness_d26o7a_031 import (
    FLAKY,
    NEWLY_REGRESSED,
    STABLE_FAIL,
    STABLE_PASS,
    analyze_runs,
    report_to_json,
    report_to_markdown,
)


def suite(*cases: str) -> str:
    return "<testsuite>" + "".join(cases) + "</testsuite>"


def ok(name: str, time: str = "0.1") -> str:
    return f'<testcase classname="m" name="{name}" time="{time}"/>'


def bad(name: str, time: str = "0.1") -> str:
    return f'<testcase classname="m" name="{name}" time="{time}"><failure/></testcase>'


def skip(name: str) -> str:
    return f'<testcase classname="m" name="{name}"><skipped/></testcase>'


def by_id(report, identifier):
    return next(t for t in report.tests if t.identifier == identifier)


class TestClassification(unittest.TestCase):
    def setUp(self) -> None:
        self.runs = [
            suite(ok("always"), bad("broken"), ok("flip"), ok("reg"), bad("flap")),
            suite(ok("always"), bad("broken"), bad("flip"), bad("reg"), ok("flap")),
            suite(ok("always"), bad("broken"), ok("flip"), bad("reg"), bad("flap")),
        ]
        self.report = analyze_runs(self.runs)

    def test_run_count_and_classifications(self) -> None:
        self.assertEqual(self.report.run_count, 3)
        self.assertEqual(by_id(self.report, "m.always").classification, STABLE_PASS)
        self.assertEqual(by_id(self.report, "m.broken").classification, STABLE_FAIL)
        self.assertEqual(by_id(self.report, "m.flip").classification, FLAKY)
        self.assertEqual(by_id(self.report, "m.flap").classification, FLAKY)
        self.assertEqual(by_id(self.report, "m.reg").classification, NEWLY_REGRESSED)

    def test_exact_counts_rates_and_flips(self) -> None:
        flip = by_id(self.report, "m.flip")
        self.assertEqual(
            (flip.runs_executed, flip.passed, flip.failed, flip.flips),
            (3, 2, 1, 2),
        )
        self.assertAlmostEqual(flip.pass_rate, 2 / 3)
        reg = by_id(self.report, "m.reg")
        self.assertEqual((reg.passed, reg.failed, reg.flips), (1, 2, 1))

    def test_ranking_by_flips_then_failures(self) -> None:
        order = [t.identifier for t in self.report.tests]
        self.assertEqual(order, ["m.flap", "m.flip", "m.reg", "m.broken", "m.always"])

    def test_newly_regressed_requires_prior_passes(self) -> None:
        report = analyze_runs([suite(bad("x")), suite(ok("x"))])
        self.assertEqual(by_id(report, "m.x").classification, FLAKY)
        report = analyze_runs([suite(ok("x")), suite(bad("x"))])
        self.assertEqual(by_id(report, "m.x").classification, NEWLY_REGRESSED)


class TestSkippedAndEmpty(unittest.TestCase):
    def test_skipped_runs_are_ignored_for_classification(self) -> None:
        report = analyze_runs([suite(ok("t")), suite(skip("t")), suite(ok("t"))])
        test = by_id(report, "m.t")
        self.assertEqual(test.classification, STABLE_PASS)
        self.assertEqual((test.runs_executed, test.skipped, test.pass_rate), (2, 1, 1.0))

    def test_only_skipped_is_unexecuted(self) -> None:
        report = analyze_runs([suite(skip("b"), ok("a")), suite(skip("b"))])
        self.assertEqual(report.unexecuted, ("m.b",))
        self.assertEqual([t.identifier for t in report.tests], ["m.a"])

    def test_empty_suites(self) -> None:
        report = analyze_runs(["<testsuites/>", "", "  "])
        self.assertEqual(report.run_count, 3)
        self.assertEqual(report.tests, ())
        self.assertEqual(report.unexecuted, ())

    def test_invalid_inputs_raise(self) -> None:
        with self.assertRaises(ValueError):
            analyze_runs([])
        with self.assertRaises(TypeError):
            analyze_runs("<testsuite/>")
        with self.assertRaises(TypeError):
            analyze_runs([b"<testsuite/>"])
        with self.assertRaises(ValueError):
            analyze_runs([suite(ok("a", time="-1"))])
        with self.assertRaises(ValueError):
            analyze_runs([suite(ok("a", time="nan"))])


class TestDurationsAndSecurity(unittest.TestCase):
    def test_duration_p95_nearest_rank(self) -> None:
        runs = [suite(ok("t", time=str(v))) for v in range(1, 21)]
        test = by_id(analyze_runs(runs), "m.t")
        self.assertEqual(test.duration_p95, 19.0)

    def test_duration_p95_none_without_times(self) -> None:
        report = analyze_runs(['<testsuite><testcase classname="m" name="t"/></testsuite>'])
        self.assertIsNone(by_id(report, "m.t").duration_p95)

    def test_entities_are_rejected(self) -> None:
        payload = (
            '<!DOCTYPE t [<!ENTITY e "x">]><testsuite><testcase name="&e;"/></testsuite>'
        )
        with self.assertRaisesRegex(ValueError, "DOCTYPE"):
            analyze_runs([suite(ok("a")), payload])

    def test_undeclared_entity_reference_is_rejected(self) -> None:
        payload = '<testsuite><testcase classname="m" name="&e;"/></testsuite>'
        with self.assertRaises(ValueError):
            analyze_runs([payload])


class TestRendering(unittest.TestCase):
    def test_json_is_sorted_and_deterministic(self) -> None:
        runs = [suite(ok("a")), suite(bad("a"))]
        text = report_to_json(analyze_runs(runs))
        self.assertEqual(text, report_to_json(analyze_runs(runs)))
        data = json.loads(text)
        self.assertEqual(data["run_count"], 2)
        self.assertEqual(data["tests"][0]["classification"], NEWLY_REGRESSED)
        self.assertEqual(data["tests"][0]["pass_rate"], 0.5)
        self.assertEqual(data["tests"][0]["duration_p95"], 0.1)
        self.assertEqual(list(data["tests"][0]), sorted(data["tests"][0]))

    def test_markdown_table_rows(self) -> None:
        text = report_to_markdown(analyze_runs([suite(ok("a")), suite(bad("a"))]))
        self.assertIn("| 1 | m.a | newly_regressed | 50.00% | 1 | 1 | 0.100 |", text)


if __name__ == "__main__":
    unittest.main()
