import json
import unittest

from repo_ready.junit_flakiness_d27o9b_195 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    JunitXmlError,
    TestReport,
    TestRun,
    classify_runs,
    duration_p95,
    parse_junit_xml,
    to_json,
    to_markdown,
)


def _case(name: str, outcome: str, time: float = 0.1) -> str:
    body = {PASSED: "", FAILED: "<failure message='boom'/>", SKIPPED: "<skipped/>"}
    return f'<testcase classname="pkg.T" name="{name}" time="{time}">{body[outcome]}</testcase>'


def _report(*cases: str) -> str:
    return f'<testsuites><testsuite name="s">{"".join(cases)}</testsuite></testsuites>'


def _runs(**histories: str) -> list[dict[str, TestRun]]:
    """Build runs from per-test outcome strings, e.g. ``a="PPF"``."""
    codes = {"P": PASSED, "F": FAILED, "S": SKIPPED}
    length = max(len(h) for h in histories.values())
    return [
        parse_junit_xml(
            _report(
                *(_case(name, codes[h[i]]) for name, h in histories.items() if i < len(h))
            )
        )
        for i in range(length)
    ]


class ParseTest(unittest.TestCase):
    def test_parses_outcomes_and_durations(self) -> None:
        xml = _report(
            _case("ok", PASSED, 1.5),
            _case("bad", FAILED),
            '<testcase classname="pkg.T" name="err"><error/></testcase>',
            _case("skip", SKIPPED),
        )
        results = parse_junit_xml(xml)
        self.assertEqual(results["pkg.T::ok"], TestRun(PASSED, 1.5))
        self.assertEqual(results["pkg.T::bad"].outcome, FAILED)
        self.assertEqual(results["pkg.T::err"], TestRun(FAILED, 0.0))
        self.assertEqual(results["pkg.T::skip"].outcome, SKIPPED)

    def test_single_testsuite_root_and_missing_classname(self) -> None:
        results = parse_junit_xml('<testsuite><testcase name="solo"/></testsuite>')
        self.assertEqual(results, {"solo": TestRun(PASSED, 0.0)})

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), {})
        self.assertEqual(parse_junit_xml('<testsuites><testsuite name="e"/></testsuites>'), {})

    def test_rejects_entity_payload(self) -> None:
        xml = (
            '<?xml version="1.0"?>\n'
            '<!DOCTYPE lolz [<!ENTITY lol "lol">]>\n'
            "<testsuites><testsuite><testcase name='&lol;'/></testsuite></testsuites>"
        )
        with self.assertRaisesRegex(JunitXmlError, "DOCTYPE/ENTITY"):
            parse_junit_xml(xml)

    def test_rejects_doctype_and_entity_any_case(self) -> None:
        for xml in (
            '<!doctype testsuites SYSTEM "file:///etc/passwd"><testsuites/>',
            '<testsuites><!ENTITY x "y"></testsuites>',
        ):
            with self.subTest(xml=xml), self.assertRaises(JunitXmlError):
                parse_junit_xml(xml)

    def test_rejects_malformed_documents(self) -> None:
        for xml in (
            "<testsuites>",
            "<html/>",
            '<testsuite><testcase classname="c"/></testsuite>',
            '<testsuite><testcase name="t" time="abc"/></testsuite>',
            '<testsuite><testcase name="t" time="-1"/></testsuite>',
            '<testsuite><testcase name="t"/><testcase name="t"/></testsuite>',
        ):
            with self.subTest(xml=xml), self.assertRaises(JunitXmlError):
                parse_junit_xml(xml)


class ClassifyTest(unittest.TestCase):
    def _by_id(self, runs: list[dict[str, TestRun]]) -> dict[str, TestReport]:
        return {r.test_id: r for r in classify_runs(runs).reports}

    def test_multi_run_transitions(self) -> None:
        reports = self._by_id(
            _runs(green="PPPP", red="FFFF", broke="PPFF", fixed="FFPP", flip="PFPF")
        )
        self.assertEqual(reports["pkg.T::green"].status, STABLE_PASS)
        self.assertEqual(reports["pkg.T::red"].status, STABLE_FAIL)
        self.assertEqual(reports["pkg.T::broke"].status, NEWLY_REGRESSED)
        self.assertEqual(reports["pkg.T::fixed"].status, FLAKY)
        self.assertEqual(reports["pkg.T::flip"].status, FLAKY)
        self.assertEqual(reports["pkg.T::flip"].flip_rate, 1.0)
        self.assertEqual(reports["pkg.T::broke"].pass_rate, 0.5)
        self.assertAlmostEqual(reports["pkg.T::fixed"].flip_rate, 1 / 3)

    def test_regression_then_recovery_is_flaky(self) -> None:
        reports = self._by_id(_runs(t="PFP"))
        self.assertEqual(reports["pkg.T::t"].status, FLAKY)

    def test_skipped_runs_are_not_executions(self) -> None:
        reports = self._by_id(_runs(t="PSPSF", gone="SSS"))
        report = reports["pkg.T::t"]
        self.assertEqual(report.status, NEWLY_REGRESSED)
        self.assertEqual((report.passed, report.failed, report.skipped), (2, 1, 2))
        self.assertEqual(report.pass_rate, 2 / 3)
        self.assertEqual(report.flip_rate, 0.5)
        summary = classify_runs(_runs(t="PSPSF", gone="SSS"))
        self.assertEqual(summary.skipped_only, ("pkg.T::gone",))

    def test_empty_runs(self) -> None:
        summary = classify_runs([parse_junit_xml("<testsuites/>")])
        self.assertEqual(summary.reports, ())
        self.assertEqual(classify_runs([]).reports, ())

    def test_duration_p95_nearest_rank(self) -> None:
        self.assertEqual(duration_p95([]), 0.0)
        self.assertEqual(duration_p95([3.0]), 3.0)
        self.assertEqual(duration_p95([float(i) for i in range(1, 21)]), 19.0)
        self.assertEqual(duration_p95([float(i) for i in range(21, 0, -1)]), 20.0)
        runs = [
            parse_junit_xml(_report(_case("t", outcome, time)))
            for outcome, time in ((PASSED, 1.0), (SKIPPED, 99.0), (FAILED, 2.0))
        ]
        self.assertEqual(classify_runs(runs).reports[0].duration_p95, 2.0)

    def test_ranking_by_flakiness_then_failures(self) -> None:
        summary = classify_runs(
            _runs(a_green="PPPP", b_red="FFFF", c_broke="PPPF", d_flip="PFPF", e_some="PFFP")
        )
        self.assertEqual(
            [r.test_id for r in summary.reports],
            ["pkg.T::d_flip", "pkg.T::e_some", "pkg.T::c_broke", "pkg.T::b_red", "pkg.T::a_green"],
        )


class RenderTest(unittest.TestCase):
    def setUp(self) -> None:
        self.summary = classify_runs(_runs(stable="PPP", flip="PFP", gone="SSS"))

    def test_json_is_deterministic_and_sorted(self) -> None:
        text = to_json(self.summary)
        self.assertEqual(text, to_json(classify_runs(_runs(gone="SSS", flip="PFP", stable="PPP"))))
        payload = json.loads(text)
        self.assertEqual(list(payload), ["skipped_only", "tests"])
        self.assertEqual(payload["skipped_only"], ["pkg.T::gone"])
        first = payload["tests"][0]
        self.assertEqual(list(first), sorted(first))
        self.assertEqual(first["test_id"], "pkg.T::flip")
        self.assertEqual(first["status"], FLAKY)

    def test_markdown_table(self) -> None:
        lines = to_markdown(self.summary).splitlines()
        self.assertTrue(lines[0].startswith("| Rank | Test | Status |"))
        self.assertEqual(
            lines[2], "| 1 | pkg.T::flip | flaky | 2/3 (66.67%) | 100.00% | 1 | 0 | 0.100 |"
        )
        self.assertEqual(lines[3].split(" | ")[1:3], ["pkg.T::stable", "stable_pass"])
        self.assertEqual(lines[-1], "Skipped in every run: `pkg.T::gone`")

    def test_markdown_escapes_pipes(self) -> None:
        runs = [parse_junit_xml('<testsuite><testcase name="a|b"/></testsuite>')]
        self.assertIn("a\\|b", to_markdown(classify_runs(runs)))


if __name__ == "__main__":
    unittest.main()
