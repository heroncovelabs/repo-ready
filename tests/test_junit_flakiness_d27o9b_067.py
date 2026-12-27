import json
import unittest
from decimal import Decimal
from fractions import Fraction

from repo_ready.junit_flakiness_d27o9b_067 import (
    FLAKY,
    NEWLY_REGRESSED,
    STABLE_FAIL,
    STABLE_PASS,
    classify_runs,
    parse_junit_run,
    to_json,
    to_markdown,
)


def _report(*cases: str) -> str:
    return "<testsuites><testsuite name='unit'>" + "".join(cases) + "</testsuite></testsuites>"


def _ok(name: str, time: str = "0.1") -> str:
    return f"<testcase classname='pkg' name='{name}' time='{time}'/>"


def _fail(name: str, time: str = "0.1") -> str:
    return f"<testcase classname='pkg' name='{name}' time='{time}'><failure/></testcase>"


def _error(name: str) -> str:
    return f"<testcase classname='pkg' name='{name}'><error/></testcase>"


def _skip(name: str) -> str:
    return f"<testcase classname='pkg' name='{name}'><skipped/></testcase>"


def _classify(*reports: str):
    runs = [parse_junit_run(xml, f"run-{i}") for i, xml in enumerate(reports, start=1)]
    return classify_runs(runs)


class ParseTests(unittest.TestCase):
    def test_parses_statuses_and_durations(self) -> None:
        run = parse_junit_run(
            _report(_ok("a", "1.5"), _fail("b"), _error("c"), _skip("d")), "r1"
        )
        statuses = {name: case.status for name, case in run.cases.items()}
        self.assertEqual(
            statuses,
            {"pkg.a": "passed", "pkg.b": "failed", "pkg.c": "failed", "pkg.d": "skipped"},
        )
        self.assertEqual(run.cases["pkg.a"].duration, Decimal("1.5"))
        self.assertIsNone(run.cases["pkg.c"].duration)

    def test_single_testsuite_root_and_namespaces(self) -> None:
        xml = "<testsuite xmlns='urn:x'><testcase name='t'/></testsuite>"
        self.assertEqual(list(parse_junit_run(xml, "r").cases), ["t"])

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_run("<testsuites/>", "r").cases, {})
        self.assertEqual(parse_junit_run("<testsuite tests='0'></testsuite>", "r").cases, {})
        report = _classify("<testsuites/>", "<testsuite/>")
        self.assertEqual(report.tests, ())
        self.assertEqual(json.loads(to_json(report))["tests"], [])

    def test_duplicate_case_in_run_keeps_worst_status(self) -> None:
        run = parse_junit_run(_report(_ok("a", "0.2"), _fail("a", "0.5")), "r")
        self.assertEqual(run.cases["pkg.a"].status, "failed")
        self.assertEqual(run.cases["pkg.a"].duration, Decimal("0.5"))

    def test_rejects_entity_payloads(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE lol [<!ENTITY lol "lol">]>'
            "<testsuites>&lol;</testsuites>",
            '<!DOCTYPE t SYSTEM "file:///etc/passwd"><testsuites/>',
            "<testsuites><!-- x --></testsuites><!entity x 'y'>",
            "<!-- leading comment --><!doctype testsuites><testsuites/>",
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaisesRegex(ValueError, "DOCTYPE or ENTITY"):
                    parse_junit_run(payload, "r")

    def test_rejects_malformed_and_unexpected_root(self) -> None:
        with self.assertRaisesRegex(ValueError, "malformed"):
            parse_junit_run("<testsuites>", "r")
        with self.assertRaisesRegex(ValueError, "malformed"):
            parse_junit_run("", "r")
        with self.assertRaisesRegex(ValueError, "root"):
            parse_junit_run("<html/>", "r")
        with self.assertRaises(TypeError):
            parse_junit_run(b"<testsuites/>", "r")  # type: ignore[arg-type]


class ClassifyTests(unittest.TestCase):
    def test_multi_run_transitions(self) -> None:
        report = _classify(
            _report(_ok("stable"), _fail("broken"), _ok("flaky"), _ok("regressed")),
            _report(_ok("stable"), _fail("broken"), _fail("flaky"), _ok("regressed")),
            _report(_ok("stable"), _fail("broken"), _ok("flaky"), _fail("regressed")),
            _report(_ok("stable"), _fail("broken"), _fail("flaky"), _fail("regressed")),
        )
        by_id = {test.identifier: test for test in report.tests}
        self.assertEqual(by_id["pkg.stable"].classification, STABLE_PASS)
        self.assertEqual(by_id["pkg.broken"].classification, STABLE_FAIL)
        self.assertEqual(by_id["pkg.flaky"].classification, FLAKY)
        self.assertEqual(by_id["pkg.regressed"].classification, NEWLY_REGRESSED)
        self.assertEqual(by_id["pkg.flaky"].flips, 3)
        self.assertEqual(by_id["pkg.regressed"].flips, 1)
        self.assertEqual(by_id["pkg.flaky"].pass_rate, Fraction(1, 2))
        self.assertEqual(by_id["pkg.broken"].pass_rate, Fraction(0))
        self.assertEqual(
            [test.identifier for test in report.tests],
            ["pkg.flaky", "pkg.regressed", "pkg.broken", "pkg.stable"],
        )

    def test_fail_then_recover_is_flaky_not_regressed(self) -> None:
        report = _classify(_report(_fail("t")), _report(_ok("t")))
        self.assertEqual(report.tests[0].classification, FLAKY)

    def test_pass_rate_is_exact(self) -> None:
        report = _classify(_report(_ok("t")), _report(_fail("t")), _report(_ok("t")))
        self.assertEqual(report.tests[0].pass_rate, Fraction(2, 3))
        payload = json.loads(to_json(report))["tests"][0]
        self.assertEqual(payload["pass_rate"], "2/3")
        self.assertEqual(payload["pass_rate_pct"], 66.67)

    def test_skipped_runs_are_ignored(self) -> None:
        report = _classify(
            _report(_ok("t"), _skip("never")),
            _report(_skip("t"), _skip("never")),
            _report(_fail("t")),
        )
        (test,) = report.tests
        self.assertEqual(test.classification, NEWLY_REGRESSED)
        self.assertEqual((test.passed, test.failed, test.skipped), (1, 1, 1))
        self.assertEqual(test.flips, 1)
        self.assertEqual(test.history, ("passed", "skipped", "failed"))
        self.assertEqual(report.skipped_only, ("pkg.never",))

    def test_duration_p95_nearest_rank(self) -> None:
        reports = [_report(_ok("t", str(i))) for i in range(1, 21)]
        reports.append(_report(_skip("t")))
        report = _classify(*reports)
        self.assertEqual(report.tests[0].duration_p95, Decimal("19"))
        no_time = _classify("<testsuite><testcase name='x'/></testsuite>")
        self.assertIsNone(no_time.tests[0].duration_p95)

    def test_ranking_ties_break_on_failures_then_name(self) -> None:
        report = _classify(
            _report(_ok("b"), _ok("a"), _fail("c"), _fail("d")),
            _report(_fail("b"), _fail("a"), _fail("c"), _ok("d")),
            _report(_fail("b"), _fail("a"), _fail("c"), _ok("d")),
        )
        self.assertEqual(
            [test.identifier for test in report.tests],
            ["pkg.a", "pkg.b", "pkg.d", "pkg.c"],
        )


class OutputTests(unittest.TestCase):
    def _report(self):
        return _classify(
            _report(_ok("z|pipe", "0.25"), _ok("flaky", "1"), _skip("gone")),
            _report(_ok("z|pipe", "0.5"), _fail("flaky", "2")),
        )

    def test_json_is_deterministic_and_sorted(self) -> None:
        first = to_json(self._report())
        self.assertEqual(first, to_json(self._report()))
        payload = json.loads(first)
        self.assertEqual(first, json.dumps(payload, indent=2, sort_keys=True) + "\n")
        self.assertEqual(payload["runs"], ["run-1", "run-2"])
        self.assertEqual(
            payload["summary"],
            {"flaky": 0, "newly_regressed": 1, "stable_fail": 0, "stable_pass": 1},
        )
        self.assertEqual(payload["skipped_only"], ["pkg.gone"])
        self.assertEqual([t["id"] for t in payload["tests"]], ["pkg.flaky", "pkg.z|pipe"])
        self.assertEqual(payload["tests"][0]["rank"], 1)
        self.assertEqual(payload["tests"][0]["classification"], NEWLY_REGRESSED)
        self.assertEqual(payload["tests"][1]["duration_p95_s"], "0.500")

    def test_markdown_table(self) -> None:
        markdown = to_markdown(self._report())
        lines = markdown.splitlines()
        self.assertTrue(lines[0].startswith("| Rank | Test | Classification |"))
        self.assertEqual(
            lines[2],
            "| 1 | pkg.flaky | newly_regressed | 1/2 (50.00%) | 1 | 1 | 0 | 2.000 |",
        )
        self.assertEqual(
            lines[3],
            "| 2 | pkg.z\\|pipe | stable_pass | 2/2 (100.00%) | 0 | 0 | 0 | 0.500 |",
        )
        self.assertIn("- pkg.gone", lines)
        self.assertEqual(markdown, to_markdown(self._report()))


if __name__ == "__main__":
    unittest.main()
