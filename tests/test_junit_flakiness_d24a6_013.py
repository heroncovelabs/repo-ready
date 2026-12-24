import json
import unittest
from fractions import Fraction

from repo_ready import junit_flakiness_d24a6_013 as jf


def _suite(*cases: str) -> str:
    return '<testsuites><testsuite name="s">' + "".join(cases) + "</testsuite></testsuites>"


def _passed(name: str, time: str = "0.1") -> str:
    return f'<testcase classname="pkg.mod" name="{name}" time="{time}"/>'


def _failed(name: str, time: str = "0.1") -> str:
    return f'<testcase classname="pkg.mod" name="{name}" time="{time}"><failure message="x"/></testcase>'


def _errored(name: str, time: str = "0.1") -> str:
    return f'<testcase classname="pkg.mod" name="{name}" time="{time}"><error message="x"/></testcase>'


def _skipped(name: str) -> str:
    return f'<testcase classname="pkg.mod" name="{name}" time="0"><skipped/></testcase>'


def _runs(*documents: str) -> list[jf.TestRun]:
    return [jf.parse_junit_xml(doc, f"run-{i}") for i, doc in enumerate(documents, start=1)]


def _by_id(report: jf.FlakinessReport) -> dict[str, jf.TestFlakiness]:
    return {t.test_id.split("::")[1]: t for t in report.tests}


class TestParsing(unittest.TestCase):
    def test_parses_outcomes_and_durations(self) -> None:
        run = jf.parse_junit_xml(
            _suite(_passed("a", "1.5"), _failed("b"), _errored("c"), _skipped("d")), "r1"
        )
        outcomes = {cid: case.outcome for cid, case in run.cases.items()}
        self.assertEqual(
            outcomes,
            {
                "pkg.mod::a": jf.PASSED,
                "pkg.mod::b": jf.FAILED,
                "pkg.mod::c": jf.FAILED,
                "pkg.mod::d": jf.SKIPPED,
            },
        )
        self.assertEqual(run.cases["pkg.mod::a"].duration, 1.5)

    def test_bare_testsuite_root_and_bytes_input(self) -> None:
        run = jf.parse_junit_xml(b'<testsuite><testcase name="solo"/></testsuite>', "r1")
        self.assertEqual(list(run.cases), ["solo"])

    def test_empty_suites(self) -> None:
        for doc in ("<testsuites/>", '<testsuites><testsuite name="s"/></testsuites>'):
            self.assertEqual(jf.parse_junit_xml(doc, "r1").cases, {})

    def test_duplicate_case_failure_wins(self) -> None:
        run = jf.parse_junit_xml(_suite(_passed("a"), _failed("a")), "r1")
        self.assertEqual(run.cases["pkg.mod::a"].outcome, jf.FAILED)

    def test_rejects_entity_payloads(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE lolz [<!ENTITY lol "lol">]>'
            "<testsuites><testsuite name='&lol;'/></testsuites>",
            '<!DOCTYPE foo SYSTEM "file:///etc/passwd"><testsuites/>',
            '<!doctype testsuites><testsuites/>',
            "<testsuites><!ENTITY x 'y'></testsuites>",
            '<!DOCTYPE a [<!ENTITY x "y">]><testsuites name="&x;"/>'.encode("utf-16-le"),
            '<!DOCTYPE a [<!ENTITY x "y">]><testsuites name="&x;"/>'.encode("utf-16"),
        ]
        for payload in payloads:
            with self.subTest(payload=payload), self.assertRaises(jf.JUnitParseError):
                jf.parse_junit_xml(payload, "r1")

    def test_rejects_malformed_xml_and_bad_input(self) -> None:
        bad = [
            "<testsuites><testcase name='a'>",
            "<report/>",
            "<testsuite><testcase/></testsuite>",
            "<testsuite><testcase name='a' time='slow'/></testsuite>",
        ]
        for doc in bad:
            with self.subTest(doc=doc), self.assertRaises(jf.JUnitParseError):
                jf.parse_junit_xml(doc, "r1")


class TestClassification(unittest.TestCase):
    def test_multi_run_transitions(self) -> None:
        report = jf.classify_runs(
            _runs(
                _suite(_passed("ok"), _failed("bad"), _passed("flip"), _passed("regress")),
                _suite(_passed("ok"), _failed("bad"), _failed("flip"), _passed("regress")),
                _suite(_passed("ok"), _errored("bad"), _passed("flip"), _failed("regress")),
                _suite(_passed("ok"), _failed("bad"), _failed("flip"), _failed("regress")),
            )
        )
        tests = _by_id(report)
        self.assertEqual(tests["ok"].classification, jf.STABLE_PASS)
        self.assertEqual(tests["bad"].classification, jf.STABLE_FAIL)
        self.assertEqual(tests["flip"].classification, jf.FLAKY)
        self.assertEqual(tests["regress"].classification, jf.NEWLY_REGRESSED)
        self.assertEqual(tests["flip"].transitions, 3)
        self.assertEqual(tests["regress"].transitions, 1)
        self.assertEqual(tests["flip"].pass_rate, Fraction(1, 2))
        self.assertEqual(tests["bad"].pass_rate, Fraction(0))
        self.assertEqual(report.run_ids, ("run-1", "run-2", "run-3", "run-4"))

    def test_recovered_test_is_flaky(self) -> None:
        report = jf.classify_runs(_runs(_suite(_failed("a")), _suite(_passed("a"))))
        self.assertEqual(report.tests[0].classification, jf.FLAKY)

    def test_skipped_and_missing_runs_are_ignored(self) -> None:
        report = jf.classify_runs(
            _runs(
                _suite(_passed("a"), _skipped("never")),
                _suite(_skipped("a"), _skipped("never")),
                _suite(_failed("a")),
            )
        )
        (test,) = report.tests
        self.assertEqual(test.classification, jf.NEWLY_REGRESSED)
        self.assertEqual(test.history, (jf.PASSED, jf.SKIPPED, jf.FAILED))
        self.assertEqual(test.skip_count, 1)
        self.assertEqual(test.executed_count, 2)
        self.assertEqual(test.pass_rate, Fraction(1, 2))
        self.assertEqual(report.skipped_only, ("pkg.mod::never",))

    def test_missing_result_recorded_in_history(self) -> None:
        report = jf.classify_runs(_runs(_suite(_passed("a")), _suite(), _suite(_passed("a"))))
        self.assertEqual(report.tests[0].history, (jf.PASSED, jf.MISSING, jf.PASSED))
        self.assertEqual(report.tests[0].classification, jf.STABLE_PASS)

    def test_exact_pass_rate(self) -> None:
        report = jf.classify_runs(
            _runs(_suite(_passed("a")), _suite(_failed("a")), _suite(_passed("a")))
        )
        self.assertEqual(report.tests[0].pass_rate, Fraction(2, 3))
        self.assertEqual(jf.report_to_dict(report)["tests"][0]["pass_rate"], 0.6667)

    def test_duration_p95_nearest_rank(self) -> None:
        docs = [_suite(_passed("a", str(t))) for t in range(1, 21)]
        report = jf.classify_runs(_runs(*docs))
        self.assertEqual(report.tests[0].duration_p95, 19.0)
        single = jf.classify_runs(_runs(_suite(_passed("a", "2.5"))))
        self.assertEqual(single.tests[0].duration_p95, 2.5)

    def test_skipped_durations_excluded_from_p95(self) -> None:
        report = jf.classify_runs(
            _runs(_suite(_passed("a", "3")), _suite(_skipped("a")), _suite(_passed("a", "1")))
        )
        self.assertEqual(report.tests[0].duration_p95, 3.0)

    def test_empty_inputs(self) -> None:
        for runs in ([], _runs("<testsuites/>", '<testsuite name="empty"/>')):
            report = jf.classify_runs(runs)
            self.assertEqual(report.tests, ())
            self.assertEqual(report.skipped_only, ())


class TestRendering(unittest.TestCase):
    def setUp(self) -> None:
        self.report = jf.classify_runs(
            _runs(
                _suite(_passed("ok"), _failed("bad"), _passed("flip"), _passed("reg")),
                _suite(_passed("ok"), _failed("bad"), _failed("flip"), _failed("reg")),
                _suite(_passed("ok"), _failed("bad"), _passed("flip"), _skipped("skip")),
            )
        )

    def test_ranked_by_flakiness_then_failures_then_id(self) -> None:
        order = [t.test_id.split("::")[1] for t in self.report.tests]
        self.assertEqual(order, ["flip", "reg", "bad", "ok"])

    def test_json_is_sorted_and_deterministic(self) -> None:
        text = jf.render_json(self.report)
        reordered = jf.classify_runs(
            [
                jf.TestRun(run.run_id, dict(reversed(list(run.cases.items()))))
                for run in _runs(
                    _suite(_passed("ok"), _failed("bad"), _passed("flip"), _passed("reg")),
                    _suite(_passed("ok"), _failed("bad"), _failed("flip"), _failed("reg")),
                    _suite(_passed("ok"), _failed("bad"), _passed("flip"), _skipped("skip")),
                )
            ]
        )
        self.assertEqual(text, jf.render_json(reordered))
        data = json.loads(text)
        self.assertEqual(text, json.dumps(data, indent=2, sort_keys=True) + "\n")
        self.assertEqual([t["rank"] for t in data["tests"]], [1, 2, 3, 4])
        self.assertEqual(data["skipped_only"], ["pkg.mod::skip"])
        self.assertEqual(data["tests"][1]["history"], ["passed", "failed", "missing"])

    def test_markdown_table(self) -> None:
        markdown = jf.render_markdown(self.report)
        self.assertIn(
            "| 1 | `pkg.mod::flip` | flaky | 66.67% (2/3) | 1 | 2 | 0.100 | P F P |", markdown
        )
        self.assertIn("| 2 | `pkg.mod::reg` | newly_regressed | 50.00% (1/2) | 1 | 1 |", markdown)
        self.assertIn("- `pkg.mod::skip`", markdown)
        self.assertEqual(markdown, jf.render_markdown(self.report))

    def test_markdown_empty_report(self) -> None:
        markdown = jf.render_markdown(jf.classify_runs([]))
        self.assertIn("No executed tests found.", markdown)

    def test_markdown_escapes_pipes(self) -> None:
        report = jf.classify_runs(
            _runs('<testsuite><testcase name="a|b"/></testsuite>')
        )
        self.assertIn("`a\\|b`", jf.render_markdown(report))


if __name__ == "__main__":
    unittest.main()
