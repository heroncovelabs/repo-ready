import json
import unittest
from fractions import Fraction

from repo_ready import junit_flakiness_d25o2_082 as jf


def _report(*cases: str) -> str:
    return "<testsuites><testsuite name='s'>" + "".join(cases) + "</testsuite></testsuites>"


def _case(name: str, body: str = "", time: str = "1.0") -> str:
    return f"<testcase classname='pkg.Mod' name='{name}' time='{time}'>{body}</testcase>"


PASS = ""
FAIL = "<failure message='boom'/>"
ERROR = "<error message='crash'/>"
SKIP = "<skipped/>"


def _run(**outcomes: str) -> list:
    return jf.parse_junit_xml(_report(*(_case(name, body) for name, body in outcomes.items())))


class ParseTests(unittest.TestCase):
    def test_parses_outcomes_and_durations(self) -> None:
        results = jf.parse_junit_xml(
            _report(
                _case("a", PASS, "0.5"),
                _case("b", FAIL),
                _case("c", ERROR),
                _case("d", SKIP),
            )
        )
        self.assertEqual(
            [(r.test_id, r.outcome, r.duration) for r in results],
            [
                ("pkg.Mod::a", jf.PASSED, 0.5),
                ("pkg.Mod::b", jf.FAILED, 1.0),
                ("pkg.Mod::c", jf.FAILED, 1.0),
                ("pkg.Mod::d", jf.SKIPPED, 1.0),
            ],
        )

    def test_accepts_single_testsuite_root_and_bytes(self) -> None:
        results = jf.parse_junit_xml(b"<testsuite><testcase name='t'/></testsuite>")
        self.assertEqual(results, [jf.TestOutcome("t", jf.PASSED, 0.0)])

    def test_duplicate_test_id_keeps_failure_and_sums_time(self) -> None:
        results = jf.parse_junit_xml(_report(_case("a", PASS), _case("a", FAIL)))
        self.assertEqual(results, [jf.TestOutcome("pkg.Mod::a", jf.FAILED, 2.0)])

    def test_empty_suites(self) -> None:
        self.assertEqual(jf.parse_junit_xml("<testsuites/>"), [])
        self.assertEqual(jf.parse_junit_xml(_report()), [])

    def test_rejects_entity_payloads(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE t [<!ENTITY x "y">]><testsuites>&x;</testsuites>',
            "<!doctype testsuites><testsuites/>",
            "<testsuites><!-- <!ENTITY x 'y'> --></testsuites>",
            b'<!DOCTYPE t SYSTEM "file:///etc/passwd"><testsuites/>',
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaisesRegex(ValueError, "DOCTYPE or ENTITY"):
                    jf.parse_junit_xml(payload)

    def test_rejects_malformed_input(self) -> None:
        for payload in ("<testsuites>", "<report/>", _report(_case("a", time="soon"))):
            with self.subTest(payload=payload):
                with self.assertRaises(ValueError):
                    jf.parse_junit_xml(payload)
        with self.assertRaises(ValueError):
            jf.parse_junit_xml(b"\xff\xfe<testsuites/>")


class ClassifyTests(unittest.TestCase):
    def test_multi_run_transitions(self) -> None:
        runs = [
            _run(steady=PASS, broken=FAIL, regressed=PASS, flaky=PASS, recovered=FAIL),
            _run(steady=PASS, broken=FAIL, regressed=PASS, flaky=FAIL, recovered=PASS),
            _run(steady=PASS, broken=ERROR, regressed=FAIL, flaky=PASS, recovered=PASS),
        ]
        reports = {r.test_id.split("::")[1]: r for r in jf.classify_runs(runs)}
        self.assertEqual(reports["steady"].classification, jf.STABLE_PASS)
        self.assertEqual(reports["broken"].classification, jf.STABLE_FAIL)
        self.assertEqual(reports["regressed"].classification, jf.NEWLY_REGRESSED)
        self.assertEqual(reports["flaky"].classification, jf.FLAKY)
        self.assertEqual(reports["recovered"].classification, jf.FLAKY)
        self.assertEqual(reports["flaky"].pass_rate, Fraction(2, 3))
        self.assertEqual(reports["flaky"].flips, 2)
        self.assertEqual(reports["broken"].pass_rate, Fraction(0))

    def test_regression_then_recovery_is_flaky(self) -> None:
        runs = [_run(t=PASS), _run(t=FAIL), _run(t=PASS), _run(t=FAIL)]
        [report] = jf.classify_runs(runs)
        self.assertEqual(report.classification, jf.FLAKY)
        self.assertEqual(report.flips, 3)

    def test_skips_do_not_count_as_executions(self) -> None:
        runs = [_run(t=PASS, gone=SKIP), _run(t=SKIP, gone=SKIP), _run(t=FAIL)]
        [report] = jf.classify_runs(runs)
        self.assertEqual(report.test_id, "pkg.Mod::t")
        self.assertEqual(report.classification, jf.NEWLY_REGRESSED)
        self.assertEqual((report.passes, report.failures, report.skips), (1, 1, 1))
        self.assertEqual(report.pass_rate, Fraction(1, 2))

    def test_empty_runs(self) -> None:
        self.assertEqual(jf.classify_runs([]), [])
        self.assertEqual(jf.classify_runs([[], []]), [])

    def test_duration_p95_nearest_rank(self) -> None:
        runs = [
            jf.parse_junit_xml(_report(_case("t", time=str(seconds))))
            for seconds in range(1, 21)
        ]
        [report] = jf.classify_runs(runs)
        self.assertEqual(report.duration_p95, 19.0)
        [single] = jf.classify_runs(runs[:1])
        self.assertEqual(single.duration_p95, 1.0)

    def test_ranking_by_flips_then_failures_then_id(self) -> None:
        runs = [
            _run(b=PASS, a=PASS, c=FAIL, d=PASS),
            _run(b=FAIL, a=FAIL, c=FAIL, d=PASS),
            _run(b=PASS, a=PASS, c=FAIL, d=PASS),
        ]
        order = [r.test_id.split("::")[1] for r in jf.classify_runs(runs)]
        self.assertEqual(order, ["a", "b", "c", "d"])


class RenderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.reports = jf.classify_runs(
            [_run(ok=PASS, flip=PASS), _run(ok=PASS, flip=FAIL), _run(ok=PASS, flip=PASS)]
        )

    def test_json_is_sorted_and_deterministic(self) -> None:
        rendered = jf.render_json(self.reports)
        self.assertEqual(rendered, jf.render_json(list(self.reports)))
        payload = json.loads(rendered)
        self.assertEqual(
            payload["summary"],
            {"flaky": 1, "newly_regressed": 0, "stable_fail": 0, "stable_pass": 1},
        )
        self.assertEqual(
            payload["tests"][0],
            {
                "classification": "flaky",
                "duration_p95": 1.0,
                "executions": 3,
                "failures": 1,
                "flips": 2,
                "pass_rate": "2/3",
                "passes": 2,
                "skips": 0,
                "test_id": "pkg.Mod::flip",
            },
        )
        self.assertEqual(rendered, json.dumps(payload, indent=2, sort_keys=True) + "\n")

    def test_markdown_table(self) -> None:
        self.assertEqual(
            jf.render_markdown(self.reports),
            "| Rank | Test | Classification | Pass rate | Failures | Flips | p95 (s) |\n"
            "| ---: | --- | --- | ---: | ---: | ---: | ---: |\n"
            "| 1 | `pkg.Mod::flip` | flaky | 2/3 | 1 | 2 | 1.000 |\n"
            "| 2 | `pkg.Mod::ok` | stable_pass | 3/3 | 0 | 0 | 1.000 |\n",
        )

    def test_markdown_escapes_pipes(self) -> None:
        reports = jf.classify_runs([jf.parse_junit_xml(_report(_case("a|b")))])
        self.assertIn("`pkg.Mod::a\\|b`", jf.render_markdown(reports))


if __name__ == "__main__":
    unittest.main()
