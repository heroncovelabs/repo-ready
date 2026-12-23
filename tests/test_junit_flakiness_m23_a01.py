import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_m23_a01 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    analyze_junit_runs,
    parse_junit_run,
    render_json,
    render_markdown,
)


def _case(name: str, status: str = PASSED, time: str = "1.0") -> str:
    body = {PASSED: "", FAILED: "<failure message='boom'/>", SKIPPED: "<skipped/>"}
    return f'<testcase classname="pkg.T" name="{name}" time="{time}">{body[status]}</testcase>'


def _run(*cases: str) -> str:
    return f'<testsuites><testsuite name="s">{"".join(cases)}</testsuite></testsuites>'


class ParseTests(unittest.TestCase):
    def test_parses_statuses_and_durations(self) -> None:
        xml = _run(
            _case("a"),
            _case("b", FAILED, "2.5"),
            '<testcase classname="pkg.T" name="c"><error/></testcase>',
            _case("d", SKIPPED),
        )
        outcomes = parse_junit_run(xml)
        self.assertEqual(
            [(o.test_id, o.status, o.duration) for o in outcomes],
            [
                ("pkg.T.a", PASSED, 1.0),
                ("pkg.T.b", FAILED, 2.5),
                ("pkg.T.c", FAILED, 0.0),
                ("pkg.T.d", SKIPPED, 1.0),
            ],
        )

    def test_bare_testsuite_root(self) -> None:
        outcomes = parse_junit_run(f'<testsuite name="s">{_case("a")}</testsuite>')
        self.assertEqual([o.test_id for o in outcomes], ["pkg.T.a"])

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_run("<testsuites/>"), ())
        self.assertEqual(parse_junit_run('<testsuite name="s" tests="0"></testsuite>'), ())
        report = analyze_junit_runs(["<testsuites/>", "<testsuites></testsuites>"])
        self.assertEqual(report.run_count, 2)
        self.assertEqual(report.verdicts, ())
        self.assertIn("_No executed tests._", render_markdown(report))
        self.assertEqual(json.loads(render_json(report))["tests"], [])

    def test_rejects_entity_payloads(self) -> None:
        billion_laughs = (
            '<?xml version="1.0"?>\n'
            '<!DOCTYPE lolz [<!ENTITY lol "lol"><!ENTITY lol2 "&lol;&lol;">]>\n'
            "<testsuites><testsuite name='&lol2;'/></testsuites>"
        )
        external = (
            '<!DOCTYPE x [<!ENTITY xxe SYSTEM "file:///etc/passwd">]>'
            "<testsuites>&xxe;</testsuites>"
        )
        for payload in (billion_laughs, external, "<testsuites><!ENTITY x 'y'></testsuites>"):
            with self.subTest(payload=payload[:20]):
                with self.assertRaisesRegex(ValueError, "DOCTYPE or ENTITY"):
                    parse_junit_run(payload)
        with self.assertRaises(ValueError):
            analyze_junit_runs([_run(_case("a")), external])

    def test_rejects_undefined_entity_and_malformed_xml(self) -> None:
        for payload in ("<testsuites>&xxe;</testsuites>", "<testsuites>", ""):
            with self.subTest(payload=payload):
                with self.assertRaisesRegex(ValueError, "malformed"):
                    parse_junit_run(payload)

    def test_rejects_unexpected_root_and_bad_time(self) -> None:
        with self.assertRaisesRegex(ValueError, "root"):
            parse_junit_run("<html/>")
        with self.assertRaisesRegex(ValueError, "time"):
            parse_junit_run(_run(_case("a", time="soon")))
        with self.assertRaisesRegex(ValueError, "time"):
            parse_junit_run(_run(_case("a", time="-1")))
        with self.assertRaises(TypeError):
            parse_junit_run(b"<testsuites/>")  # type: ignore[arg-type]


class ClassifyTests(unittest.TestCase):
    def _verdicts(self, runs: list[str]) -> dict:
        return {v.test_id: v for v in analyze_junit_runs(runs).verdicts}

    def test_multi_run_transitions(self) -> None:
        runs = [
            _run(_case("stable"), _case("broken", FAILED), _case("regress"), _case("flip", FAILED), _case("recover", FAILED)),
            _run(_case("stable"), _case("broken", FAILED), _case("regress"), _case("flip")),
            _run(_case("stable"), _case("broken", FAILED), _case("regress", FAILED), _case("flip", FAILED), _case("recover")),
            _run(_case("stable"), _case("broken", FAILED), _case("regress", FAILED), _case("flip"), _case("recover")),
        ]
        verdicts = self._verdicts(runs)
        expected = {
            "pkg.T.stable": (STABLE_PASS, Fraction(1), 0, "PPPP"),
            "pkg.T.broken": (STABLE_FAIL, Fraction(0), 0, "FFFF"),
            "pkg.T.regress": (NEWLY_REGRESSED, Fraction(1, 2), 1, "PPFF"),
            "pkg.T.flip": (FLAKY, Fraction(1, 2), 3, "FPFP"),
            "pkg.T.recover": (FLAKY, Fraction(2, 3), 1, "F-PP"),
        }
        self.assertEqual(
            {k: (v.classification, v.pass_rate, v.flips, v.history) for k, v in verdicts.items()},
            expected,
        )

    def test_pass_after_regression_is_flaky(self) -> None:
        runs = [_run(_case("a")), _run(_case("a", FAILED)), _run(_case("a"))]
        self.assertEqual(self._verdicts(runs)["pkg.T.a"].classification, FLAKY)

    def test_skipped_runs_are_ignored_for_classification(self) -> None:
        runs = [
            _run(_case("a"), _case("never", SKIPPED)),
            _run(_case("a", SKIPPED, "9"), _case("never", SKIPPED)),
            _run(_case("a", FAILED)),
        ]
        report = analyze_junit_runs(runs)
        (verdict,) = report.verdicts
        self.assertEqual(verdict.classification, NEWLY_REGRESSED)
        self.assertEqual((verdict.passed, verdict.failed, verdict.skipped), (1, 1, 1))
        self.assertEqual(verdict.pass_rate, Fraction(1, 2))
        self.assertEqual(verdict.duration_p95, 1.0)  # skipped duration excluded
        self.assertEqual(verdict.history, "PSF")
        self.assertEqual(report.skipped_only, ("pkg.T.never",))

    def test_duplicate_case_in_run_takes_worst_outcome(self) -> None:
        runs = [_run(_case("a"), _case("a", FAILED)), _run(_case("a"))]
        verdict = self._verdicts(runs)["pkg.T.a"]
        self.assertEqual(verdict.history, "FP")
        self.assertEqual(verdict.classification, FLAKY)

    def test_duration_p95_nearest_rank(self) -> None:
        runs = [_run(_case("a", time=str(t))) for t in range(1, 21)]
        self.assertEqual(self._verdicts(runs)["pkg.T.a"].duration_p95, 19.0)
        runs = [_run(_case("a", time="0.5")), _run(_case("a", time="3"))]
        self.assertEqual(self._verdicts(runs)["pkg.T.a"].duration_p95, 3.0)


class RenderTests(unittest.TestCase):
    RUNS = [
        _run(_case("z_ok"), _case("b_fail", FAILED), _case("flip"), _case("a_fail", FAILED)),
        _run(_case("z_ok"), _case("b_fail", FAILED), _case("flip", FAILED), _case("a_fail", FAILED)),
        _run(_case("z_ok"), _case("b_fail", FAILED), _case("flip"), _case("a_fail", SKIPPED)),
    ]

    def test_ranked_by_flips_then_failures_then_id(self) -> None:
        report = analyze_junit_runs(self.RUNS)
        self.assertEqual(
            [v.test_id for v in report.verdicts],
            ["pkg.T.flip", "pkg.T.b_fail", "pkg.T.a_fail", "pkg.T.z_ok"],
        )

    def test_json_is_deterministic_and_sorted(self) -> None:
        first = render_json(analyze_junit_runs(self.RUNS))
        second = render_json(analyze_junit_runs(list(self.RUNS)))
        self.assertEqual(first, second)
        payload = json.loads(first)
        self.assertEqual(list(payload), sorted(payload))
        top = payload["tests"][0]
        self.assertEqual(list(top), sorted(top))
        self.assertEqual(top["test_id"], "pkg.T.flip")
        self.assertEqual(top["pass_rate"], "2/3")
        self.assertEqual(top["classification"], FLAKY)
        self.assertEqual(payload["run_count"], 3)

    def test_markdown_table(self) -> None:
        markdown = render_markdown(analyze_junit_runs(self.RUNS))
        lines = markdown.splitlines()
        self.assertEqual(lines[0], "# Flaky test triage (3 runs)")
        self.assertTrue(lines[2].startswith("| Rank | Test | Classification"))
        self.assertEqual(
            lines[4],
            "| 1 | `pkg.T.flip` | flaky | 2/3 (66.67%) | 1 | 2 | 1.000 | `PFP` |",
        )
        self.assertIn("| 4 | `pkg.T.z_ok` | stable_pass | 1 (100.00%) | 0 | 0 |", markdown)

    def test_markdown_escapes_pipes(self) -> None:
        run = '<testsuite><testcase name="a|b"/></testsuite>'
        self.assertIn("`a\\|b`", render_markdown(analyze_junit_runs([run])))


if __name__ == "__main__":
    unittest.main()
