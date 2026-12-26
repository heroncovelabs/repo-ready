import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d25o6b_095 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    JUnitFlakinessError,
    analyze_runs,
    parse_junit_xml,
    render_json,
    render_markdown,
)


def _case(name: str, status: str, time: str = "0.1") -> str:
    body = {
        PASSED: "",
        FAILED: "<failure message='boom'/>",
        SKIPPED: "<skipped/>",
        "error": "<error/>",
    }[status]
    return f'<testcase classname="pkg.T" name="{name}" time="{time}">{body}</testcase>'


def _run(*cases: str) -> str:
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        f'<testsuites><testsuite name="s">{"".join(cases)}</testsuite></testsuites>'
    )


def _by_id(report):
    return {test.identifier: test for test in report.tests}


class ParseTests(unittest.TestCase):
    def test_parses_statuses_and_durations(self) -> None:
        attempts = parse_junit_xml(
            _run(
                _case("a", PASSED, "1.5"),
                _case("b", FAILED),
                _case("c", "error"),
                _case("d", SKIPPED),
            )
        )
        self.assertEqual(
            [(a.identifier, a.status) for a in attempts],
            [
                ("pkg.T.a", PASSED),
                ("pkg.T.b", FAILED),
                ("pkg.T.c", FAILED),
                ("pkg.T.d", SKIPPED),
            ],
        )
        self.assertEqual(attempts[0].duration, 1.5)

    def test_bare_testsuite_root_and_bytes(self) -> None:
        doc = b'<testsuite><testcase name="only"/></testsuite>'
        attempts = parse_junit_xml(doc)
        self.assertEqual([(a.identifier, a.duration) for a in attempts], [("only", 0.0)])

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), [])
        self.assertEqual(parse_junit_xml('<testsuite name="s" tests="0"/>'), [])
        report = analyze_runs(["<testsuites/>", '<testsuite tests="0"/>'])
        self.assertEqual(report.run_count, 2)
        self.assertEqual(report.tests, ())
        self.assertIn("No executed tests.", render_markdown(report))

    def test_rejects_entity_payloads(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE t [<!ENTITY x "boom">]>'
            "<testsuites>&x;</testsuites>",
            '<!DOCTYPE testsuites SYSTEM "file:///etc/passwd"><testsuites/>',
            b'<!doctype testsuites [<!ENTITY a "aaaa">]><testsuites/>',
            '<testsuites><!ENTITY x "y"></testsuites>',
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaisesRegex(JUnitFlakinessError, "DOCTYPE/ENTITY"):
                    parse_junit_xml(payload)

    def test_rejects_entity_payload_inside_a_run(self) -> None:
        bad = '<!DOCTYPE x [<!ENTITY e "e">]><testsuites/>'
        with self.assertRaises(JUnitFlakinessError):
            analyze_runs([_run(_case("a", PASSED)), bad])

    def test_rejects_malformed_documents(self) -> None:
        for doc in ["<testsuites>", "<report/>", b"\xff\xfe<testsuites/>"]:
            with self.subTest(doc=doc):
                with self.assertRaises(JUnitFlakinessError):
                    parse_junit_xml(doc)
        with self.assertRaises(JUnitFlakinessError):
            parse_junit_xml(_run(_case("a", PASSED, "fast")))


class ClassifyTests(unittest.TestCase):
    def test_multi_run_transitions(self) -> None:
        runs = [
            _run(_case("stable", PASSED), _case("broken", FAILED),
                 _case("regress", PASSED), _case("flaky", PASSED)),
            _run(_case("stable", PASSED), _case("broken", FAILED),
                 _case("regress", PASSED), _case("flaky", FAILED)),
            _run(_case("stable", PASSED), _case("broken", FAILED),
                 _case("regress", FAILED), _case("flaky", PASSED)),
        ]
        tests = _by_id(analyze_runs(runs))
        self.assertEqual(tests["pkg.T.stable"].classification, STABLE_PASS)
        self.assertEqual(tests["pkg.T.broken"].classification, STABLE_FAIL)
        self.assertEqual(tests["pkg.T.regress"].classification, NEWLY_REGRESSED)
        self.assertEqual(tests["pkg.T.flaky"].classification, FLAKY)
        self.assertEqual(tests["pkg.T.regress"].pass_rate, Fraction(2, 3))
        self.assertEqual(tests["pkg.T.flaky"].flip_rate, Fraction(1))
        self.assertEqual(tests["pkg.T.broken"].pass_rate, Fraction(0))

    def test_fixed_test_is_flaky_not_regressed(self) -> None:
        runs = [_run(_case("a", FAILED)), _run(_case("a", PASSED))]
        self.assertEqual(analyze_runs(runs).tests[0].classification, FLAKY)

    def test_skipped_runs_are_excluded(self) -> None:
        runs = [
            _run(_case("a", PASSED), _case("never", SKIPPED)),
            _run(_case("a", SKIPPED), _case("never", SKIPPED)),
            _run(_case("a", FAILED)),
        ]
        report = analyze_runs(runs)
        test = _by_id(report)["pkg.T.a"]
        self.assertEqual(test.outcomes, (PASSED, SKIPPED, FAILED))
        self.assertEqual((test.passed, test.failed, test.skipped), (1, 1, 1))
        self.assertEqual(test.pass_rate, Fraction(1, 2))
        self.assertEqual(test.classification, NEWLY_REGRESSED)
        self.assertEqual(report.skipped_only, ("pkg.T.never",))

    def test_missing_from_a_run_counts_as_skipped(self) -> None:
        runs = [_run(), _run(_case("late", PASSED))]
        test = analyze_runs(runs).tests[0]
        self.assertEqual(test.outcomes, (SKIPPED, PASSED))
        self.assertEqual(test.classification, STABLE_PASS)

    def test_retry_within_run_counts_as_failure(self) -> None:
        runs = [_run(_case("a", FAILED), _case("a", PASSED)), _run(_case("a", PASSED))]
        test = analyze_runs(runs).tests[0]
        self.assertEqual(test.outcomes, (FAILED, PASSED))

    def test_duration_p95_nearest_rank(self) -> None:
        runs = [_run(_case("a", PASSED, str(t))) for t in range(1, 21)]
        runs.append(_run(_case("a", SKIPPED, "999")))
        self.assertEqual(analyze_runs(runs).tests[0].duration_p95, 19.0)
        self.assertEqual(
            analyze_runs([_run(_case("b", PASSED, "2.5"))]).tests[0].duration_p95, 2.5
        )

    def test_ranking_by_flakiness_then_failures(self) -> None:
        runs = [
            _run(_case("z_flaky", PASSED), _case("a_flaky", PASSED),
                 _case("fail", FAILED), _case("ok", PASSED), _case("half", PASSED)),
            _run(_case("z_flaky", FAILED), _case("a_flaky", FAILED),
                 _case("fail", FAILED), _case("ok", PASSED), _case("half", PASSED)),
            _run(_case("z_flaky", PASSED), _case("a_flaky", PASSED),
                 _case("fail", FAILED), _case("ok", PASSED), _case("half", FAILED)),
        ]
        order = [test.identifier for test in analyze_runs(runs).tests]
        self.assertEqual(
            order,
            ["pkg.T.a_flaky", "pkg.T.z_flaky", "pkg.T.half", "pkg.T.fail", "pkg.T.ok"],
        )


class RenderTests(unittest.TestCase):
    RUNS = [
        _run(_case("b", PASSED, "0.2"), _case("a|pipe", FAILED, "1.0")),
        _run(_case("a|pipe", PASSED, "0.5"), _case("b", PASSED, "0.4")),
    ]

    def test_json_is_deterministic_and_sorted(self) -> None:
        first = render_json(analyze_runs(self.RUNS))
        second = render_json(analyze_runs(self.RUNS))
        self.assertEqual(first, second)
        data = json.loads(first)
        self.assertEqual(first, json.dumps(data, indent=2, sort_keys=True) + "\n")
        self.assertEqual([t["id"] for t in data["tests"]], ["pkg.T.a|pipe", "pkg.T.b"])
        top = data["tests"][0]
        self.assertEqual(top["rank"], 1)
        self.assertEqual(top["classification"], FLAKY)
        self.assertEqual(top["pass_rate"], 0.5)
        self.assertEqual(top["duration_p95_s"], 1.0)

    def test_markdown_table(self) -> None:
        markdown = render_markdown(analyze_runs(self.RUNS))
        lines = markdown.splitlines()
        self.assertEqual(lines[0], "# Flaky test triage (2 runs)")
        self.assertIn("| Rank | Test | Classification |", markdown)
        self.assertEqual(
            lines[4],
            "| 1 | `pkg.T.a\\|pipe` | flaky | 50.00% | 1 | 1 | 0 | 1.00 | 1.000 |",
        )
        self.assertTrue(lines[5].startswith("| 2 | `pkg.T.b` | stable_pass |"))


if __name__ == "__main__":
    unittest.main()
