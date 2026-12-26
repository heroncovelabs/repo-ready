import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d26o7c_194 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    UnsafeXMLError,
    classify_runs,
    parse_junit_xml,
    render_json,
    render_markdown,
)


def junit(*cases: str) -> str:
    return '<testsuites><testsuite name="suite">' + "".join(cases) + "</testsuite></testsuites>"


def passed(name: str, time: str = "1.0") -> str:
    return f'<testcase classname="pkg" name="{name}" time="{time}"/>'


def failed(name: str, time: str = "1.0") -> str:
    return f'<testcase classname="pkg" name="{name}" time="{time}"><failure message="x"/></testcase>'


def errored(name: str) -> str:
    return f'<testcase classname="pkg" name="{name}" time="1.0"><error/></testcase>'


def skipped(name: str) -> str:
    return f'<testcase classname="pkg" name="{name}" time="0"><skipped/></testcase>'


class ParseTests(unittest.TestCase):
    def test_outcomes_and_ids(self) -> None:
        results = parse_junit_xml(
            junit('<testcase name="bare"/>', passed("a", "0.5"), failed("b"), errored("c"), skipped("d"))
        )
        self.assertEqual(results["pkg::a"].outcome, PASSED)
        self.assertEqual(results["pkg::a"].duration, 0.5)
        self.assertEqual(results["pkg::b"].outcome, FAILED)
        self.assertEqual(results["pkg::c"].outcome, FAILED)
        self.assertEqual(results["pkg::d"].outcome, SKIPPED)
        self.assertEqual(results["bare"].outcome, PASSED)

    def test_bare_testsuite_root_and_bytes(self) -> None:
        document = '<testsuite name="s"><testcase classname="k" name="t"/></testsuite>'
        self.assertEqual(list(parse_junit_xml(document.encode("utf-8"))), ["k::t"])

    def test_duplicate_case_keeps_worst_outcome(self) -> None:
        result = parse_junit_xml(junit(passed("a"), failed("a")))["pkg::a"]
        self.assertEqual(result.outcome, FAILED)
        self.assertEqual(result.duration, 2.0)

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), {})
        self.assertEqual(parse_junit_xml('<testsuites><testsuite name="s"/></testsuites>'), {})

    def test_rejects_entity_payloads(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE t [<!ENTITY x "boom">]><testsuites>&x;</testsuites>',
            '<!doctype testsuites SYSTEM "file:///etc/passwd"><testsuites/>',
            '<testsuites><!-- <!ENTITY sneaky "x"> --></testsuites>',
            b'<!DOCTYPE t [<!ENTITY a "aaaa"><!ENTITY b "&a;&a;">]><testsuites/>',
        ]
        for payload in payloads:
            with self.subTest(payload=payload), self.assertRaises(UnsafeXMLError):
                parse_junit_xml(payload)

    def test_rejects_invalid_documents(self) -> None:
        invalid = [
            "<testsuites>",
            "<report/>",
            '<testsuite><testcase classname="k"/></testsuite>',
            '<testsuite><testcase name="t" time="soon"/></testsuite>',
            '<testsuite><testcase name="t" time="-1"/></testsuite>',
            "<testsuites/>".encode("utf-16"),
        ]
        for document in invalid:
            with self.subTest(document=document), self.assertRaises(ValueError):
                parse_junit_xml(document)


class ClassifyTests(unittest.TestCase):
    def test_multi_run_transitions(self) -> None:
        runs = [
            junit(passed("steady"), failed("broken"), passed("regress"), passed("flip")),
            junit(passed("steady"), failed("broken"), passed("regress"), failed("flip")),
            junit(passed("steady"), failed("broken"), failed("regress"), passed("flip")),
            junit(passed("steady"), failed("broken"), failed("regress"), failed("flip")),
        ]
        report = classify_runs(runs)
        stats = {s.test_id: s for s in report.tests}

        self.assertEqual(stats["pkg::steady"].classification, STABLE_PASS)
        self.assertEqual(stats["pkg::broken"].classification, STABLE_FAIL)
        self.assertEqual(stats["pkg::regress"].classification, NEWLY_REGRESSED)
        self.assertEqual(stats["pkg::flip"].classification, FLAKY)

        self.assertEqual(stats["pkg::flip"].transitions, 3)
        self.assertEqual(stats["pkg::flip"].flakiness, Fraction(1))
        self.assertEqual(stats["pkg::regress"].transitions, 1)
        self.assertEqual(stats["pkg::regress"].pass_rate, Fraction(1, 2))
        self.assertEqual(stats["pkg::broken"].pass_rate, Fraction(0))
        self.assertEqual(
            [s.test_id for s in report.tests],
            ["pkg::flip", "pkg::regress", "pkg::broken", "pkg::steady"],
        )

    def test_recovered_failure_is_flaky(self) -> None:
        report = classify_runs([junit(failed("t")), junit(passed("t"))])
        self.assertEqual(report.tests[0].classification, FLAKY)

    def test_skipped_runs_are_ignored(self) -> None:
        runs = [
            junit(passed("t", "1"), skipped("never")),
            junit(skipped("t"), skipped("never")),
            junit(failed("t", "3"), skipped("never")),
        ]
        report = classify_runs(runs)
        (stats,) = report.tests
        self.assertEqual(stats.classification, NEWLY_REGRESSED)
        self.assertEqual((stats.passes, stats.failures, stats.skips), (1, 1, 1))
        self.assertEqual(stats.transitions, 1)
        self.assertEqual(stats.duration_p95, 3.0)
        self.assertEqual(report.skipped_only, ("pkg::never",))

    def test_missing_in_some_runs(self) -> None:
        report = classify_runs([junit(passed("old")), junit(passed("old"), failed("new"))])
        stats = {s.test_id: s for s in report.tests}
        self.assertEqual(stats["pkg::new"].classification, STABLE_FAIL)
        self.assertEqual(stats["pkg::old"].passes, 2)

    def test_duration_p95_nearest_rank(self) -> None:
        runs = [junit(passed("t", str(i))) for i in range(1, 21)]
        self.assertEqual(classify_runs(runs).tests[0].duration_p95, 19.0)
        runs = [junit(passed("t", t)) for t in ("0.2", "0.1", "0.3")]
        self.assertEqual(classify_runs(runs).tests[0].duration_p95, 0.3)

    def test_empty_runs(self) -> None:
        report = classify_runs([])
        self.assertEqual((report.run_count, report.tests, report.skipped_only), (0, (), ()))
        report = classify_runs(["<testsuites/>", '<testsuite name="empty"/>'])
        self.assertEqual((report.run_count, report.tests), (2, ()))

    def test_unsafe_run_fails_whole_classification(self) -> None:
        with self.assertRaises(UnsafeXMLError):
            classify_runs([junit(passed("t")), '<!DOCTYPE x [<!ENTITY e "1">]><testsuites/>'])


class RenderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.runs = [
            junit(passed("b|pipe"), passed("a"), failed("c")),
            junit(failed("b|pipe"), passed("a"), failed("c"), skipped("s")),
            junit(passed("b|pipe"), passed("a"), failed("c")),
        ]

    def test_json_is_deterministic_and_ranked(self) -> None:
        text = render_json(classify_runs(self.runs))
        self.assertEqual(text, render_json(classify_runs(list(self.runs))))
        payload = json.loads(text)
        self.assertEqual(payload["run_count"], 3)
        self.assertEqual(payload["skipped_only"], ["pkg::s"])
        self.assertEqual(
            [(t["rank"], t["test_id"]) for t in payload["tests"]],
            [(1, "pkg::b|pipe"), (2, "pkg::c"), (3, "pkg::a")],
        )
        first = payload["tests"][0]
        self.assertEqual(first["pass_rate"], "2/3")
        self.assertEqual(first["flakiness"], "1/1")
        self.assertEqual(first["classification"], FLAKY)
        self.assertEqual(text, json.dumps(payload, indent=2, sort_keys=True) + "\n")

    def test_markdown_table(self) -> None:
        text = render_markdown(classify_runs(self.runs))
        lines = text.splitlines()
        self.assertEqual(lines[0], "# Flaky test triage (3 runs)")
        self.assertEqual(
            lines[4], "| 1 | pkg::b\\|pipe | flaky | 2/3 (66.7%) | 1 | 0 | 1/1 | 1.000 |"
        )
        self.assertEqual(
            lines[5], "| 2 | pkg::c | stable_fail | 0/3 (0.0%) | 3 | 0 | 0/1 | 1.000 |"
        )
        self.assertEqual(
            lines[6], "| 3 | pkg::a | stable_pass | 3/3 (100.0%) | 0 | 0 | 0/1 | 1.000 |"
        )
        self.assertTrue(text.endswith("Skipped in every run:\n\n- pkg::s\n"))


if __name__ == "__main__":
    unittest.main()
