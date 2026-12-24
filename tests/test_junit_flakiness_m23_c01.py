import json
import unittest
from fractions import Fraction

from repo_ready import junit_flakiness_m23_c01 as jf


def report(*cases: str) -> str:
    body = "".join(cases)
    return f'<testsuites><testsuite name="suite">{body}</testsuite></testsuites>'


def passed(name: str, time: str = "0.1") -> str:
    return f'<testcase classname="pkg.mod" name="{name}" time="{time}"/>'


def failed(name: str, time: str = "0.1") -> str:
    return f'<testcase classname="pkg.mod" name="{name}" time="{time}"><failure message="boom"/></testcase>'


def errored(name: str) -> str:
    return f'<testcase classname="pkg.mod" name="{name}" time="0.1"><error message="oops"/></testcase>'


def skipped(name: str) -> str:
    return f'<testcase classname="pkg.mod" name="{name}" time="0"><skipped/></testcase>'


def classify(*reports: str) -> dict[str, jf.TestFlakiness]:
    stats = jf.classify_runs([jf.parse_junit_xml(text) for text in reports])
    return {item.test_id.split("::")[1]: item for item in stats}


class ParseTests(unittest.TestCase):
    def test_parses_outcomes_and_durations(self) -> None:
        results = jf.parse_junit_xml(
            report(passed("a", "1.5"), failed("b"), errored("c"), skipped("d"))
        )
        self.assertEqual(
            [(r.test_id, r.outcome, r.duration_s) for r in results],
            [
                ("pkg.mod::a", jf.PASSED, 1.5),
                ("pkg.mod::b", jf.FAILED, 0.1),
                ("pkg.mod::c", jf.FAILED, 0.1),
                ("pkg.mod::d", jf.SKIPPED, 0.0),
            ],
        )

    def test_single_testsuite_root_and_bytes(self) -> None:
        payload = b'<testsuite><testcase name="solo" time="2"/></testsuite>'
        self.assertEqual(jf.parse_junit_xml(payload), [jf.TestResult("solo", jf.PASSED, 2.0)])

    def test_empty_suites(self) -> None:
        self.assertEqual(jf.parse_junit_xml("<testsuites/>"), [])
        self.assertEqual(jf.parse_junit_xml(report()), [])

    def test_duplicate_test_keeps_worst_outcome(self) -> None:
        results = jf.parse_junit_xml(report(passed("a"), failed("a"), skipped("a")))
        self.assertEqual([r.outcome for r in results], [jf.FAILED])

    def test_rejects_entity_declarations(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE lolz [<!ENTITY lol "lol">]>'
            "<testsuites><testsuite>&lol;</testsuite></testsuites>",
            '<!DOCTYPE x [<!ENTITY xxe SYSTEM "file:///etc/passwd">]><testsuites>&xxe;</testsuites>',
            '<!doctype testsuites SYSTEM "http://example.invalid/x.dtd"><testsuites/>',
            b"<!DOCTYPE testsuites><testsuites/>",
        ]
        for payload in payloads:
            with self.subTest(payload=payload), self.assertRaisesRegex(jf.JunitXmlError, "DOCTYPE"):
                jf.parse_junit_xml(payload)

    def test_rejects_malformed_input(self) -> None:
        for payload in ["<testsuites>", "<report/>", '<testsuite><testcase time="1"/></testsuite>',
                        '<testsuite><testcase name="a" time="slow"/></testsuite>', b"\xff\xfe"]:
            with self.subTest(payload=payload), self.assertRaises(jf.JunitXmlError):
                jf.parse_junit_xml(payload)


class ClassifyTests(unittest.TestCase):
    def test_multi_run_transitions(self) -> None:
        stats = classify(
            report(passed("steady"), failed("broken"), passed("regress"), failed("flip"), failed("fixed")),
            report(passed("steady"), failed("broken"), passed("regress"), passed("flip"), failed("fixed")),
            report(passed("steady"), failed("broken"), failed("regress"), failed("flip"), passed("fixed")),
            report(passed("steady"), failed("broken"), failed("regress"), passed("flip"), passed("fixed")),
        )
        self.assertEqual(stats["steady"].classification, jf.STABLE_PASS)
        self.assertEqual(stats["broken"].classification, jf.STABLE_FAIL)
        self.assertEqual(stats["regress"].classification, jf.NEWLY_REGRESSED)
        self.assertEqual(stats["flip"].classification, jf.FLAKY)
        self.assertEqual(stats["fixed"].classification, jf.FLAKY)
        self.assertEqual(stats["flip"].history, "FPFP")
        self.assertEqual(stats["flip"].flakiness, Fraction(1))
        self.assertEqual(stats["regress"].flakiness, Fraction(1, 3))
        self.assertEqual(stats["regress"].pass_rate, Fraction(1, 2))
        self.assertEqual(stats["broken"].pass_rate, Fraction(0))

    def test_exact_pass_rate_and_p95(self) -> None:
        times = ["0.5", "0.1", "0.3", "0.2", "0.4", "0.9"]
        reports = [report(failed("t", time) if i == 0 else passed("t", time)) for i, time in enumerate(times)]
        stat = classify(*reports)["t"]
        self.assertEqual(stat.classification, jf.FLAKY)
        self.assertEqual(stat.pass_rate, Fraction(5, 6))
        self.assertEqual(stat.to_dict()["pass_rate"], 0.8333)
        self.assertEqual(stat.to_dict()["pass_rate_exact"], "5/6")
        self.assertEqual(stat.duration_p95_s, 0.9)

    def test_skipped_and_absent_runs_are_ignored(self) -> None:
        stats = classify(
            report(passed("a"), skipped("never")),
            report(skipped("a"), skipped("never")),
            report(failed("a")),
        )
        self.assertEqual(stats["a"].classification, jf.NEWLY_REGRESSED)
        self.assertEqual(stats["a"].history, "PSF")
        self.assertEqual((stats["a"].executed, stats["a"].skips), (2, 1))
        never = stats["never"]
        self.assertEqual(never.classification, jf.NOT_RUN)
        self.assertEqual(never.history, "SS-")
        self.assertIsNone(never.pass_rate)
        self.assertIsNone(never.duration_p95_s)

    def test_no_runs_or_empty_runs(self) -> None:
        self.assertEqual(jf.classify_runs([]), [])
        self.assertEqual(jf.classify_runs([jf.parse_junit_xml("<testsuites/>")]), [])

    def test_ranking_by_flakiness_then_failures_then_id(self) -> None:
        stats = jf.classify_runs(
            [
                jf.parse_junit_xml(report(failed("b"), failed("z"), passed("a"), failed("c"))),
                jf.parse_junit_xml(report(failed("b"), passed("z"), passed("a"), failed("c"))),
            ]
        )
        self.assertEqual(
            [item.test_id for item in stats],
            ["pkg.mod::z", "pkg.mod::b", "pkg.mod::c", "pkg.mod::a"],
        )


class ReportTests(unittest.TestCase):
    def setUp(self) -> None:
        self.runs = [
            jf.parse_junit_xml(report(passed("ok"), failed("x|y"))),
            jf.parse_junit_xml(report(passed("ok"), passed("x|y"))),
        ]

    def test_json_is_deterministic_and_sorted(self) -> None:
        first = jf.report_json(jf.classify_runs(self.runs), len(self.runs))
        shuffled = [list(reversed(run)) for run in self.runs]
        second = jf.report_json(jf.classify_runs(shuffled), len(shuffled))
        self.assertEqual(first, second)
        document = json.loads(first)
        self.assertEqual(list(document), sorted(document))
        self.assertEqual(document["runs"], 2)
        self.assertEqual(document["summary"][jf.FLAKY], 1)
        self.assertEqual(document["summary"][jf.STABLE_PASS], 1)
        self.assertEqual([t["test_id"] for t in document["tests"]], ["pkg.mod::x|y", "pkg.mod::ok"])

    def test_markdown_table(self) -> None:
        markdown = jf.report_markdown(jf.classify_runs(self.runs))
        lines = markdown.splitlines()
        self.assertEqual(len(lines), 4)
        self.assertTrue(lines[0].startswith("| Rank | Test | Classification |"))
        self.assertEqual(
            lines[2], "| 1 | `pkg.mod::x\\|y` | flaky | 50.00% | 1 | 1.00 | 0.100 | `FP` |"
        )
        self.assertEqual(
            lines[3], "| 2 | `pkg.mod::ok` | stable_pass | 100.00% | 0 | 0.00 | 0.100 | `PP` |"
        )

    def test_empty_report(self) -> None:
        self.assertEqual(json.loads(jf.report_json([], 0))["tests"], [])
        self.assertEqual(len(jf.report_markdown([]).splitlines()), 2)


if __name__ == "__main__":
    unittest.main()
