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
    JUnitParseError,
    TestResult,
    analyze_runs,
    parse_junit_xml,
    to_json,
    to_markdown,
)


def suite(*cases: str) -> str:
    return f'<testsuites><testsuite name="s">{"".join(cases)}</testsuite></testsuites>'


def passing(name: str, time: str = "1.0") -> str:
    return f'<testcase classname="pkg.T" name="{name}" time="{time}"/>'


def failing(name: str, time: str = "1.0") -> str:
    return f'<testcase classname="pkg.T" name="{name}" time="{time}"><failure message="x"/></testcase>'


def skipped(name: str) -> str:
    return f'<testcase classname="pkg.T" name="{name}" time="0"><skipped/></testcase>'


def runs(*documents: str):
    return [parse_junit_xml(document) for document in documents]


def statuses(report) -> dict[str, str]:
    return {stats.test_id: stats.status for stats in report.tests}


class TestParse(unittest.TestCase):
    def test_outcomes_and_ids(self) -> None:
        document = suite(
            passing("a", "0.5"),
            failing("b"),
            '<testcase classname="pkg.T" name="c"><error/></testcase>',
            skipped("d"),
            '<testcase name="bare" time="bogus"/>',
        )
        results = parse_junit_xml(document)
        self.assertEqual(
            results,
            [
                TestResult("bare", PASSED, 0.0),
                TestResult("pkg.T::a", PASSED, 0.5),
                TestResult("pkg.T::b", FAILED, 1.0),
                TestResult("pkg.T::c", FAILED, 0.0),
                TestResult("pkg.T::d", SKIPPED, 0.0),
            ],
        )

    def test_single_testsuite_root_and_bytes(self) -> None:
        document = b'<?xml version="1.0"?><testsuite>' + passing("a").encode() + b"</testsuite>"
        self.assertEqual([r.test_id for r in parse_junit_xml(document)], ["pkg.T::a"])

    def test_duplicate_case_keeps_worst_outcome(self) -> None:
        results = parse_junit_xml(suite(passing("a"), failing("a"), skipped("a")))
        self.assertEqual([r.outcome for r in results], [FAILED])

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), [])
        self.assertEqual(parse_junit_xml('<testsuite tests="0"></testsuite>'), [])

    def test_malformed_and_unexpected_root(self) -> None:
        for document in ("<testsuites>", "<html/>", b"\xff\xfe<testsuites/>"):
            with self.subTest(document=document):
                with self.assertRaises(JUnitParseError):
                    parse_junit_xml(document)


class TestEntityRejection(unittest.TestCase):
    def test_entity_expansion_rejected(self) -> None:
        document = (
            '<?xml version="1.0"?>'
            '<!DOCTYPE lolz [<!ENTITY lol "lol"><!ENTITY lol2 "&lol;&lol;">]>'
            "<testsuites><testsuite><testcase name=\"&lol2;\"/></testsuite></testsuites>"
        )
        with self.assertRaises(JUnitParseError):
            parse_junit_xml(document)

    def test_external_entity_rejected(self) -> None:
        document = (
            '<!DOCTYPE t [<!ENTITY xxe SYSTEM "file:///etc/passwd">]>'
            "<testsuites><testsuite><testcase name=\"&xxe;\"/></testsuite></testsuites>"
        )
        with self.assertRaises(JUnitParseError):
            parse_junit_xml(document.encode())

    def test_lowercase_doctype_rejected(self) -> None:
        with self.assertRaises(JUnitParseError):
            parse_junit_xml("<!doctype testsuites><testsuites/>")


class TestClassification(unittest.TestCase):
    def test_multi_run_transitions(self) -> None:
        report = analyze_runs(
            runs(
                suite(passing("ok"), failing("bad"), passing("flip"), passing("regress")),
                suite(passing("ok"), failing("bad"), failing("flip"), passing("regress")),
                suite(passing("ok"), failing("bad"), passing("flip"), failing("regress")),
                suite(passing("ok"), failing("bad"), failing("flip"), failing("regress")),
            )
        )
        self.assertEqual(
            statuses(report),
            {
                "pkg.T::flip": FLAKY,
                "pkg.T::regress": NEWLY_REGRESSED,
                "pkg.T::bad": STABLE_FAIL,
                "pkg.T::ok": STABLE_PASS,
            },
        )
        self.assertEqual([s.test_id for s in report.tests][:2], ["pkg.T::flip", "pkg.T::regress"])
        flip = report.tests[0]
        self.assertEqual((flip.passed, flip.failed, flip.flips), (2, 2, 3))
        self.assertEqual(flip.pass_rate, Fraction(1, 2))

    def test_recovery_after_failure_is_flaky(self) -> None:
        report = analyze_runs(runs(suite(failing("a")), suite(passing("a"))))
        self.assertEqual(statuses(report), {"pkg.T::a": FLAKY})

    def test_skipped_runs_are_ignored_for_status(self) -> None:
        report = analyze_runs(
            runs(
                suite(passing("a"), skipped("never")),
                suite(skipped("a"), skipped("never")),
                suite(failing("a"), skipped("never")),
            )
        )
        self.assertEqual(statuses(report), {"pkg.T::a": NEWLY_REGRESSED})
        stats = report.tests[0]
        self.assertEqual((stats.passed, stats.failed, stats.skipped), (1, 1, 1))
        self.assertEqual(report.skipped_only, ("pkg.T::never",))

    def test_exact_pass_rate_and_p95(self) -> None:
        documents = [suite(passing("a", str(t))) for t in range(1, 20)]
        documents.append(suite(failing("a", "100")))
        documents.append(suite(passing("a", "2")))
        stats = analyze_runs(runs(*documents)).tests[0]
        self.assertEqual(stats.pass_rate, Fraction(20, 21))
        self.assertEqual(stats.duration_p95, 19.0)

    def test_no_runs(self) -> None:
        report = analyze_runs([])
        self.assertEqual(report.tests, ())
        self.assertEqual(report.skipped_only, ())


class TestRendering(unittest.TestCase):
    def setUp(self) -> None:
        self.report = analyze_runs(
            runs(
                suite(passing("b"), failing("a"), passing("c|pipe")),
                suite(failing("b"), failing("a"), passing("c|pipe")),
            )
        )

    def test_json_is_sorted_and_ranked(self) -> None:
        output = to_json(self.report)
        self.assertEqual(output, to_json(self.report))
        payload = json.loads(output)
        self.assertEqual(list(payload), sorted(payload))
        self.assertEqual(
            [t["test_id"] for t in payload["tests"]], ["pkg.T::b", "pkg.T::a", "pkg.T::c|pipe"]
        )
        self.assertEqual(payload["tests"][0]["pass_rate"], "1/2")
        self.assertEqual(payload["summary"][NEWLY_REGRESSED], 1)

    def test_markdown_table(self) -> None:
        lines = to_markdown(self.report).splitlines()
        self.assertTrue(lines[0].startswith("| Rank | Test | Status |"))
        self.assertEqual(
            lines[2], "| 1 | pkg.T::b | newly_regressed | 50.0% | 1 | 1 | 0 | 1 | 1.000 |"
        )
        self.assertIn("pkg.T::c\\|pipe", lines[4])

    def test_empty_report_rendering(self) -> None:
        report = analyze_runs(runs("<testsuites/>"))
        self.assertEqual(json.loads(to_json(report))["tests"], [])
        self.assertIn("_No executed tests._", to_markdown(report))


if __name__ == "__main__":
    unittest.main()
