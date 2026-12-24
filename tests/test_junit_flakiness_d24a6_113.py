import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d24a6_113 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    CaseResult,
    classify_reports,
    classify_runs,
    parse_junit_xml,
    to_json,
    to_markdown,
)


def _report(*cases: tuple[str, str, float]) -> str:
    """Build a JUnit report from ``(name, status, time)`` tuples."""
    body = {
        PASSED: "",
        FAILED: "<failure message='boom'/>",
        SKIPPED: "<skipped/>",
    }
    testcases = "".join(
        f'<testcase classname="pkg" name="{name}" time="{time}">'
        f"{body[status]}</testcase>"
        for name, status, time in cases
    )
    return f'<testsuites><testsuite name="unit">{testcases}</testsuite></testsuites>'


class ParseJunitXmlTests(unittest.TestCase):
    def test_parses_statuses_and_durations(self) -> None:
        xml = """<?xml version="1.0"?>
<testsuites>
  <testsuite name="a">
    <testcase classname="pkg.mod" name="ok" time="0.5"/>
    <testcase classname="pkg.mod" name="fails"><failure/></testcase>
    <testcase name="errors" time="1"><error type="E"/></testcase>
    <testcase classname="pkg.mod" name="skips"><skipped/></testcase>
  </testsuite>
</testsuites>"""
        self.assertEqual(
            parse_junit_xml(xml),
            (
                CaseResult("pkg.mod.ok", PASSED, 0.5),
                CaseResult("pkg.mod.fails", FAILED, 0.0),
                CaseResult("errors", FAILED, 1.0),
                CaseResult("pkg.mod.skips", SKIPPED, 0.0),
            ),
        )

    def test_single_testsuite_root_and_namespaces(self) -> None:
        xml = '<testsuite xmlns="urn:x"><testcase name="t"/></testsuite>'
        self.assertEqual(parse_junit_xml(xml), (CaseResult("t", PASSED, 0.0),))

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), ())
        self.assertEqual(
            parse_junit_xml('<testsuites><testsuite tests="0"/></testsuites>'), ()
        )

    def test_rejects_entity_payloads(self) -> None:
        payloads = [
            '<!DOCTYPE t [<!ENTITY x "boom">]><testsuites>&x;</testsuites>',
            '<?xml version="1.0"?>\n<!doctype testsuites SYSTEM "file:///etc/passwd">'
            "<testsuites/>",
            '<testsuites><!ENTITY x "y"></testsuites>',
            '<!-- c --><!DOCTYPE lol [<!ENTITY a "aaaa"><!ENTITY b "&a;&a;">]>'
            "<testsuites/>",
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaisesRegex(ValueError, "DOCTYPE or ENTITY"):
                    parse_junit_xml(payload)

    def test_rejects_malformed_and_unexpected_input(self) -> None:
        for bad in ["", "<testsuites>", "<html/>"]:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    parse_junit_xml(bad)
        with self.assertRaisesRegex(ValueError, "invalid time"):
            parse_junit_xml('<testsuite><testcase name="t" time="-1"/></testsuite>')
        with self.assertRaises(TypeError):
            parse_junit_xml(b"<testsuites/>")  # type: ignore[arg-type]


class ClassifyRunsTests(unittest.TestCase):
    def _classify(self, *statuses: str):
        runs = [_report(("t", status, 1.0)) for status in statuses]
        (result,) = classify_reports(runs)
        return result

    def test_multi_run_transitions(self) -> None:
        cases = {
            (PASSED, PASSED, PASSED): STABLE_PASS,
            (FAILED, FAILED): STABLE_FAIL,
            (PASSED, PASSED, FAILED): NEWLY_REGRESSED,
            (PASSED, FAILED, FAILED): NEWLY_REGRESSED,
            (PASSED, FAILED, PASSED): FLAKY,
            (FAILED, PASSED): FLAKY,
            (FAILED, PASSED, FAILED): FLAKY,
        }
        for statuses, expected in cases.items():
            with self.subTest(statuses=statuses):
                self.assertEqual(self._classify(*statuses).classification, expected)

    def test_exact_pass_rate_and_flips(self) -> None:
        result = self._classify(PASSED, FAILED, PASSED)
        self.assertEqual(result.pass_rate, Fraction(2, 3))
        self.assertEqual((result.passed, result.failed, result.flips), (2, 1, 2))

    def test_skipped_runs_are_excluded(self) -> None:
        result = self._classify(PASSED, SKIPPED, FAILED, SKIPPED)
        self.assertEqual(result.classification, NEWLY_REGRESSED)
        self.assertEqual(result.skipped, 2)
        self.assertEqual(result.pass_rate, Fraction(1, 2))
        self.assertEqual(result.outcomes, (PASSED, SKIPPED, FAILED, SKIPPED))
        self.assertEqual(classify_reports([_report(("t", SKIPPED, 0))] * 2), ())

    def test_empty_runs(self) -> None:
        self.assertEqual(classify_runs([]), ())
        self.assertEqual(classify_reports(["<testsuites/>", "<testsuites/>"]), ())

    def test_duration_p95_nearest_rank(self) -> None:
        runs = [
            [CaseResult("t", PASSED, float(seconds))] for seconds in range(20, 0, -1)
        ]
        runs.append([CaseResult("t", SKIPPED, 99.0)])
        (result,) = classify_runs(runs)
        self.assertEqual(result.duration_p95, 19.0)

    def test_ranking_by_flips_then_failures_then_id(self) -> None:
        runs = [
            _report(("b", b, 0), ("a", FAILED, 0), ("c", PASSED, 0), ("d", FAILED, 0))
            for b in (PASSED, FAILED, PASSED)
        ]
        ranked = [r.test_id for r in classify_reports(runs)]
        self.assertEqual(ranked, ["pkg.b", "pkg.a", "pkg.d", "pkg.c"])


class RenderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.results = classify_reports(
            [
                _report(("x|y", PASSED, 0.25), ("z", PASSED, 1)),
                _report(("x|y", FAILED, 0.5), ("z", PASSED, 2)),
                _report(("x|y", PASSED, 0.75), ("z", PASSED, 3)),
            ]
        )

    def test_json_is_sorted_and_deterministic(self) -> None:
        text = to_json(self.results)
        self.assertTrue(text.endswith("\n"))
        payload = json.loads(text)
        self.assertEqual([entry["rank"] for entry in payload], [1, 2])
        self.assertEqual(
            payload[0],
            {
                "classification": FLAKY,
                "duration_p95": 0.75,
                "failed": 1,
                "flips": 2,
                "outcomes": [PASSED, FAILED, PASSED],
                "passed": 2,
                "pass_rate": "2/3",
                "rank": 1,
                "skipped": 0,
                "test_id": "pkg.x|y",
            },
        )
        self.assertEqual(list(payload[0]), sorted(payload[0]))

    def test_markdown_table(self) -> None:
        self.assertEqual(
            to_markdown(self.results),
            "| Rank | Test | Classification | Pass rate | Failed | Flips "
            "| Skipped | p95 (s) |\n"
            "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |\n"
            "| 1 | pkg.x\\|y | flaky | 2/3 (66.67%) | 1 | 2 | 0 | 0.750 |\n"
            "| 2 | pkg.z | stable_pass | 3/3 (100.00%) | 0 | 0 | 0 | 3.000 |\n",
        )


if __name__ == "__main__":
    unittest.main()
