import json
import unittest

from repo_ready.junit_flakiness_d26o7a_067 import (
    FAILED,
    PASSED,
    SKIPPED,
    CaseResult,
    JUnitParseError,
    classify_runs,
    parse_junit_xml,
    to_json,
    to_markdown,
)


def run_xml(*cases: tuple[str, str, float]) -> str:
    """Build a JUnit document from ``(name, outcome, time)`` tuples."""
    body = {PASSED: "", FAILED: "<failure message='boom'/>", SKIPPED: "<skipped/>"}
    testcases = "".join(
        f'<testcase classname="pkg.Mod" name="{name}" time="{time}">{body[outcome]}</testcase>'
        for name, outcome, time in cases
    )
    return f'<?xml version="1.0"?><testsuites><testsuite name="s">{testcases}</testsuite></testsuites>'


class TestParse(unittest.TestCase):
    def test_outcomes_and_ids(self) -> None:
        doc = (
            "<testsuite name='s'>"
            "<testcase classname='a.B' name='ok' time='1.5'/>"
            "<testcase classname='a.B' name='bad' time='2'><failure/></testcase>"
            "<testcase name='err'><error/></testcase>"
            "<testcase classname='a.B' name='skip'><skipped/></testcase>"
            "</testsuite>"
        )
        self.assertEqual(
            parse_junit_xml(doc.encode()),
            (
                CaseResult("a.B::bad", FAILED, 2.0),
                CaseResult("a.B::ok", PASSED, 1.5),
                CaseResult("a.B::skip", SKIPPED, 0.0),
                CaseResult("err", FAILED, 0.0),
            ),
        )

    def test_duplicates_merge_worst_outcome(self) -> None:
        doc = run_xml(("t", PASSED, 1), ("t", FAILED, 2))
        self.assertEqual(parse_junit_xml(doc), (CaseResult("pkg.Mod::t", FAILED, 3.0),))

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), ())
        self.assertEqual(parse_junit_xml("<testsuite name='s' tests='0'></testsuite>"), ())

    def test_rejects_entity_payloads(self) -> None:
        billion_laughs = (
            '<?xml version="1.0"?><!DOCTYPE lolz [<!ENTITY lol "lol">'
            '<!ENTITY lol2 "&lol;&lol;&lol;">]><testsuites>&lol2;</testsuites>'
        )
        external = '<!DOCTYPE t [<!ENTITY x SYSTEM "file:///etc/passwd">]><testsuite>&x;</testsuite>'
        for doc in (billion_laughs, external, "<!doctype testsuites><testsuites/>"):
            with self.subTest(doc=doc[:30]):
                with self.assertRaises(JUnitParseError):
                    parse_junit_xml(doc)
        with self.assertRaises(JUnitParseError):
            parse_junit_xml(billion_laughs.encode())

    def test_rejects_malformed(self) -> None:
        bad = [
            "<testsuites>",
            "<report/>",
            "<testsuite><testcase time='1'/></testsuite>",
            "<testsuite><testcase name='t' time='abc'/></testsuite>",
            "<testsuite><testcase name='t' time='-1'/></testsuite>",
            "<testsuite><testcase name='t' time='nan'/></testsuite>",
            b"\xff\xfe<testsuite/>",
        ]
        for doc in bad:
            with self.subTest(doc=doc):
                with self.assertRaises(JUnitParseError):
                    parse_junit_xml(doc)


class TestClassify(unittest.TestCase):
    def setUp(self) -> None:
        runs = [
            run_xml(("stable", PASSED, 1), ("broken", FAILED, 1), ("regress", PASSED, 1),
                    ("flip", PASSED, 1), ("recover", FAILED, 1), ("ghost", SKIPPED, 0)),
            run_xml(("stable", PASSED, 2), ("broken", FAILED, 2), ("regress", PASSED, 2),
                    ("flip", FAILED, 2), ("recover", PASSED, 2), ("ghost", SKIPPED, 0)),
            run_xml(("stable", PASSED, 3), ("broken", FAILED, 3), ("regress", FAILED, 3),
                    ("flip", PASSED, 3), ("recover", PASSED, 3), ("ghost", SKIPPED, 0)),
            run_xml(("stable", SKIPPED, 0), ("broken", FAILED, 4), ("regress", FAILED, 4),
                    ("flip", FAILED, 4), ("recover", PASSED, 4)),
        ]
        self.report = classify_runs(runs)
        self.by_id = {t.test_id.split("::")[1]: t for t in self.report.tests}

    def test_transitions_classified(self) -> None:
        self.assertEqual(
            {name: t.classification for name, t in self.by_id.items()},
            {
                "stable": "stable_pass",
                "broken": "stable_fail",
                "regress": "newly_regressed",
                "flip": "flaky",
                "recover": "flaky",
            },
        )

    def test_counts_rates_and_p95(self) -> None:
        flip = self.by_id["flip"]
        self.assertEqual((flip.runs, flip.passes, flip.failures, flip.flips), (4, 2, 2, 3))
        self.assertEqual(flip.pass_rate, 0.5)
        self.assertEqual(flip.flip_rate, 1.0)
        self.assertEqual(flip.duration_p95_s, 3.85)
        self.assertEqual(self.by_id["recover"].pass_rate, 0.75)

    def test_skipped_tests_excluded(self) -> None:
        stable = self.by_id["stable"]
        self.assertEqual((stable.runs, stable.skips, stable.pass_rate), (3, 1, 1.0))
        self.assertEqual(stable.duration_p95_s, 2.9)
        self.assertEqual(self.report.skipped_only, ("pkg.Mod::ghost",))

    def test_ranked_by_flakiness_then_failures(self) -> None:
        self.assertEqual(
            [t.test_id.split("::")[1] for t in self.report.tests],
            ["flip", "regress", "recover", "broken", "stable"],
        )
        self.assertEqual(self.report.run_count, 4)

    def test_pass_rate_rounding(self) -> None:
        report = classify_runs([run_xml(("t", PASSED, 1)), run_xml(("t", FAILED, 1)),
                                run_xml(("t", PASSED, 1))])
        self.assertEqual(report.tests[0].pass_rate, 0.666667)

    def test_empty_runs(self) -> None:
        for runs in ([], ["<testsuites/>", "<testsuite/>"]):
            with self.subTest(runs=runs):
                report = classify_runs(runs)
                self.assertEqual((report.tests, report.skipped_only), ((), ()))
        self.assertIn("_no executed tests_", to_markdown(classify_runs([])))


class TestRender(unittest.TestCase):
    def test_json_is_deterministic_and_sorted(self) -> None:
        runs = [run_xml(("b", PASSED, 1), ("a", FAILED, 1)), run_xml(("a", PASSED, 1), ("b", PASSED, 1))]
        first = to_json(classify_runs(runs))
        self.assertEqual(first, to_json(classify_runs(runs)))
        payload = json.loads(first)
        self.assertEqual(list(payload), ["run_count", "skipped_only", "tests"])
        self.assertEqual([t["test_id"] for t in payload["tests"]], ["pkg.Mod::a", "pkg.Mod::b"])
        self.assertEqual(list(payload["tests"][0]), sorted(payload["tests"][0]))

    def test_markdown_table(self) -> None:
        runs = [run_xml(("x|y", FAILED, 2)), run_xml(("x|y", PASSED, 1))]
        lines = to_markdown(classify_runs(runs)).splitlines()
        self.assertEqual(lines[0], "| Rank | Test | Classification | Pass rate | Failures | Flips | Runs | p95 (s) |")
        self.assertEqual(lines[2], "| 1 | `pkg.Mod::x\\|y` | flaky | 50.00% | 1 | 1 | 2 | 1.950 |")


if __name__ == "__main__":
    unittest.main()
