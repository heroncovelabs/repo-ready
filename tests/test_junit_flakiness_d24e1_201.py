import json
import unittest

from repo_ready.junit_flakiness_d24e1_201 import (
    FLAKY,
    NEWLY_REGRESSED,
    STABLE_FAIL,
    STABLE_PASS,
    analyze_runs,
)

_OUTCOME_XML = {
    "pass": "",
    "fail": '<failure message="boom">trace</failure>',
    "error": '<error message="err"/>',
    "skip": "<skipped/>",
}


def run(*cases: tuple[str, str, str, str]) -> str:
    """Build one JUnit run from (classname, name, time, outcome) tuples."""
    body = "".join(
        f'<testcase classname="{cls}" name="{name}" time="{seconds}">'
        f"{_OUTCOME_XML[outcome]}</testcase>"
        for cls, name, seconds, outcome in cases
    )
    return f'<?xml version="1.0"?><testsuites><testsuite name="s">{body}</testsuite></testsuites>'


def case(name: str, outcome: str, seconds: str = "1.0") -> tuple[str, str, str, str]:
    return ("mod", name, seconds, outcome)


def by_name(report, name: str):
    return next(test for test in report.tests if test.identifier == f"mod.{name}")


class TestClassification(unittest.TestCase):
    def test_stable_pass(self) -> None:
        report = analyze_runs([run(case("t", "pass")), run(case("t", "pass"))])
        test = by_name(report, "t")
        self.assertEqual(test.classification, STABLE_PASS)
        self.assertEqual(test.pass_rate, 1.0)
        self.assertEqual(test.flip_rate, 0.0)

    def test_stable_fail_with_error_outcome(self) -> None:
        report = analyze_runs([run(case("t", "fail")), run(case("t", "error"))])
        test = by_name(report, "t")
        self.assertEqual(test.classification, STABLE_FAIL)
        self.assertEqual(test.pass_rate, 0.0)
        self.assertEqual(test.failed, 2)

    def test_flaky_pass_fail_pass(self) -> None:
        report = analyze_runs(
            [run(case("t", "pass")), run(case("t", "fail")), run(case("t", "pass"))]
        )
        test = by_name(report, "t")
        self.assertEqual(test.classification, FLAKY)
        self.assertEqual(test.passed, 2)
        self.assertEqual(test.pass_rate, 2 / 3)
        self.assertEqual(test.flip_rate, 1.0)

    def test_newly_regressed_pass_then_fail_forever(self) -> None:
        report = analyze_runs(
            [
                run(case("t", "pass")),
                run(case("t", "pass")),
                run(case("t", "fail")),
                run(case("t", "fail")),
            ]
        )
        test = by_name(report, "t")
        self.assertEqual(test.classification, NEWLY_REGRESSED)
        self.assertEqual(test.pass_rate, 0.5)
        self.assertAlmostEqual(test.flip_rate, 1 / 3)

    def test_recovery_after_failure_is_flaky(self) -> None:
        report = analyze_runs([run(case("t", "fail")), run(case("t", "pass"))])
        self.assertEqual(by_name(report, "t").classification, FLAKY)

    def test_failure_then_pass_then_fail_is_flaky_not_regressed(self) -> None:
        report = analyze_runs(
            [run(case("t", "pass")), run(case("t", "pass")), run(case("t", "fail")),
             run(case("t", "pass")), run(case("t", "fail"))]
        )
        self.assertEqual(by_name(report, "t").classification, FLAKY)

    def test_run_order_changes_classification(self) -> None:
        newest_last = analyze_runs(
            [run(case("t", "pass")), run(case("t", "fail")), run(case("t", "fail"))]
        )
        newest_first = analyze_runs(
            [run(case("t", "fail")), run(case("t", "fail")), run(case("t", "pass"))]
        )
        self.assertEqual(by_name(newest_last, "t").classification, NEWLY_REGRESSED)
        self.assertEqual(by_name(newest_first, "t").classification, FLAKY)


class TestSkippedTests(unittest.TestCase):
    def test_skipped_runs_do_not_count_towards_pass_rate(self) -> None:
        report = analyze_runs(
            [run(case("t", "pass")), run(case("t", "skip")), run(case("t", "pass"))]
        )
        test = by_name(report, "t")
        self.assertEqual(test.executed, 2)
        self.assertEqual(test.skipped, 1)
        self.assertEqual(test.pass_rate, 1.0)
        self.assertEqual(test.classification, STABLE_PASS)

    def test_skip_between_pass_and_fail_still_regressed(self) -> None:
        report = analyze_runs(
            [run(case("t", "pass")), run(case("t", "skip")), run(case("t", "fail"))]
        )
        self.assertEqual(by_name(report, "t").classification, NEWLY_REGRESSED)

    def test_always_skipped_test_is_never_executed(self) -> None:
        report = analyze_runs(
            [run(case("off", "skip"), case("on", "pass")), run(case("off", "skip"))]
        )
        self.assertEqual(report.never_executed, ("mod.off",))
        self.assertEqual([test.identifier for test in report.tests], ["mod.on"])
        self.assertEqual(report.to_dict()["never_executed"], ["mod.off"])


class TestEmptyInput(unittest.TestCase):
    def test_no_runs(self) -> None:
        report = analyze_runs([])
        self.assertEqual(report.run_count, 0)
        self.assertEqual(report.tests, ())
        self.assertEqual(report.never_executed, ())

    def test_empty_suite_counts_as_run_without_tests(self) -> None:
        report = analyze_runs(["<testsuites/>", "<testsuites><testsuite/></testsuites>"])
        self.assertEqual(report.run_count, 2)
        self.assertEqual(report.tests, ())

    def test_blank_run_text(self) -> None:
        report = analyze_runs(["", "   \n"])
        self.assertEqual(report.run_count, 2)
        self.assertEqual(report.tests, ())


class TestDurations(unittest.TestCase):
    def test_p95_nearest_rank(self) -> None:
        runs = [run(case("t", "pass", str(i))) for i in range(1, 21)]
        self.assertEqual(by_name(analyze_runs(runs), "t").duration_p95, 19.0)

    def test_p95_single_value(self) -> None:
        report = analyze_runs([run(case("t", "pass", "0.5"))])
        self.assertEqual(by_name(report, "t").duration_p95, 0.5)

    def test_skipped_and_invalid_durations_are_ignored(self) -> None:
        report = analyze_runs(
            [
                run(case("t", "pass", "2.0")),
                run(case("t", "skip", "99")),
                run(case("t", "pass", "not-a-number")),
                run(case("t", "pass", "-3")),
            ]
        )
        self.assertEqual(by_name(report, "t").duration_p95, 2.0)

    def test_missing_durations_give_zero(self) -> None:
        xml = '<testsuites><testcase classname="mod" name="t"/></testsuites>'
        self.assertEqual(by_name(analyze_runs([xml]), "t").duration_p95, 0.0)


class TestRanking(unittest.TestCase):
    def test_ranked_by_flakiness_then_failures_then_name(self) -> None:
        report = analyze_runs(
            [
                run(case("steady", "fail"), case("flip", "pass"), case("b", "fail"),
                    case("a", "fail")),
                run(case("steady", "fail"), case("flip", "fail"), case("b", "fail"),
                    case("a", "fail")),
                run(case("steady", "fail"), case("flip", "pass"), case("b", "fail"),
                    case("a", "fail")),
            ]
        )
        order = [test.identifier for test in report.tests]
        self.assertEqual(order, ["mod.flip", "mod.a", "mod.b", "mod.steady"])


class TestRendering(unittest.TestCase):
    def setUp(self) -> None:
        self.report = analyze_runs(
            [
                run(case("flip", "pass"), case("gone", "skip"), case("a|b", "pass")),
                run(case("flip", "fail"), case("gone", "skip"), case("a|b", "pass")),
            ]
        )

    def test_json_is_sorted_and_deterministic(self) -> None:
        text = self.report.to_json()
        self.assertEqual(text, analyze_runs(self.report_runs()).to_json())
        data = json.loads(text)
        self.assertEqual(data["run_count"], 2)
        self.assertEqual(list(data), sorted(data))
        self.assertEqual(data["tests"][0]["identifier"], "mod.flip")
        self.assertEqual(data["tests"][0]["classification"], NEWLY_REGRESSED)

    def report_runs(self) -> list[str]:
        return [
            run(case("flip", "pass"), case("gone", "skip"), case("a|b", "pass")),
            run(case("flip", "fail"), case("gone", "skip"), case("a|b", "pass")),
        ]

    def test_markdown_table(self) -> None:
        markdown = self.report.to_markdown()
        self.assertIn("| Rank | Test | Classification |", markdown)
        self.assertIn("| 1 | mod.flip | newly_regressed | 2 | 1 | 1 | 0 | 0.5000 | 1.0000 | 1.0000 |", markdown)
        self.assertIn("mod.a\\|b", markdown)
        self.assertIn("Never executed (skipped in every run): mod.gone", markdown)

    def test_markdown_for_empty_report(self) -> None:
        markdown = analyze_runs([]).to_markdown()
        self.assertIn("Runs analysed: 0", markdown)
        self.assertNotIn("Never executed", markdown)


class TestXmlSafety(unittest.TestCase):
    def test_doctype_is_rejected(self) -> None:
        xml = '<!DOCTYPE testsuites><testsuites/>'
        with self.assertRaises(ValueError):
            analyze_runs([xml])

    def test_entity_bomb_is_rejected_without_expansion(self) -> None:
        xml = (
            '<?xml version="1.0"?>\n'
            '<!DOCTYPE lolz [<!ENTITY lol "lol">'
            '<!ENTITY lol2 "&lol;&lol;&lol;&lol;&lol;&lol;&lol;&lol;">]>'
            "<testsuites><testcase name=\"&lol2;\"/></testsuites>"
        )
        with self.assertRaises(ValueError) as ctx:
            analyze_runs([run(case("ok", "pass")), xml])
        self.assertNotIn("lol", str(ctx.exception))

    def test_doctype_after_comment_is_rejected(self) -> None:
        xml = "<!-- note --><!DOCTYPE testsuites [<!ENTITY x 'y'>]><testsuites/>"
        with self.assertRaises(ValueError):
            analyze_runs([xml])

    def test_malformed_xml_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            analyze_runs(["<testsuites><testcase></testsuites>"])

    def test_non_string_run_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            analyze_runs([b"<testsuites/>"])

    def test_non_sequence_runs_are_rejected(self) -> None:
        with self.assertRaises(TypeError):
            analyze_runs("<testsuites/>")
        with self.assertRaises(TypeError):
            analyze_runs(None)


if __name__ == "__main__":
    unittest.main()
