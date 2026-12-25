import json
import textwrap
import unittest

from repo_ready.junit_flakiness_d24e1_200 import (
    FLAKY,
    NEWLY_REGRESSED,
    STABLE_FAIL,
    STABLE_PASS,
    analyze_runs,
)


def _suite(*cases: str) -> str:
    body = "".join(cases)
    return f'<?xml version="1.0"?>\n<testsuites><testsuite name="s">{body}</testsuite></testsuites>'


def _case(name: str, status: str = "pass", time: str = "1.0") -> str:
    attrs = f'classname="mod" name="{name}" time="{time}"'
    if status == "fail":
        return f"<testcase {attrs}><failure message=\"boom\">x</failure></testcase>"
    if status == "skip":
        return f"<testcase {attrs}><skipped/></testcase>"
    return f"<testcase {attrs}/>"


def _by_id(report):
    return {test.identifier: test for test in report.tests}


class ClassificationTests(unittest.TestCase):
    def test_stable_pass_and_stable_fail(self):
        runs = [_suite(_case("a"), _case("b", "fail")) for _ in range(3)]
        tests = _by_id(analyze_runs(runs))
        self.assertEqual(tests["mod.a"].classification, STABLE_PASS)
        self.assertEqual(tests["mod.a"].pass_rate, 1.0)
        self.assertEqual(tests["mod.b"].classification, STABLE_FAIL)
        self.assertEqual(tests["mod.b"].pass_rate, 0.0)

    def test_newly_regressed_when_passing_then_failing(self):
        runs = [
            _suite(_case("a")),
            _suite(_case("a")),
            _suite(_case("a", "fail")),
            _suite(_case("a", "fail")),
        ]
        test = _by_id(analyze_runs(runs))["mod.a"]
        self.assertEqual(test.classification, NEWLY_REGRESSED)
        self.assertEqual(test.passed, 2)
        self.assertEqual(test.failed, 2)
        self.assertEqual(test.pass_rate, 0.5)

    def test_flaky_on_pass_fail_alternation(self):
        runs = [
            _suite(_case("a", "fail")),
            _suite(_case("a")),
            _suite(_case("a", "fail")),
            _suite(_case("a")),
        ]
        test = _by_id(analyze_runs(runs))["mod.a"]
        self.assertEqual(test.classification, FLAKY)
        self.assertEqual(test.flip_rate, 1.0)
        self.assertEqual(test.pass_rate, 0.5)

    def test_recovery_after_failures_is_flaky(self):
        runs = [_suite(_case("a", "fail")), _suite(_case("a"))]
        test = _by_id(analyze_runs(runs))["mod.a"]
        self.assertEqual(test.classification, FLAKY)

    def test_single_run_has_zero_flip_rate(self):
        test = _by_id(analyze_runs([_suite(_case("a"))]))["mod.a"]
        self.assertEqual(test.classification, STABLE_PASS)
        self.assertEqual(test.flip_rate, 0.0)

    def test_skipped_runs_do_not_count_as_executed(self):
        runs = [
            _suite(_case("a", "skip")),
            _suite(_case("a")),
            _suite(_case("a", "skip")),
            _suite(_case("a", "fail")),
        ]
        test = _by_id(analyze_runs(runs))["mod.a"]
        self.assertEqual(test.classification, NEWLY_REGRESSED)
        self.assertEqual(test.runs, 2)
        self.assertEqual(test.skipped, 2)
        self.assertEqual(test.pass_rate, 0.5)

    def test_test_skipped_in_every_run_is_omitted(self):
        report = analyze_runs([_suite(_case("a", "skip")), _suite(_case("a", "skip"))])
        self.assertEqual(report.tests, ())
        self.assertEqual(report.runs, 2)

    def test_missing_test_in_some_runs_is_not_executed(self):
        runs = [_suite(_case("a")), _suite(), _suite(_case("a", "fail"))]
        test = _by_id(analyze_runs(runs))["mod.a"]
        self.assertEqual(test.runs, 2)
        self.assertEqual(test.classification, NEWLY_REGRESSED)

    def test_duplicate_case_in_one_run_fails_if_any_occurrence_fails(self):
        run = _suite(_case("a"), _case("a", "fail"))
        test = _by_id(analyze_runs([run]))["mod.a"]
        self.assertEqual(test.classification, STABLE_FAIL)
        self.assertEqual(test.runs, 1)


class DurationAndRankingTests(unittest.TestCase):
    def test_duration_p95_nearest_rank(self):
        cases = [_case("a", time=str(float(i))) for i in range(1, 21)]
        test = _by_id(analyze_runs([_suite(*cases)]))["mod.a"]
        self.assertEqual(test.duration_p95, 19.0)

    def test_duration_p95_single_value(self):
        test = _by_id(analyze_runs([_suite(_case("a", time="2.5"))]))["mod.a"]
        self.assertEqual(test.duration_p95, 2.5)

    def test_missing_time_counts_as_zero(self):
        run = '<testsuite><testcase classname="m" name="a"/></testsuite>'
        test = _by_id(analyze_runs([run]))["m.a"]
        self.assertEqual(test.duration_p95, 0.0)

    def test_invalid_time_is_rejected(self):
        for bad in ("abc", "-1", "nan", "inf"):
            with self.subTest(time=bad):
                with self.assertRaises(ValueError):
                    analyze_runs([_suite(_case("a", time=bad))])

    def test_ranking_by_flakiness_then_failures_then_name(self):
        runs = [
            _suite(_case("z", "fail"), _case("b", "fail"), _case("a"), _case("c")),
            _suite(_case("z"), _case("b", "fail"), _case("a"), _case("c")),
        ]
        report = analyze_runs(runs)
        names = [test.identifier for test in report.tests]
        # z flips (pass->fail->pass), b fails twice, a/c never change.
        self.assertEqual(names, ["mod.z", "mod.b", "mod.a", "mod.c"])

    def test_empty_inputs(self):
        report = analyze_runs([])
        self.assertEqual(report.runs, 0)
        self.assertEqual(report.tests, ())
        empty = analyze_runs(["", "   ", "<testsuites/>"])
        self.assertEqual(empty.runs, 3)
        self.assertEqual(empty.tests, ())


class OutputTests(unittest.TestCase):
    def setUp(self):
        self.report = analyze_runs(
            [
                _suite(_case("a", "fail"), _case("b|pipe")),
                _suite(_case("a"), _case("b|pipe")),
            ]
        )

    def test_json_is_sorted_and_deterministic(self):
        text = self.report.to_json()
        self.assertEqual(text, analyze_runs(
            [
                _suite(_case("a", "fail"), _case("b|pipe")),
                _suite(_case("a"), _case("b|pipe")),
            ]
        ).to_json())
        data = json.loads(text)
        self.assertEqual(data["runs"], 2)
        self.assertEqual(data["tests"][0]["identifier"], "mod.a")
        self.assertEqual(list(data["tests"][0]), sorted(data["tests"][0]))
        self.assertEqual(text, json.dumps(self.report.to_dict(), sort_keys=True, indent=2))

    def test_markdown_table(self):
        md = self.report.to_markdown()
        lines = md.splitlines()
        self.assertEqual(lines[0], "# Flakiness triage (2 runs)")
        self.assertIn("| 1 | mod.a | flaky | 2 | 1 | 1 | 0 | 0.5000 | 1.0000 | 1.000 |", md)
        self.assertIn("mod.b\\|pipe", md)

    def test_markdown_empty_report(self):
        md = analyze_runs([]).to_markdown()
        self.assertIn("(0 runs)", md)
        self.assertNotIn("| 1 |", md)


class XmlSafetyTests(unittest.TestCase):
    def test_doctype_is_rejected(self):
        doc = textwrap.dedent(
            """\
            <?xml version="1.0"?>
            <!DOCTYPE testsuites>
            <testsuites/>
            """
        )
        with self.assertRaises(ValueError):
            analyze_runs([doc])

    def test_entity_payload_is_rejected_without_expansion(self):
        doc = (
            '<?xml version="1.0"?>'
            '<!DOCTYPE testsuites [<!ENTITY x "SECRET">]>'
            '<testsuites><testsuite><testcase name="&x;"/></testsuite></testsuites>'
        )
        with self.assertRaises(ValueError) as ctx:
            analyze_runs([_suite(_case("ok")), doc])
        self.assertNotIn("SECRET", str(ctx.exception))

    def test_malformed_xml_is_rejected(self):
        with self.assertRaises(ValueError):
            analyze_runs(["<testsuites><testcase"])

    def test_wrong_types_raise_type_error(self):
        with self.assertRaises(TypeError):
            analyze_runs("<testsuites/>")
        with self.assertRaises(TypeError):
            analyze_runs(None)
        with self.assertRaises(TypeError):
            analyze_runs([None])
        with self.assertRaises(TypeError):
            analyze_runs([b"<testsuites/>"])


if __name__ == "__main__":
    unittest.main()
