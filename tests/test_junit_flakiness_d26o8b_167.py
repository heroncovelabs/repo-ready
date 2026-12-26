import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d26o8b_167 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    JUnitParseError,
    aggregate_runs,
    parse_junit_xml,
    render_json,
    render_markdown,
)


def junit(*cases: str) -> str:
    body = "".join(cases)
    return f'<testsuites><testsuite name="suite">{body}</testsuite></testsuites>'


def passed(name: str, time: str = "0.5") -> str:
    return f'<testcase classname="pkg.mod" name="{name}" time="{time}"/>'


def failed(name: str, time: str = "0.5") -> str:
    return (
        f'<testcase classname="pkg.mod" name="{name}" time="{time}">'
        '<failure message="boom">trace</failure></testcase>'
    )


def skipped(name: str) -> str:
    return f'<testcase classname="pkg.mod" name="{name}" time="0"><skipped/></testcase>'


class TestParse(unittest.TestCase):
    def test_outcomes_and_durations(self) -> None:
        run = parse_junit_xml(
            junit(
                passed("test_ok", "1.25"),
                failed("test_bad"),
                skipped("test_skip"),
                '<testcase classname="pkg.mod" name="test_err"><error/></testcase>',
            )
        )
        self.assertEqual(run["pkg.mod::test_ok"].outcome, PASSED)
        self.assertEqual(run["pkg.mod::test_ok"].duration_s, 1.25)
        self.assertEqual(run["pkg.mod::test_bad"].outcome, FAILED)
        self.assertEqual(run["pkg.mod::test_skip"].outcome, SKIPPED)
        self.assertEqual(run["pkg.mod::test_err"].outcome, FAILED)
        self.assertEqual(run["pkg.mod::test_err"].duration_s, 0.0)

    def test_single_testsuite_root_and_bytes(self) -> None:
        source = b'<testsuite name="s"><testcase name="test_a" time="2"/></testsuite>'
        run = parse_junit_xml(source)
        self.assertEqual(list(run), ["test_a"])

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), {})
        self.assertEqual(parse_junit_xml('<testsuite name="s" tests="0"></testsuite>'), {})

    def test_rejects_entity_payload(self) -> None:
        payload = (
            '<?xml version="1.0"?>'
            '<!DOCTYPE lolz [<!ENTITY lol "lol"><!ENTITY lol2 "&lol;&lol;">]>'
            "<testsuites><testsuite><testcase name='&lol2;'/></testsuite></testsuites>"
        )
        with self.assertRaises(JUnitParseError):
            parse_junit_xml(payload)
        with self.assertRaises(JUnitParseError):
            parse_junit_xml(payload.encode())

    def test_rejects_lowercase_doctype(self) -> None:
        with self.assertRaises(JUnitParseError):
            parse_junit_xml('<!doctype x SYSTEM "file:///etc/passwd"><testsuites/>')

    def test_rejects_malformed_documents(self) -> None:
        for source in (
            "<testsuites>",
            "<report/>",
            junit('<testcase classname="c"/>'),
            junit(passed("test_a", "fast")),
            junit(passed("test_a", "-1")),
            junit(passed("test_a"), passed("test_a")),
        ):
            with self.subTest(source=source):
                with self.assertRaises(JUnitParseError):
                    parse_junit_xml(source)


class TestAggregate(unittest.TestCase):
    def build(self, *runs: str):
        return aggregate_runs([parse_junit_xml(run) for run in runs])

    def by_id(self, report):
        return {stats.test_id.split("::")[1]: stats for stats in report.tests}

    def test_multi_run_transitions(self) -> None:
        report = self.build(
            junit(passed("t_pass"), failed("t_fail"), passed("t_flaky"), passed("t_regr")),
            junit(passed("t_pass"), failed("t_fail"), failed("t_flaky"), passed("t_regr")),
            junit(passed("t_pass"), failed("t_fail"), passed("t_flaky"), failed("t_regr")),
            junit(passed("t_pass"), failed("t_fail"), failed("t_flaky"), failed("t_regr")),
        )
        stats = self.by_id(report)
        self.assertEqual(report.run_count, 4)
        self.assertEqual(stats["t_pass"].classification, STABLE_PASS)
        self.assertEqual(stats["t_fail"].classification, STABLE_FAIL)
        self.assertEqual(stats["t_flaky"].classification, FLAKY)
        self.assertEqual(stats["t_regr"].classification, NEWLY_REGRESSED)
        self.assertEqual(stats["t_flaky"].flips, 3)
        self.assertEqual(stats["t_flaky"].flakiness, Fraction(1))
        self.assertEqual(stats["t_regr"].pass_rate, Fraction(1, 2))
        self.assertEqual(stats["t_fail"].pass_rate, Fraction(0))

    def test_fixed_test_is_flaky_not_regressed(self) -> None:
        report = self.build(junit(failed("t")), junit(passed("t")))
        self.assertEqual(report.tests[0].classification, FLAKY)

    def test_skipped_runs_are_ignored_for_classification(self) -> None:
        report = self.build(
            junit(passed("t_a"), skipped("t_skip")),
            junit(skipped("t_a"), skipped("t_skip")),
            junit(passed("t_a"), skipped("t_skip")),
        )
        (stats,) = report.tests
        self.assertEqual(stats.classification, STABLE_PASS)
        self.assertEqual(stats.skips, 1)
        self.assertEqual(stats.pass_rate, Fraction(1))
        self.assertEqual(stats.history, (PASSED, SKIPPED, PASSED))
        self.assertEqual(report.skipped_only, ("pkg.mod::t_skip",))

    def test_exact_pass_rate_and_p95(self) -> None:
        runs = [junit(passed("t", str(i))) for i in range(1, 20)] + [junit(failed("t", "100"))]
        stats = self.build(*runs).tests[0]
        self.assertEqual(stats.pass_rate, Fraction(19, 20))
        self.assertEqual(stats.duration_p95_s, 19.0)
        self.assertEqual(stats.classification, NEWLY_REGRESSED)

    def test_empty_inputs(self) -> None:
        report = aggregate_runs([])
        self.assertEqual(report.tests, ())
        self.assertEqual(report.run_count, 0)
        empty = aggregate_runs([parse_junit_xml("<testsuites/>")])
        self.assertEqual(empty.tests, ())
        self.assertEqual(empty.run_count, 1)

    def test_tests_missing_from_some_runs(self) -> None:
        report = self.build(junit(passed("t_new")), junit(), junit(failed("t_new")))
        self.assertEqual(report.tests[0].history, (PASSED, FAILED))


class TestRendering(unittest.TestCase):
    def setUp(self) -> None:
        self.report = aggregate_runs(
            [
                parse_junit_xml(junit(failed("b_fail"), passed("flaky"), passed("a_pass"))),
                parse_junit_xml(junit(failed("b_fail"), failed("flaky"), passed("a_pass"))),
                parse_junit_xml(junit(failed("b_fail"), passed("flaky"), failed("a_pass"))),
            ]
        )

    def test_ranked_by_flakiness_then_failures(self) -> None:
        order = [stats.test_id for stats in self.report.tests]
        self.assertEqual(order, ["pkg.mod::flaky", "pkg.mod::a_pass", "pkg.mod::b_fail"])

    def test_json_is_deterministic_and_sorted(self) -> None:
        text = render_json(self.report)
        self.assertEqual(text, render_json(self.report))
        data = json.loads(text)
        self.assertEqual(list(data), sorted(data))
        self.assertEqual(data["tests"][0]["test_id"], "pkg.mod::flaky")
        self.assertEqual(data["tests"][0]["pass_rate"], "2/3")
        self.assertEqual(data["tests"][0]["classification"], FLAKY)

    def test_json_independent_of_input_order(self) -> None:
        forward = parse_junit_xml(junit(passed("x"), failed("y"), passed("z")))
        backward = parse_junit_xml(junit(passed("z"), failed("y"), passed("x")))
        self.assertEqual(
            render_json(aggregate_runs([forward])), render_json(aggregate_runs([backward]))
        )

    def test_markdown_table(self) -> None:
        lines = render_markdown(self.report).splitlines()
        self.assertTrue(lines[0].startswith("| Rank | Test | Classification"))
        self.assertEqual(
            lines[2], "| 1 | pkg.mod::flaky | flaky | 2/3 (66.7%) | 1 | 2 | 0.500 |"
        )
        self.assertEqual(len(lines), 5)

    def test_markdown_escapes_pipes_and_lists_skipped(self) -> None:
        report = aggregate_runs(
            [parse_junit_xml(junit(passed("a|b"), skipped("only_skip")))]
        )
        text = render_markdown(report)
        self.assertIn("pkg.mod::a\\|b", text)
        self.assertIn("Skipped in every run: pkg.mod::only_skip", text)


if __name__ == "__main__":
    unittest.main()
