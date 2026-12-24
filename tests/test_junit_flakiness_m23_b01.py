import json
import textwrap
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_m23_b01 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    CaseResult,
    UnsafeXMLError,
    aggregate_runs,
    parse_junit_xml,
    render_json,
    render_markdown,
)


def _report(*cases: str) -> str:
    body = "\n".join(cases)
    return f'<?xml version="1.0"?>\n<testsuites><testsuite name="s">{body}</testsuite></testsuites>'


def _passed(name: str, time: str = "0.1") -> str:
    return f'<testcase classname="pkg.T" name="{name}" time="{time}"/>'


def _failed(name: str, time: str = "0.1") -> str:
    return f'<testcase classname="pkg.T" name="{name}" time="{time}"><failure message="x"/></testcase>'


def _skipped(name: str) -> str:
    return f'<testcase classname="pkg.T" name="{name}"><skipped/></testcase>'


def _runs(*histories: str) -> list[tuple[CaseResult, ...]]:
    """Build runs for test ``t`` from strings like "PPF" (P=pass, F=fail, S=skip)."""
    builders = {"P": _passed, "F": _failed, "S": _skipped}
    return [parse_junit_xml(_report(builders[mark]("t"))) for mark in histories]


class TestParseJunitXml(unittest.TestCase):
    def test_parses_outcomes_ids_and_durations(self) -> None:
        document = textwrap.dedent(
            """\
            <?xml version="1.0" encoding="UTF-8"?>
            <testsuites>
              <testsuite name="a">
                <testcase classname="pkg.A" name="ok" time="1.5"/>
                <testcase classname="pkg.A" name="bad" time="0.2"><failure/></testcase>
                <testcase name="err"><error type="E"/></testcase>
                <testcase classname="pkg.A" name="skip"><skipped/></testcase>
              </testsuite>
            </testsuites>
            """
        ).encode("utf-8")
        self.assertEqual(
            parse_junit_xml(document),
            (
                CaseResult("pkg.A.ok", PASSED, 1.5),
                CaseResult("pkg.A.bad", FAILED, 0.2),
                CaseResult("err", FAILED, 0.0),
                CaseResult("pkg.A.skip", SKIPPED, 0.0),
            ),
        )

    def test_single_testsuite_root(self) -> None:
        document = '<testsuite name="s"><testcase name="x" time="2"/></testsuite>'
        self.assertEqual(parse_junit_xml(document), (CaseResult("x", PASSED, 2.0),))

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), ())
        self.assertEqual(parse_junit_xml('<testsuites><testsuite name="e"/></testsuites>'), ())

    def test_rejects_entity_declarations(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE t [<!ENTITY a "aaaa">]><testsuites>&a;</testsuites>',
            '<!DOCTYPE t SYSTEM "file:///etc/passwd"><testsuites/>',
            '<!doctype t><testsuites/>',
            b'<!DOCTYPE t [<!ENTITY x SYSTEM "http://example.invalid/">]><testsuites/>',
            '<testsuites><!ENTITY a "b"></testsuites>',
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaises(UnsafeXMLError):
                    parse_junit_xml(payload)

    def test_rejects_malformed_and_foreign_documents(self) -> None:
        for payload in ["<testsuites>", "<html/>", b"\xff\xfe<testsuites/>", ""]:
            with self.subTest(payload=payload):
                with self.assertRaises(ValueError):
                    parse_junit_xml(payload)

    def test_rejects_invalid_time(self) -> None:
        for time in ["abc", "-1", "nan", "inf"]:
            with self.subTest(time=time):
                with self.assertRaises(ValueError):
                    parse_junit_xml(_report(_passed("t", time)))


class TestAggregateRuns(unittest.TestCase):
    def _single(self, *histories: str):
        report = aggregate_runs(_runs(*histories))
        self.assertEqual(len(report.tests), 1)
        return report.tests[0]

    def test_stable_pass_and_fail(self) -> None:
        self.assertEqual(self._single("P", "P", "P").classification, STABLE_PASS)
        stats = self._single("F", "F")
        self.assertEqual(stats.classification, STABLE_FAIL)
        self.assertEqual(stats.pass_rate, Fraction(0))

    def test_newly_regressed_transition(self) -> None:
        stats = self._single("P", "P", "F", "F")
        self.assertEqual(stats.classification, NEWLY_REGRESSED)
        self.assertEqual(stats.pass_rate, Fraction(1, 2))
        self.assertEqual(stats.flip_rate, Fraction(1, 3))

    def test_flaky_transitions(self) -> None:
        for histories in [("P", "F", "P"), ("F", "P"), ("P", "F", "P", "F")]:
            with self.subTest(histories=histories):
                self.assertEqual(self._single(*histories).classification, FLAKY)
        stats = self._single("P", "F", "P")
        self.assertEqual(stats.pass_rate, Fraction(2, 3))
        self.assertEqual(stats.flip_rate, Fraction(1))
        self.assertEqual(stats.history, (PASSED, FAILED, PASSED))

    def test_skipped_runs_are_ignored(self) -> None:
        stats = self._single("P", "S", "F", "S")
        self.assertEqual(stats.classification, NEWLY_REGRESSED)
        self.assertEqual((stats.passes, stats.failures, stats.skips), (1, 1, 2))
        self.assertEqual(stats.pass_rate, Fraction(1, 2))

    def test_skipped_only_tests_are_listed_separately(self) -> None:
        report = aggregate_runs(_runs("S", "S"))
        self.assertEqual(report.tests, ())
        self.assertEqual(report.skipped_only, ("pkg.T.t",))

    def test_empty_runs(self) -> None:
        for runs in [[], [()], [parse_junit_xml("<testsuites/>")]]:
            with self.subTest(runs=runs):
                report = aggregate_runs(runs)
                self.assertEqual((report.tests, report.skipped_only), ((), ()))

    def test_duration_p95_nearest_rank(self) -> None:
        runs = [
            parse_junit_xml(_report(_passed("t", str(seconds)))) for seconds in range(1, 21)
        ]
        self.assertEqual(aggregate_runs(runs).tests[0].duration_p95, 19.0)
        runs.append(parse_junit_xml(_report(_passed("t", "100"))))
        # n=21 gives rank ceil(19.95) = 20, so the single outlier is excluded.
        self.assertEqual(aggregate_runs(runs).tests[0].duration_p95, 20.0)

    def test_ranking_by_flip_rate_then_failures_then_id(self) -> None:
        runs = [
            parse_junit_xml(_report(_passed("a"), _passed("b"), _failed("c"), _passed("d"))),
            parse_junit_xml(_report(_failed("a"), _failed("b"), _failed("c"), _passed("d"))),
            parse_junit_xml(_report(_passed("a"), _failed("b"), _failed("c"), _passed("d"))),
        ]
        report = aggregate_runs(runs)
        self.assertEqual(
            [s.test_id for s in report.tests],
            ["pkg.T.a", "pkg.T.b", "pkg.T.c", "pkg.T.d"],
        )
        self.assertEqual(
            [s.classification for s in report.tests],
            [FLAKY, NEWLY_REGRESSED, STABLE_FAIL, STABLE_PASS],
        )


class TestRendering(unittest.TestCase):
    def setUp(self) -> None:
        self.runs = [
            parse_junit_xml(_report(_passed("b|x", "0.5"), _passed("a"), _skipped("s"))),
            parse_junit_xml(_report(_failed("b|x", "1.25"), _passed("a"), _skipped("s"))),
        ]

    def test_json_is_deterministic_and_sorted(self) -> None:
        first = render_json(aggregate_runs(self.runs))
        second = render_json(aggregate_runs([run[::-1] for run in self.runs]))
        self.assertEqual(first, second)
        payload = json.loads(first)
        self.assertEqual(list(payload), sorted(payload))
        self.assertEqual(payload["skipped_only"], ["pkg.T.s"])
        top = payload["tests"][0]
        self.assertEqual(
            top,
            {
                "classification": NEWLY_REGRESSED,
                "duration_p95": 1.25,
                "failures": 1,
                "flip_rate": "1/1",
                "history": [PASSED, FAILED],
                "pass_rate": "1/2",
                "passes": 1,
                "rank": 1,
                "skips": 0,
                "test_id": "pkg.T.b|x",
            },
        )
        self.assertEqual(payload["tests"][1]["test_id"], "pkg.T.a")

    def test_markdown_table(self) -> None:
        markdown = render_markdown(aggregate_runs(self.runs))
        self.assertEqual(
            markdown.splitlines(),
            [
                "| Rank | Test | Classification | Pass rate | Failures | Flip rate | p95 (s) |",
                "| ---: | --- | --- | ---: | ---: | ---: | ---: |",
                "| 1 | `pkg.T.b\\|x` | newly_regressed | 50.00% (1/2) | 1 | 1/1 | 1.250 |",
                "| 2 | `pkg.T.a` | stable_pass | 100.00% (2/2) | 0 | 0/1 | 0.100 |",
                "",
                "Skipped in every run: `pkg.T.s`",
            ],
        )

    def test_markdown_for_empty_report(self) -> None:
        self.assertEqual(len(render_markdown(aggregate_runs([])).splitlines()), 2)


if __name__ == "__main__":
    unittest.main()
