"""Tests for repo_ready.repo_ops_cli_help_consistency_check."""

from __future__ import annotations

import json
import unittest

from repo_ready.repo_ops_cli_help_consistency_check import (
    CliHelpDriftFinding,
    check_cli_help_consistency,
    extract_usage_flags,
)

SCAN_USAGE = """\
usage: repo-ready scan [-h] [-v|--verbose] [--output=PATH] [--public-repo]
Scans a public repo or private repo checkout in read-only mode.
"""


def _codes(findings: list[CliHelpDriftFinding]) -> list[tuple[str, str, str | None]]:
    return [(f.code, f.subcommand, f.flag) for f in findings]


class ExtractUsageFlagsTest(unittest.TestCase):
    def test_extracts_short_long_and_assigned_flags(self) -> None:
        self.assertEqual(
            extract_usage_flags(SCAN_USAGE),
            frozenset({"-h", "-v", "--verbose", "--output", "--public-repo"}),
        )

    def test_ignores_prose_hyphens_numbers_and_bundles(self) -> None:
        text = "read-only mode, retries -1, bundled -vx, single-dash -verbose, bare --"
        self.assertEqual(extract_usage_flags(text), frozenset())

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            extract_usage_flags(None)  # type: ignore[arg-type]


class CheckCliHelpConsistencyTest(unittest.TestCase):
    def test_consistent_cli_has_no_findings(self) -> None:
        definitions = {
            "scan": ["-v", "--verbose", "--output", "--public-repo"],
        }
        self.assertEqual(check_cli_help_consistency(definitions, {"scan": SCAN_USAGE}), [])

    def test_reports_flag_drift_in_both_directions(self) -> None:
        definitions = {"scan": ["-v", "--verbose", "--private-repo", "--output"]}
        findings = check_cli_help_consistency(definitions, {"scan": SCAN_USAGE})
        self.assertEqual(
            _codes(findings),
            [
                ("undocumented-flag", "scan", "--private-repo"),
                ("stale-flag", "scan", "--public-repo"),
            ],
        )
        self.assertIn("--private-repo", findings[0].message)

    def test_reports_subcommand_drift_sorted(self) -> None:
        definitions = {"verify": ["--graded"], "audit": []}
        usage = {"audit": "usage: repo-ready audit", "legacy": "usage: repo-ready legacy"}
        self.assertEqual(
            _codes(check_cli_help_consistency(definitions, usage)),
            [
                ("stale-subcommand", "legacy", None),
                ("undocumented-subcommand", "verify", None),
            ],
        )

    def test_help_flags_ignored_by_default(self) -> None:
        definitions = {"scan": ["-h", "--help"]}
        self.assertEqual(
            check_cli_help_consistency(definitions, {"scan": "usage: repo-ready scan"}), []
        )

    def test_custom_ignored_flags_replace_defaults(self) -> None:
        definitions = {"scan": ["--help", "--debug"]}
        findings = check_cli_help_consistency(
            definitions, {"scan": "usage: repo-ready scan"}, {"ignoredFlags": ["--debug"]}
        )
        self.assertEqual(_codes(findings), [("undocumented-flag", "scan", "--help")])

    def test_ignored_subcommands_are_skipped(self) -> None:
        findings = check_cli_help_consistency(
            {"internal": ["--graded"]}, {}, {"ignoredSubcommands": ["internal"]}
        )
        self.assertEqual(findings, [])

    def test_duplicate_flag_definitions_reported_once(self) -> None:
        findings = check_cli_help_consistency(
            {"scan": ["--graded", "--graded"]}, {"scan": "usage: repo-ready scan"}
        )
        self.assertEqual(_codes(findings), [("undocumented-flag", "scan", "--graded")])

    def test_result_is_deterministic_and_json_ready(self) -> None:
        definitions = {"scan": ["--zeta", "--alpha"], "sync": ["--private-repo"]}
        usage = {"scan": "usage: scan [--omega] [--beta]", "sync": "usage: sync"}
        first = check_cli_help_consistency(definitions, usage)
        second = check_cli_help_consistency(dict(reversed(definitions.items())), usage)
        self.assertEqual(first, second)
        self.assertEqual(
            [f.flag for f in first], ["--alpha", "--zeta", "--beta", "--omega", "--private-repo"]
        )
        payload = json.loads(json.dumps([f.to_dict() for f in first]))
        self.assertEqual(
            payload[0],
            {
                "code": "undocumented-flag",
                "subcommand": "scan",
                "flag": "--alpha",
                "message": "flag '--alpha' is defined but missing from the usage block",
            },
        )

    def test_empty_inputs_have_no_findings(self) -> None:
        self.assertEqual(check_cli_help_consistency({}, {}), [])


class InvalidInputTest(unittest.TestCase):
    def test_type_errors(self) -> None:
        cases = [
            ([], {}, None),
            ({}, [], None),
            ({"scan": "--verbose"}, {}, None),
            ({"scan": 5}, {}, None),
            ({"scan": [3]}, {}, None),
            ({1: []}, {}, None),
            ({}, {"scan": None}, None),
            ({}, {}, ["ignoredFlags"]),
            ({}, {}, {"ignoredFlags": "--help"}),
        ]
        for definitions, usage, options in cases:
            with self.subTest(definitions=definitions, usage=usage, options=options):
                with self.assertRaises(TypeError):
                    check_cli_help_consistency(definitions, usage, options)  # type: ignore[arg-type]

    def test_value_errors(self) -> None:
        cases = [
            ({" ": []}, {}, None),
            ({}, {"": "usage"}, None),
            ({"scan": ["verbose"]}, {}, None),
            ({"scan": ["-vx"]}, {}, None),
            ({"scan": ["---x"]}, {}, None),
            ({"scan": ["--"]}, {}, None),
            ({}, {}, {"unknown": []}),
            ({}, {}, {"ignoredFlags": ["help"]}),
            ({}, {}, {"ignoredSubcommands": [""]}),
        ]
        for definitions, usage, options in cases:
            with self.subTest(definitions=definitions, usage=usage, options=options):
                with self.assertRaises(ValueError):
                    check_cli_help_consistency(definitions, usage, options)


if __name__ == "__main__":
    unittest.main()
