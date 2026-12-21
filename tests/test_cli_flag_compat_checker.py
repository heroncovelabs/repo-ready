import argparse
import json
import unittest

from repo_ready.cli_flag_compat_checker import (
    BREAKING_KINDS,
    CHANGE_KINDS,
    CliFlagCompatReport,
    CliFlagFinding,
    checkCliFlagCompat,
    snapshotParserFlags,
)

BASE = {
    "verbose": ["-v", "--verbose"],
    "output": ["-o", "--output"],
    "dry_run": ["--dry-run"],
}


def _kinds(report):
    return [(f.kind, f.dest, f.old, f.new) for f in report.findings]


def _changed(**updates):
    snapshot = dict(BASE)
    snapshot.update(updates)
    return snapshot


def _parser(*specs, add_help=False, prefix_chars="-"):
    parser = argparse.ArgumentParser(prog="public-repo-tool", add_help=add_help, prefix_chars=prefix_chars)
    for flags, kwargs in specs:
        parser.add_argument(*flags, **kwargs)
    return parser


class TestNoChange(unittest.TestCase):
    def test_identical_snapshots_have_no_findings(self) -> None:
        report = checkCliFlagCompat(BASE, dict(BASE))
        self.assertIsInstance(report, CliFlagCompatReport)
        self.assertEqual(report.findings, ())
        self.assertTrue(report.summary.is_backward_compatible)
        self.assertEqual(report.summary.total, 0)

    def test_flag_order_does_not_matter(self) -> None:
        report = checkCliFlagCompat(BASE, _changed(verbose=["--verbose", "-v"]))
        self.assertEqual(report.findings, ())

    def test_empty_snapshots(self) -> None:
        self.assertEqual(checkCliFlagCompat({}, {}).findings, ())


class TestBreakingChanges(unittest.TestCase):
    def test_option_removed(self) -> None:
        new = dict(BASE)
        del new["dry_run"]
        report = checkCliFlagCompat(BASE, new)
        self.assertEqual(_kinds(report), [("option_removed", "dry_run", ("--dry-run",), None)])
        self.assertTrue(report.findings[0].breaking)
        self.assertFalse(report.summary.is_backward_compatible)
        self.assertIn("--dry-run", report.findings[0].message)

    def test_short_flag_changed(self) -> None:
        report = checkCliFlagCompat(BASE, _changed(output=["-O", "--output"]))
        self.assertEqual(_kinds(report), [("short_flag_changed", "output", "-o", "-O")])
        self.assertTrue(report.findings[0].breaking)

    def test_long_flag_changed(self) -> None:
        report = checkCliFlagCompat(BASE, _changed(output=["-o", "--out"]))
        self.assertEqual(_kinds(report), [("long_flag_changed", "output", "--output", "--out")])

    def test_single_dash_long_flag_counts_as_long(self) -> None:
        old = {"level": ["-lvl"]}
        new = {"level": ["--level"]}
        self.assertEqual(_kinds(checkCliFlagCompat(old, new)), [("long_flag_changed", "level", "-lvl", "--level")])

    def test_short_flag_removed(self) -> None:
        report = checkCliFlagCompat(BASE, _changed(verbose=["--verbose"]))
        self.assertEqual(_kinds(report), [("short_flag_removed", "verbose", "-v", None)])

    def test_long_flag_removed(self) -> None:
        report = checkCliFlagCompat(BASE, _changed(verbose=["-v"]))
        self.assertEqual(_kinds(report), [("long_flag_removed", "verbose", "--verbose", None)])

    def test_short_replaced_by_long_is_removal_plus_addition(self) -> None:
        report = checkCliFlagCompat({"quiet": ["-q"]}, {"quiet": ["--quiet"]})
        self.assertEqual(
            _kinds(report),
            [("short_flag_removed", "quiet", "-q", None), ("flag_added", "quiet", None, "--quiet")],
        )
        self.assertEqual((report.summary.breaking, report.summary.compatible), (1, 1))

    def test_multiple_renames_pair_in_sorted_order(self) -> None:
        old = {"mode": ["--alpha", "--beta"]}
        new = {"mode": ["--gamma", "--delta"]}
        self.assertEqual(
            _kinds(checkCliFlagCompat(old, new)),
            [
                ("long_flag_changed", "mode", "--alpha", "--delta"),
                ("long_flag_changed", "mode", "--beta", "--gamma"),
            ],
        )


class TestCompatibleChanges(unittest.TestCase):
    def test_option_added(self) -> None:
        report = checkCliFlagCompat(BASE, _changed(color=["--color"]))
        self.assertEqual(_kinds(report), [("option_added", "color", None, ("--color",))])
        self.assertFalse(report.findings[0].breaking)
        self.assertTrue(report.summary.is_backward_compatible)

    def test_alias_added(self) -> None:
        report = checkCliFlagCompat(BASE, _changed(dry_run=["-n", "--dry-run"]))
        self.assertEqual(_kinds(report), [("flag_added", "dry_run", None, "-n")])
        self.assertTrue(report.summary.is_backward_compatible)

    def test_dest_rename_matched_by_shared_flag(self) -> None:
        new = dict(BASE)
        new["out_path"] = new.pop("output")
        self.assertEqual(checkCliFlagCompat(BASE, new).findings, ())

    def test_dest_rename_with_flag_change_reported_under_old_dest(self) -> None:
        new = dict(BASE)
        del new["output"]
        new["out_path"] = ["-o", "--out"]
        self.assertEqual(_kinds(checkCliFlagCompat(BASE, new)), [("long_flag_changed", "output", "--output", "--out")])


class TestParsers(unittest.TestCase):
    def test_snapshot_from_parser(self) -> None:
        parser = _parser(
            (["-v", "--verbose"], {"action": "store_true"}),
            (["--output", "-o"], {}),
            (["target"], {}),
            add_help=True,
        )
        self.assertEqual(
            snapshotParserFlags(parser),
            {"help": ("--help", "-h"), "output": ("--output", "-o"), "verbose": ("--verbose", "-v")},
        )

    def test_snapshot_merges_actions_sharing_a_dest(self) -> None:
        parser = _parser(
            (["--color"], {"dest": "color", "action": "store_true"}),
            (["--no-color"], {"dest": "color", "action": "store_false"}),
        )
        self.assertEqual(snapshotParserFlags(parser), {"color": ("--color", "--no-color")})

    def test_snapshot_rejects_non_parser(self) -> None:
        with self.assertRaises(TypeError):
            snapshotParserFlags(BASE)  # type: ignore[arg-type]

    def test_snapshot_is_json_serialisable(self) -> None:
        parser = _parser((["-v", "--verbose"], {"action": "store_true"}))
        stored = json.loads(json.dumps(snapshotParserFlags(parser)))
        self.assertEqual(checkCliFlagCompat(stored, parser).findings, ())

    def test_compare_two_parsers(self) -> None:
        old = _parser(
            (["-v", "--verbose"], {"action": "store_true"}),
            (["-c", "--config"], {}),
            (["--legacy"], {"action": "store_true"}),
        )
        new = _parser(
            (["-V", "--verbose"], {"action": "store_true"}),
            (["-c", "--config-file"], {"dest": "config"}),
            (["--jobs"], {"type": int}),
        )
        self.assertEqual(
            _kinds(checkCliFlagCompat(old, new)),
            [
                ("long_flag_changed", "config", "--config", "--config-file"),
                ("option_added", "jobs", None, ("--jobs",)),
                ("option_removed", "legacy", ("--legacy",), None),
                ("short_flag_changed", "verbose", "-v", "-V"),
            ],
        )

    def test_custom_prefix_chars(self) -> None:
        old = _parser((["+x", "++extra"], {"action": "store_true"}), prefix_chars="+")
        new = _parser((["++extra"], {"action": "store_true"}), prefix_chars="+")
        self.assertEqual(_kinds(checkCliFlagCompat(old, new)), [("short_flag_removed", "extra", "+x", None)])

    def test_dropping_help_is_breaking(self) -> None:
        report = checkCliFlagCompat(_parser(add_help=True), _parser(add_help=False))
        self.assertEqual(_kinds(report), [("option_removed", "help", ("--help", "-h"), None)])


class TestOrderingAndSerialisation(unittest.TestCase):
    def test_findings_sorted_by_dest_then_kind(self) -> None:
        old = {"zeta": ["--zeta"], "alpha": ["-a", "--alpha"]}
        new = {"alpha": ["-A", "--alpha", "--first"], "beta": ["--beta"]}
        self.assertEqual(
            _kinds(checkCliFlagCompat(old, new)),
            [
                ("short_flag_changed", "alpha", "-a", "-A"),
                ("flag_added", "alpha", None, "--first"),
                ("option_added", "beta", None, ("--beta",)),
                ("option_removed", "zeta", ("--zeta",), None),
            ],
        )

    def test_result_independent_of_input_order(self) -> None:
        old = {"b": ["--b"], "a": ["-a", "--a"]}
        new = {"a": ["--a"], "c": ["--c"]}
        reversed_old = dict(reversed(list(old.items())))
        reversed_new = dict(reversed(list(new.items())))
        self.assertEqual(checkCliFlagCompat(old, new), checkCliFlagCompat(reversed_old, reversed_new))

    def test_to_dict_round_trips_through_json(self) -> None:
        report = checkCliFlagCompat(BASE, _changed(verbose=["--verbose"], color=["--color"]))
        data = json.loads(json.dumps(report.to_dict()))
        self.assertEqual(
            data["summary"],
            {"breaking": 1, "compatible": 1, "total": 2, "is_backward_compatible": False},
        )
        self.assertEqual(data["findings"][0]["new"], ["--color"])
        self.assertEqual(data["findings"][1]["kind"], "short_flag_removed")

    def test_kind_constants(self) -> None:
        self.assertTrue(BREAKING_KINDS <= set(CHANGE_KINDS))
        self.assertEqual(set(CHANGE_KINDS) - BREAKING_KINDS, {"flag_added", "option_added"})
        finding = checkCliFlagCompat({"a": ["-a"]}, {}).findings[0]
        self.assertIsInstance(finding, CliFlagFinding)


class TestInvalidInput(unittest.TestCase):
    def test_rejects_unsupported_types(self) -> None:
        for bad in (None, 42, "--verbose", ["--verbose"]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                checkCliFlagCompat(bad, BASE)
        with self.assertRaises(TypeError):
            checkCliFlagCompat(BASE, None)

    def test_rejects_flags_that_are_not_a_list(self) -> None:
        for bad in ("--verbose", None, 3):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                checkCliFlagCompat({"verbose": bad}, BASE)

    def test_rejects_non_string_flag(self) -> None:
        with self.assertRaises(TypeError):
            checkCliFlagCompat({"verbose": ["-v", 7]}, BASE)

    def test_rejects_empty_or_non_string_dest(self) -> None:
        for bad in ("", 1):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                checkCliFlagCompat({bad: ["-v"]}, BASE)

    def test_rejects_option_without_flags(self) -> None:
        with self.assertRaises(ValueError):
            checkCliFlagCompat({"verbose": []}, BASE)

    def test_rejects_malformed_flags(self) -> None:
        for bad in ("verbose", "-", "--", "v", "", " x"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                checkCliFlagCompat(BASE, {"verbose": [bad]})

    def test_rejects_flag_shared_by_two_dests(self) -> None:
        with self.assertRaisesRegex(ValueError, "used by both"):
            checkCliFlagCompat({"a": ["-x"], "b": ["-x", "--b"]}, BASE)


if __name__ == "__main__":
    unittest.main()
