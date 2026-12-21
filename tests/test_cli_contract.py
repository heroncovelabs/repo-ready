import argparse
import dataclasses
import textwrap
import unittest

from repo_ready.cli_contract import FlagDiff, diff_argparse_flags


def dedent(text: str) -> str:
    return textwrap.dedent(text).lstrip("\n")


def render_help(*options: tuple[tuple[str, ...], dict], commands: tuple[str, ...] = ()) -> str:
    parser = argparse.ArgumentParser(
        prog="tool",
        formatter_class=lambda prog: argparse.HelpFormatter(prog, width=80),
    )
    for flags, kwargs in options:
        parser.add_argument(*flags, **kwargs)
    if commands:
        subparsers = parser.add_subparsers(dest="command")
        for name in commands:
            subparsers.add_parser(name, help=f"{name} things")
    return parser.format_help()


BASE = dedent(
    """
    usage: tool [-h] [-v] [-o OUT] [--mode {fast,slow}] {init,run} ...

    Example tool.

    positional arguments:
      {init,run}
        init                initialize
        run                 run it

    options:
      -h, --help            show this help message and exit
      -v, --verbose         be chatty
      -o OUT, --output OUT  write output
      --mode {fast,slow}    pick a mode
    """
)


class TestFlagDiff(unittest.TestCase):
    def test_is_frozen_with_empty_defaults(self) -> None:
        diff = FlagDiff()
        self.assertFalse(diff.breaking)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            diff.removed_flags = ("--x",)  # type: ignore[misc]

    def test_breaking_property(self) -> None:
        self.assertTrue(FlagDiff(removed_flags=("--x",)).breaking)
        self.assertTrue(FlagDiff(renamed_flags=(("--x", "--y"),)).breaking)
        self.assertTrue(FlagDiff(removed_subcommands=("run",)).breaking)
        self.assertFalse(FlagDiff(added_flags=("--x",), added_subcommands=("new",)).breaking)


class TestDiffArgparseFlags(unittest.TestCase):
    def test_identical_help_has_no_changes(self) -> None:
        self.assertEqual(diff_argparse_flags(BASE, BASE), FlagDiff())

    def test_removed_flag_group_and_subcommand(self) -> None:
        after = BASE.replace("  -v, --verbose         be chatty\n", "").replace(
            "{init,run}", "{init}"
        )
        diff = diff_argparse_flags(BASE, after)
        self.assertEqual(diff.removed_flags, ("--verbose", "-v"))
        self.assertEqual(diff.removed_subcommands, ("run",))
        self.assertEqual(diff.added_flags, ())
        self.assertTrue(diff.breaking)

    def test_added_flags_and_subcommands_are_not_breaking(self) -> None:
        after = BASE.replace(
            "  --mode {fast,slow}    pick a mode\n",
            "  --mode {fast,slow}    pick a mode\n  -q, --quiet           be silent\n",
        ).replace("{init,run}", "{init,run,check}")
        diff = diff_argparse_flags(BASE, after)
        self.assertEqual(diff.added_flags, ("--quiet", "-q"))
        self.assertEqual(diff.added_subcommands, ("check",))
        self.assertFalse(diff.breaking)

    def test_rename_detected_through_surviving_alias(self) -> None:
        after = BASE.replace("-o OUT, --output OUT", "-o OUT, --out OUT   ")
        diff = diff_argparse_flags(BASE, after)
        self.assertEqual(diff.renamed_flags, (("--output", "--out"),))
        self.assertEqual(diff.removed_flags, ())
        self.assertEqual(diff.added_flags, ())
        self.assertTrue(diff.breaking)

    def test_rename_detected_through_identical_help_text(self) -> None:
        before = render_help((("--colour",), {"help": "colorize output"}))
        after = render_help((("--color",), {"help": "colorize output"}))
        diff = diff_argparse_flags(before, after)
        self.assertEqual(diff.renamed_flags, (("--colour", "--color"),))
        self.assertEqual(diff.removed_flags, ())

    def test_ambiguous_help_text_is_not_a_rename(self) -> None:
        before = render_help((("--a",), {"help": "same"}))
        after = render_help((("--b",), {"help": "same"}), (("--c",), {"help": "same"}))
        diff = diff_argparse_flags(before, after)
        self.assertEqual(diff.renamed_flags, ())
        self.assertEqual(diff.removed_flags, ("--a",))
        self.assertEqual(diff.added_flags, ("--b", "--c"))

    def test_dropped_alias_without_replacement_is_removal(self) -> None:
        after = BASE.replace("-v, --verbose     ", "--verbose         ")
        diff = diff_argparse_flags(BASE, after)
        self.assertEqual(diff.removed_flags, ("-v",))
        self.assertEqual(diff.renamed_flags, ())

    def test_real_argparse_output(self) -> None:
        before = render_help(
            (("-n", "--dry-run"), {"action": "store_true", "help": "preview"}),
            (("--jobs",), {"type": int, "metavar": "N", "help": "workers"}),
            (("--include",), {"nargs": "+", "help": "paths"}),
            commands=("build", "test"),
        )
        after = render_help(
            (("-n", "--no-op"), {"action": "store_true", "help": "preview"}),
            (("--include",), {"nargs": "+", "help": "paths"}),
            commands=("build",),
        )
        diff = diff_argparse_flags(before, after)
        self.assertEqual(diff.renamed_flags, (("--dry-run", "--no-op"),))
        self.assertEqual(diff.removed_flags, ("--jobs",))
        self.assertEqual(diff.removed_subcommands, ("test",))
        self.assertEqual(diff.added_flags, ())

    def test_choices_on_options_are_not_subcommands(self) -> None:
        after = BASE.replace("--mode {fast,slow}", "--mode {fast}     ")
        self.assertEqual(diff_argparse_flags(BASE, after), FlagDiff())

    def test_usage_and_help_continuations_are_ignored(self) -> None:
        before = dedent(
            """
            usage: t [-h]
                     --legacy LEGACY

            --description-flag at column zero is prose.

            options:
              -h, --help  show help
                          --not-a-flag mentioned in wrapped help
            """
        )
        after = dedent(
            """
            usage: t [-h]

            options:
              -h, --help  show help
            """
        )
        self.assertEqual(diff_argparse_flags(before, after), FlagDiff())

    def test_empty_and_malformed_input(self) -> None:
        self.assertEqual(diff_argparse_flags("", ""), FlagDiff())
        junk = "\x00\x1b[31m}{ ,, -- - ---x\n\t-\n  {}\n  {,}\n  -=\n\r\n"
        self.assertEqual(diff_argparse_flags(junk, ""), FlagDiff())
        diff = diff_argparse_flags(BASE, "")
        self.assertEqual(
            diff.removed_flags, ("--help", "--mode", "--output", "--verbose", "-h", "-o", "-v")
        )
        self.assertEqual(diff.removed_subcommands, ("init", "run"))

    def test_crlf_tabs_and_equals_syntax(self) -> None:
        before = "options:\r\n\t--name=NAME\tset name\r\n  -x  short\r\n"
        after = "options:\n  -x  short\n"
        self.assertEqual(diff_argparse_flags(before, after).removed_flags, ("--name",))

    def test_secret_defaults_never_leak(self) -> None:
        token = "hunter2"
        before = dedent(
            f"""
            options:
              --token TOKEN  api token (default: {token})
            """
        )
        diff = diff_argparse_flags(before, "")
        self.assertEqual(diff.removed_flags, ("--token",))
        self.assertNotIn(token, repr(diff))

    def test_non_string_input_raises_type_error(self) -> None:
        with self.assertRaisesRegex(TypeError, "before_help"):
            diff_argparse_flags(None, "")  # type: ignore[arg-type]
        with self.assertRaisesRegex(TypeError, "after_help"):
            diff_argparse_flags("", b"--x")  # type: ignore[arg-type]

    def test_deterministic_and_order_independent(self) -> None:
        reordered = BASE.replace(
            "  -v, --verbose         be chatty\n  -o OUT, --output OUT  write output\n",
            "  -o OUT, --output OUT  write output\n  -v, --verbose         be chatty\n",
        ).replace("{init,run}", "{run,init}")
        self.assertEqual(diff_argparse_flags(BASE, reordered), FlagDiff())
        results = {diff_argparse_flags(BASE, "") for _ in range(3)}
        self.assertEqual(len(results), 1)


if __name__ == "__main__":
    unittest.main()
