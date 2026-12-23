import shutil
import subprocess
import unittest

from repo_ready.shell_env_quote_formatter_n23p1 import (
    ShellEnvQuoteError,
    format_export_line,
    format_export_lines,
    is_valid_shell_name,
    shell_single_quote,
    validate_shell_name,
)


class TestIsValidShellName(unittest.TestCase):
    def test_accepts_portable_names(self) -> None:
        for name in ("A", "_", "PATH", "_private", "var_2", "a1B2c3", "__x__"):
            with self.subTest(name=name):
                self.assertTrue(is_valid_shell_name(name))

    def test_rejects_names_outside_posix_grammar(self) -> None:
        bad = (
            "",
            "1ABC",
            "9",
            "FOO-BAR",
            "FOO.BAR",
            "FOO BAR",
            "FOO=BAR",
            "$FOO",
            "FOO\n",
            "\nFOO",
            "FOO\x00",
            "fóo",
            "名前",
            "A*",
            "A;rm",
        )
        for name in bad:
            with self.subTest(name=name):
                self.assertFalse(is_valid_shell_name(name))

    def test_rejects_non_string_names(self) -> None:
        for name in (None, 1, b"FOO", ["FOO"], ("FOO",)):
            with self.subTest(name=name):
                self.assertFalse(is_valid_shell_name(name))


class TestValidateShellName(unittest.TestCase):
    def test_returns_valid_name_unchanged(self) -> None:
        self.assertEqual(validate_shell_name("HOME"), "HOME")

    def test_rejects_invalid_names_with_explicit_error(self) -> None:
        for name in ("", "1X", "A-B", "A\n"):
            with self.subTest(name=name), self.assertRaises(ShellEnvQuoteError):
                validate_shell_name(name)

    def test_rejects_non_string_with_type_in_message(self) -> None:
        with self.assertRaises(ShellEnvQuoteError) as ctx:
            validate_shell_name(42)
        self.assertIn("int", str(ctx.exception))

    def test_error_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            validate_shell_name("bad-name")


class TestShellSingleQuote(unittest.TestCase):
    def test_wraps_plain_values(self) -> None:
        self.assertEqual(shell_single_quote("hello"), "'hello'")

    def test_empty_value_is_empty_quotes(self) -> None:
        self.assertEqual(shell_single_quote(""), "''")

    def test_escapes_embedded_single_quotes(self) -> None:
        self.assertEqual(shell_single_quote("it's"), "'it'\\''s'")
        self.assertEqual(shell_single_quote("'"), "''\\'''")
        self.assertEqual(shell_single_quote("''"), "''\\'''\\'''")

    def test_leaves_shell_metacharacters_inside_quotes(self) -> None:
        value = '$HOME `id` "x" \\ ; | & * ? [a] ~ # !'
        self.assertEqual(shell_single_quote(value), "'" + value + "'")

    def test_preserves_newlines_and_tabs(self) -> None:
        self.assertEqual(shell_single_quote("a\nb\tc"), "'a\nb\tc'")

    def test_accepts_unicode(self) -> None:
        self.assertEqual(shell_single_quote("名前 é"), "'名前 é'")

    def test_is_deterministic(self) -> None:
        value = "x'y'z"
        self.assertEqual(shell_single_quote(value), shell_single_quote(value))

    def test_rejects_non_strings(self) -> None:
        for value in (None, 1, b"bytes", ["a"]):
            with self.subTest(value=value), self.assertRaises(ShellEnvQuoteError):
                shell_single_quote(value)

    def test_rejects_nul_characters(self) -> None:
        with self.assertRaises(ShellEnvQuoteError):
            shell_single_quote("a\x00b")

    def test_rejects_lone_surrogates(self) -> None:
        with self.assertRaises(ShellEnvQuoteError):
            shell_single_quote("bad\ud800")


class TestFormatExportLine(unittest.TestCase):
    def test_formats_simple_assignment(self) -> None:
        self.assertEqual(format_export_line("HOME", "/root"), "export HOME='/root'")

    def test_formats_empty_value(self) -> None:
        self.assertEqual(format_export_line("EMPTY", ""), "export EMPTY=''")

    def test_quotes_value_with_single_quote(self) -> None:
        self.assertEqual(
            format_export_line("MSG", "don't"), "export MSG='don'\\''t'"
        )

    def test_rejects_invalid_name(self) -> None:
        with self.assertRaises(ShellEnvQuoteError):
            format_export_line("BAD-NAME", "x")

    def test_rejects_invalid_value(self) -> None:
        with self.assertRaises(ShellEnvQuoteError):
            format_export_line("GOOD", None)


class TestFormatExportLines(unittest.TestCase):
    def test_sorts_by_name(self) -> None:
        env = {"ZETA": "1", "ALPHA": "2", "_MID": "3"}
        self.assertEqual(
            format_export_lines(env),
            ("export ALPHA='2'", "export ZETA='1'", "export _MID='3'"),
        )

    def test_empty_mapping_gives_empty_tuple(self) -> None:
        self.assertEqual(format_export_lines({}), ())

    def test_output_is_independent_of_insertion_order(self) -> None:
        forward = {"A": "1", "B": "2", "C": "3"}
        backward = {"C": "3", "B": "2", "A": "1"}
        self.assertEqual(format_export_lines(forward), format_export_lines(backward))

    def test_returns_tuple(self) -> None:
        self.assertIsInstance(format_export_lines({"A": "1"}), tuple)

    def test_rejects_non_mapping(self) -> None:
        for env in (None, [("A", "1")], "A=1"):
            with self.subTest(env=env), self.assertRaises(ShellEnvQuoteError):
                format_export_lines(env)

    def test_rejects_any_invalid_name(self) -> None:
        with self.assertRaises(ShellEnvQuoteError):
            format_export_lines({"GOOD": "1", "1BAD": "2"})

    def test_rejects_any_invalid_value(self) -> None:
        with self.assertRaises(ShellEnvQuoteError):
            format_export_lines({"GOOD": "1", "OTHER": 2})


@unittest.skipUnless(shutil.which("sh"), "POSIX sh is required")
class TestShellRoundTrip(unittest.TestCase):
    """The emitted lines must reproduce the exact values when run by sh."""

    def _echo_via_sh(self, name: str, value: str) -> str:
        script = format_export_line(name, value) + f'\nprintf %s "${name}"'
        result = subprocess.run(
            ["sh", "-c", script],
            capture_output=True,
            check=True,
            env={},
        )
        return result.stdout.decode("utf-8")

    def test_values_round_trip_exactly(self) -> None:
        values = (
            "",
            "plain",
            "it's",
            "''",
            "$HOME `id` ; | & * ? ~ # !",
            '"double" \\back\\slash',
            "line1\nline2",
            "名前 é",
        )
        for value in values:
            with self.subTest(value=value):
                self.assertEqual(self._echo_via_sh("VAR_X", value), value)


if __name__ == "__main__":
    unittest.main()
