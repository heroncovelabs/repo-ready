import subprocess
import unittest

from repo_ready.shell_env_quote_formatter_a23p1_d23m2_022 import (
    EnvFormatError,
    format_export,
    format_exports,
    quote_value,
    validate_env_name,
)


class TestNames(unittest.TestCase):
    def test_valid(self) -> None:
        for n in ("A", "_", "_a1", "PATH", "a_B_9"):
            self.assertEqual(validate_env_name(n), n)

    def test_invalid(self) -> None:
        for n in ("", "1A", "A-B", "A B", "A\n", "é", "A=B", "a.b"):
            with self.assertRaises(EnvFormatError):
                validate_env_name(n)

    def test_non_string(self) -> None:
        with self.assertRaises(EnvFormatError):
            validate_env_name(1)  # type: ignore[arg-type]


class TestQuote(unittest.TestCase):
    def test_basic(self) -> None:
        self.assertEqual(quote_value(""), "''")
        self.assertEqual(quote_value("a b"), "'a b'")
        self.assertEqual(quote_value("$HOME `x` \"y\" \\"), "'$HOME `x` \"y\" \\'")

    def test_single_quote(self) -> None:
        self.assertEqual(quote_value("it's"), "'it'\\''s'")
        self.assertEqual(quote_value("'"), "''\\'''")

    def test_invalid(self) -> None:
        with self.assertRaises(EnvFormatError):
            quote_value("a\x00b")
        with self.assertRaises(EnvFormatError):
            quote_value(None)  # type: ignore[arg-type]

    def test_shell_roundtrip(self) -> None:
        value = "a'b $x\n`c` \"d\"\\"
        out = subprocess.run(
            ["sh", "-c", f"printf %s {quote_value(value)}"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        self.assertEqual(out, value)


class TestExport(unittest.TestCase):
    def test_line(self) -> None:
        self.assertEqual(format_export("FOO", "b'r"), "export FOO='b'\\''r'")

    def test_bad_name(self) -> None:
        with self.assertRaises(EnvFormatError):
            format_export("1X", "v")

    def test_many_sorted_deterministic(self) -> None:
        env = {"B": "2", "A": "1"}
        expected = "export A='1'\nexport B='2'\n"
        self.assertEqual(format_exports(env), expected)
        self.assertEqual(format_exports(dict(reversed(list(env.items())))), expected)

    def test_empty(self) -> None:
        self.assertEqual(format_exports({}), "")

    def test_errors(self) -> None:
        with self.assertRaises(EnvFormatError):
            format_exports({"A-B": "1"})
        with self.assertRaises(EnvFormatError):
            format_exports([("A", "1")])  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
