import unittest

from repo_ready.shell_env_quote_formatter_m23p1 import (
    ShellEnvError,
    format_export,
    format_exports,
    is_valid_posix_name,
    quote_value,
    validate_posix_name,
)


class TestNames(unittest.TestCase):
    def test_valid(self) -> None:
        for n in ("A", "_", "_a1", "PATH", "a_B_9"):
            self.assertTrue(is_valid_posix_name(n))
            self.assertEqual(validate_posix_name(n), n)

    def test_invalid(self) -> None:
        for n in ("", "1A", "A-B", "A B", "A\n", "é", "A=", "a.b", "٣"):
            self.assertFalse(is_valid_posix_name(n))
            with self.assertRaises(ShellEnvError):
                validate_posix_name(n)

    def test_non_str(self) -> None:
        self.assertFalse(is_valid_posix_name(None))
        with self.assertRaises(ShellEnvError):
            validate_posix_name(5)


class TestQuote(unittest.TestCase):
    def test_plain_and_empty(self) -> None:
        self.assertEqual(quote_value("abc"), "'abc'")
        self.assertEqual(quote_value(""), "''")

    def test_special_chars_untouched(self) -> None:
        self.assertEqual(quote_value('$HOME `x` "y" \\ \n'), "'$HOME `x` \"y\" \\ \n'")

    def test_single_quotes(self) -> None:
        self.assertEqual(quote_value("it's"), "'it'\\''s'")
        self.assertEqual(quote_value("'"), "''\\'''")

    def test_errors(self) -> None:
        with self.assertRaises(ShellEnvError):
            quote_value("a\x00b")
        with self.assertRaises(ShellEnvError):
            quote_value(1)  # type: ignore[arg-type]


class TestFormat(unittest.TestCase):
    def test_export(self) -> None:
        self.assertEqual(format_export("A", "b c"), "export A='b c'")

    def test_export_bad_name(self) -> None:
        with self.assertRaises(ShellEnvError):
            format_export("1A", "x")

    def test_exports_sorted_deterministic(self) -> None:
        env = {"B": "2", "A": "it's", "_C": ""}
        out = format_exports(env)
        self.assertEqual(out, "export A='it'\\''s'\nexport B='2'\nexport _C=''\n")
        self.assertEqual(out, format_exports(dict(reversed(list(env.items())))))

    def test_exports_empty(self) -> None:
        self.assertEqual(format_exports({}), "")

    def test_exports_errors(self) -> None:
        with self.assertRaises(ShellEnvError):
            format_exports({"A-B": "x"})
        with self.assertRaises(ShellEnvError):
            format_exports({"A": 1})  # type: ignore[dict-item]
        with self.assertRaises(ShellEnvError):
            format_exports([("A", "x")])  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
