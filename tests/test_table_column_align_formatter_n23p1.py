import unittest

from repo_ready.table_column_align_formatter_n23p1 import (
    TableFormatError,
    format_table,
    is_numeric,
)


class TestFormat(unittest.TestCase):
    def test_ascii_auto(self) -> None:
        out = format_table(["name", "n"], [["a", 5], ["bcd", 120]])
        self.assertEqual(
            out,
            "\n".join(
                [
                    "+------+-----+",
                    "| name |   n |",
                    "+------+-----+",
                    "| a    |   5 |",
                    "| bcd  | 120 |",
                    "+------+-----+",
                ]
            ),
        )

    def test_markdown(self) -> None:
        out = format_table(["name", "n"], [["a", 5]], style="markdown")
        self.assertEqual(
            out, "| name |   n |\n| :--- | --: |\n| a    |   5 |"
        )

    def test_explicit_align(self) -> None:
        out = format_table(["x"], [["ab"], ["c"]], align="right")
        self.assertIn("|  c |", out)
        out = format_table(["x"], [[1], [22]], align=["left"])
        self.assertIn("| 1  |", out)

    def test_pipe_escape_and_none(self) -> None:
        out = format_table(["a", "b"], [["x|y", None]], style="markdown")
        self.assertIn("x\\|y", out)

    def test_empty_rows(self) -> None:
        out = format_table(["a"], [])
        self.assertEqual(out.count("\n"), 3)

    def test_wide_chars(self) -> None:
        lines = format_table(["a"], [["日本"], ["x"]]).split("\n")
        self.assertEqual(lines[3], "| 日本 |")
        self.assertEqual(lines[4], "| x    |")

    def test_deterministic(self) -> None:
        a = format_table(["a", "b"], [[1, "x"]])
        self.assertEqual(a, format_table(["a", "b"], [[1, "x"]]))

    def test_numeric(self) -> None:
        self.assertTrue(is_numeric("1,234.5"))
        self.assertTrue(is_numeric(-3))
        self.assertFalse(is_numeric(True))
        self.assertFalse(is_numeric("nan"))
        self.assertFalse(is_numeric("abc"))
        self.assertFalse(is_numeric(""))

    def test_mixed_column_left(self) -> None:
        out = format_table(["c"], [[1], ["x"]])
        self.assertIn("| 1 ", out)


class TestErrors(unittest.TestCase):
    def test_errors(self) -> None:
        bad = [
            lambda: format_table([], []),
            lambda: format_table("ab", []),
            lambda: format_table([1], []),  # type: ignore[list-item]
            lambda: format_table(["a"], [[1, 2]]),
            lambda: format_table(["a"], ["x"]),
            lambda: format_table(["a"], "x"),
            lambda: format_table(["a"], [], style="html"),
            lambda: format_table(["a"], [], align="center"),
            lambda: format_table(["a"], [], align=["left", "left"]),
            lambda: format_table(["a"], [["x\ny"]]),
            lambda: format_table(["a"], [[object()]]),
            lambda: format_table(["a\t"], []),
        ]
        for fn in bad:
            with self.assertRaises(TableFormatError):
                fn()


if __name__ == "__main__":
    unittest.main()
