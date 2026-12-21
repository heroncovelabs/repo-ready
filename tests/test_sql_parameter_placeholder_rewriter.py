import unittest

from repo_ready.sql_parameter_placeholder_rewriter import (
    STYLES,
    PlaceholderRewrite,
    SqlPlaceholderError,
    rewrite_placeholders,
)


class TestHappyPath(unittest.TestCase):
    def test_format_style_is_default(self) -> None:
        result = rewrite_placeholders("SELECT * FROM repos WHERE id = ? AND kind = ?")
        self.assertEqual(result, PlaceholderRewrite("SELECT * FROM repos WHERE id = %s AND kind = %s", 2))

    def test_numeric_style_numbers_from_one(self) -> None:
        result = rewrite_placeholders("INSERT INTO repos VALUES (?, ?, ?)", style="numeric")
        self.assertEqual(result.sql, "INSERT INTO repos VALUES ($1, $2, $3)")
        self.assertEqual(result.count, 3)

    def test_no_placeholders(self) -> None:
        self.assertEqual(rewrite_placeholders("SELECT 1"), PlaceholderRewrite("SELECT 1", 0))

    def test_empty_statement(self) -> None:
        for style in STYLES:
            self.assertEqual(rewrite_placeholders("", style), PlaceholderRewrite("", 0))

    def test_adjacent_placeholders(self) -> None:
        self.assertEqual(rewrite_placeholders("??", "numeric").sql, "$1$2")


class TestQuotedText(unittest.TestCase):
    def test_single_quoted_string_is_untouched(self) -> None:
        result = rewrite_placeholders("SELECT 'public repo?' WHERE a = ?", "numeric")
        self.assertEqual(result.sql, "SELECT 'public repo?' WHERE a = $1")
        self.assertEqual(result.count, 1)

    def test_doubled_single_quote_stays_inside_string(self) -> None:
        sql = "SELECT 'it''s ? here' , ?"
        self.assertEqual(rewrite_placeholders(sql, "numeric").sql, "SELECT 'it''s ? here' , $1")

    def test_escape_string_backslash_quote(self) -> None:
        sql = r"SELECT E'a\'?b', ?"
        self.assertEqual(rewrite_placeholders(sql, "numeric").sql, r"SELECT E'a\'?b', $1")

    def test_backslash_is_literal_in_plain_string(self) -> None:
        sql = "SELECT 'a\\', ?"
        self.assertEqual(rewrite_placeholders(sql, "numeric").sql, "SELECT 'a\\', $1")

    def test_identifier_ending_in_e_is_not_an_escape_prefix(self) -> None:
        sql = "SELECT name'a\\', ?"
        self.assertEqual(rewrite_placeholders(sql, "numeric").sql, "SELECT name'a\\', $1")

    def test_double_quoted_identifier_is_untouched(self) -> None:
        sql = 'SELECT "private repo?" , "a""?" FROM t WHERE x = ?'
        self.assertEqual(
            rewrite_placeholders(sql, "numeric").sql,
            'SELECT "private repo?" , "a""?" FROM t WHERE x = $1',
        )

    def test_backtick_identifier_is_untouched(self) -> None:
        sql = "SELECT `col?`, `a``?` FROM t WHERE x = ?"
        self.assertEqual(rewrite_placeholders(sql).sql, "SELECT `col?`, `a``?` FROM t WHERE x = %s")

    def test_dollar_quoted_strings_are_untouched(self) -> None:
        sql = "SELECT $$a ? b$$, $body$ ? $$ ? $body$, ?"
        self.assertEqual(
            rewrite_placeholders(sql, "numeric").sql,
            "SELECT $$a ? b$$, $body$ ? $$ ? $body$, $1",
        )

    def test_dollar_inside_identifier_is_not_a_quote(self) -> None:
        sql = "SELECT foo$bar$ FROM t WHERE x = ?"
        self.assertEqual(rewrite_placeholders(sql, "numeric").sql, "SELECT foo$bar$ FROM t WHERE x = $1")


class TestComments(unittest.TestCase):
    def test_line_comment_is_untouched(self) -> None:
        sql = "SELECT ? -- why?\nFROM t WHERE x = ?"
        self.assertEqual(rewrite_placeholders(sql, "numeric").sql, "SELECT $1 -- why?\nFROM t WHERE x = $2")

    def test_line_comment_at_end_of_input(self) -> None:
        self.assertEqual(rewrite_placeholders("SELECT ? -- ok?").sql, "SELECT %s -- ok?")

    def test_block_comment_is_untouched(self) -> None:
        sql = "SELECT /* is it? */ ?"
        self.assertEqual(rewrite_placeholders(sql, "numeric").sql, "SELECT /* is it? */ $1")

    def test_nested_block_comment(self) -> None:
        sql = "SELECT /* outer /* inner? */ still? */ ?"
        self.assertEqual(rewrite_placeholders(sql, "numeric").sql, "SELECT /* outer /* inner? */ still? */ $1")

    def test_quote_inside_comment_does_not_open_string(self) -> None:
        sql = "SELECT ? -- it's\n, ?"
        self.assertEqual(rewrite_placeholders(sql, "numeric").sql, "SELECT $1 -- it's\n, $2")


class TestPercentEscaping(unittest.TestCase):
    def test_format_style_doubles_every_percent(self) -> None:
        sql = "SELECT '50%' , a % 2 FROM t WHERE b LIKE ? -- 10%"
        self.assertEqual(
            rewrite_placeholders(sql).sql,
            "SELECT '50%%' , a %% 2 FROM t WHERE b LIKE %s -- 10%%",
        )

    def test_existing_format_placeholder_is_escaped(self) -> None:
        self.assertEqual(rewrite_placeholders("SELECT '%s', ?").sql, "SELECT '%%s', %s")

    def test_numeric_style_leaves_percent_alone(self) -> None:
        self.assertEqual(rewrite_placeholders("SELECT a % 2, ?", "numeric").sql, "SELECT a % 2, $1")

    def test_format_style_keeps_existing_numeric_placeholders(self) -> None:
        self.assertEqual(rewrite_placeholders("SELECT $1, ?").sql, "SELECT $1, %s")


class TestInvalidInput(unittest.TestCase):
    def test_non_string_sql(self) -> None:
        for value in (None, b"SELECT ?", 42):
            with self.subTest(value=value), self.assertRaises(TypeError):
                rewrite_placeholders(value)  # type: ignore[arg-type]

    def test_unknown_style(self) -> None:
        for style in ("qmark", "", "FORMAT"):
            with self.subTest(style=style), self.assertRaises(ValueError):
                rewrite_placeholders("SELECT ?", style)

    def test_unterminated_quotes(self) -> None:
        cases = {
            "SELECT 'open ?": 7,
            'SELECT "open': 7,
            "SELECT `open": 7,
            "SELECT E'a\\'": 8,
            "SELECT 'it''s": 7,
        }
        for sql, offset in cases.items():
            with self.subTest(sql=sql), self.assertRaises(SqlPlaceholderError) as caught:
                rewrite_placeholders(sql)
            self.assertEqual(caught.exception.offset, offset)

    def test_unterminated_block_comment(self) -> None:
        with self.assertRaises(SqlPlaceholderError) as caught:
            rewrite_placeholders("SELECT ? /* outer /* inner */")
        self.assertEqual(caught.exception.offset, 9)
        self.assertIn("block comment", str(caught.exception))

    def test_unterminated_dollar_quote(self) -> None:
        with self.assertRaises(SqlPlaceholderError) as caught:
            rewrite_placeholders("SELECT $tag$ ? $other$")
        self.assertEqual(caught.exception.offset, 7)

    def test_numeric_rewrite_rejects_existing_numeric_placeholders(self) -> None:
        with self.assertRaises(SqlPlaceholderError) as caught:
            rewrite_placeholders("SELECT $1, ?", "numeric")
        self.assertEqual(caught.exception.offset, 7)

    def test_error_is_a_value_error(self) -> None:
        self.assertTrue(issubclass(SqlPlaceholderError, ValueError))


class TestDeterminism(unittest.TestCase):
    def test_repeated_calls_match(self) -> None:
        sql = "SELECT ?, '?', \"?\", $$?$$ /* ? */ FROM t -- ?\nWHERE a = ? AND b LIKE '%x'"
        for style in STYLES:
            with self.subTest(style=style):
                self.assertEqual(rewrite_placeholders(sql, style), rewrite_placeholders(sql, style))

    def test_count_matches_emitted_placeholders(self) -> None:
        sql = "UPDATE t SET a = ?, b = '?' WHERE c = ? /* ? */"
        result = rewrite_placeholders(sql, "numeric")
        self.assertEqual(result.count, 2)
        self.assertEqual(result.sql, "UPDATE t SET a = $1, b = '?' WHERE c = $2 /* ? */")


if __name__ == "__main__":
    unittest.main()
