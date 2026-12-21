import unittest

from repo_ready import pg_ddl_sql_literal_tokenizer as t


def kinds(sql):
    return [(x.kind, x.text) for x in t.tokenize(sql)]


class TestTokenizer(unittest.TestCase):
    def test_empty(self):
        self.assertEqual(t.tokenize(""), [])

    def test_plain_code(self):
        self.assertEqual(kinds("select 1"), [(t.CODE, "select 1")])

    def test_single_quoted_with_escape(self):
        self.assertEqual(
            kinds("a 'it''s' b"),
            [(t.CODE, "a "), (t.SINGLE_QUOTED, "'it''s'"), (t.CODE, " b")],
        )

    def test_double_quoted(self):
        self.assertEqual(
            kinds('"a""b";'), [(t.DOUBLE_QUOTED, '"a""b"'), (t.CODE, ";")]
        )

    def test_line_comment(self):
        self.assertEqual(
            kinds("a -- x 'y'\nb"),
            [(t.CODE, "a "), (t.LINE_COMMENT, "-- x 'y'\n"), (t.CODE, "b")],
        )

    def test_line_comment_at_eof(self):
        self.assertEqual(kinds("-- hi"), [(t.LINE_COMMENT, "-- hi")])

    def test_nested_block_comment(self):
        self.assertEqual(
            kinds("a /* x /* y */ z */ b"),
            [(t.CODE, "a "), (t.BLOCK_COMMENT, "/* x /* y */ z */"), (t.CODE, " b")],
        )

    def test_unterminated_block_comment(self):
        tok = t.tokenize("a /* x")[1]
        self.assertEqual(tok.kind, t.BLOCK_COMMENT)
        self.assertFalse(tok.terminated)

    def test_unterminated_string(self):
        tok = t.tokenize("x 'abc")[1]
        self.assertEqual((tok.kind, tok.terminated), (t.SINGLE_QUOTED, False))

    def test_unterminated_double(self):
        self.assertFalse(t.tokenize('"abc')[0].terminated)

    def test_dollar_untagged(self):
        self.assertEqual(
            kinds("as $$ ; 'x $$ end"),
            [(t.CODE, "as "), (t.DOLLAR_QUOTED, "$$ ; 'x $$"), (t.CODE, " end")],
        )

    def test_dollar_tagged(self):
        self.assertEqual(
            kinds("$fn$ select $$a$$ $fn$;"),
            [(t.DOLLAR_QUOTED, "$fn$ select $$a$$ $fn$"), (t.CODE, ";")],
        )

    def test_dollar_unterminated(self):
        tok = t.tokenize("$a$ open")[0]
        self.assertEqual((tok.kind, tok.terminated), (t.DOLLAR_QUOTED, False))

    def test_positional_param_is_code(self):
        self.assertEqual(kinds("select $1, $2"), [(t.CODE, "select $1, $2")])

    def test_dollar_inside_identifier_is_code(self):
        self.assertEqual(kinds("a$b$ c"), [(t.CODE, "a$b$ c")])

    def test_comment_markers_inside_strings(self):
        self.assertEqual(
            kinds("'--' '/*'"),
            [(t.SINGLE_QUOTED, "'--'"), (t.CODE, " "), (t.SINGLE_QUOTED, "'/*'")],
        )

    def test_quotes_inside_comments(self):
        self.assertEqual(kinds("/* ' */x"), [(t.BLOCK_COMMENT, "/* ' */"), (t.CODE, "x")])

    def test_escape_string_backslash(self):
        self.assertEqual(
            kinds(r"select E'a\'b' c"),
            [(t.CODE, "select "), (t.SINGLE_QUOTED, r"E'a\'b'"), (t.CODE, " c")],
        )

    def test_plain_string_backslash_not_escape(self):
        self.assertEqual(
            kinds(r"'a\' b"), [(t.SINGLE_QUOTED, r"'a\'"), (t.CODE, " b")]
        )

    def test_e_suffix_of_identifier_not_escape_prefix(self):
        self.assertEqual(kinds(r"name'a\'"), [(t.CODE, "name"), (t.SINGLE_QUOTED, r"'a\'")])

    def test_contiguous_and_round_trip(self):
        s = "create function f() as $b$ 'x' $b$; -- c\n/* d */ \"q\" 'r'"
        toks = t.tokenize(s)
        self.assertEqual("".join(x.text for x in toks), s)
        pos = 0
        for x in toks:
            self.assertEqual(x.start, pos)
            pos = x.end
        self.assertEqual(pos, len(s))

    def test_deterministic(self):
        s = "a 'b' $$c$$ -- d"
        self.assertEqual(t.tokenize(s), t.tokenize(s))

    def test_mask_non_code(self):
        s = "a 'b\nc' d"
        m = t.mask_non_code(s)
        self.assertEqual(len(m), len(s))
        self.assertEqual(m, "a   \n   d")

    def test_code_only(self):
        self.assertEqual(t.code_only("a 'b' c"), "a   c")

    def test_split_statements(self):
        s = (
            "create table a(x text default ';'); -- ; \n"
            "create function f() as $$ a; b; $$;\nselect 1"
        )
        parts = t.split_statements(s)
        self.assertEqual(len(parts), 3)
        self.assertEqual(parts[0], "create table a(x text default ';');")
        self.assertTrue(parts[1].endswith("$$ a; b; $$;"))
        self.assertEqual(parts[2].strip(), "select 1")

    def test_split_statements_trailing_whitespace_dropped(self):
        self.assertEqual(t.split_statements("select 1;  \n"), ["select 1;"])


if __name__ == "__main__":
    unittest.main()
