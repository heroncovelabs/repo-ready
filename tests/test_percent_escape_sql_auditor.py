import unittest

from repo_ready.percent_escape_sql_auditor import (
    CONTEXTS,
    RULES,
    SEVERITIES,
    PercentEscapeFinding,
    audit_percent_escapes,
)


def _rules(sql: str, **kwargs: bool) -> list[tuple[str, str]]:
    return [(finding.rule, finding.context) for finding in audit_percent_escapes(sql, **kwargs)]


class TestCleanQueries(unittest.TestCase):
    def test_empty_query(self) -> None:
        self.assertEqual(audit_percent_escapes(""), [])

    def test_placeholders_in_code(self) -> None:
        sql = "SELECT * FROM repos WHERE name = %s AND kind = %(kind)s AND blob = %b AND txt = %t"
        self.assertEqual(audit_percent_escapes(sql), [])

    def test_escaped_percent_everywhere(self) -> None:
        sql = (
            "SELECT id %% 2, 'public repo 50%%', \"rate%%\", E'it''s 10%%', $$ 5%% $$, $fn$ 1%% $fn$ "
            "-- graded 90%%\n/* private repo 1%% /* nested 2%% */ */ FROM t WHERE x = %s"
        )
        self.assertEqual(audit_percent_escapes(sql), [])

    def test_unparameterized_single_percents_are_fine(self) -> None:
        sql = "SELECT 'public repo 50%', id % 2 FROM t WHERE name LIKE 'a%' -- 5%"
        self.assertEqual(audit_percent_escapes(sql, parameterized=False), [])


class TestLiteralRegions(unittest.TestCase):
    def test_single_quote(self) -> None:
        self.assertEqual(
            _rules("SELECT * FROM t WHERE name LIKE 'private repo%' AND id = %s"),
            [("unescaped_percent", "single_quote")],
        )

    def test_double_quote(self) -> None:
        self.assertEqual(_rules('SELECT "pass%" FROM t WHERE id = %s'), [("unescaped_percent", "double_quote")])

    def test_line_comment(self) -> None:
        self.assertEqual(
            _rules("SELECT 1 -- Graded at 90%\nWHERE id = %s"),
            [("unescaped_percent", "line_comment")],
        )

    def test_block_comment(self) -> None:
        self.assertEqual(_rules("SELECT /* 5% */ %s"), [("unescaped_percent", "block_comment")])

    def test_nested_block_comment(self) -> None:
        self.assertEqual(
            _rules("SELECT /* outer /* inner */ still 5% */ id % 2"),
            [("unescaped_percent", "block_comment"), ("invalid_placeholder", "code")],
        )

    def test_anonymous_dollar_quote(self) -> None:
        self.assertEqual(_rules("DO $$ BEGIN RAISE NOTICE '5%'; END $$"), [("unescaped_percent", "dollar_quote")])

    def test_tagged_dollar_quote_ignores_other_tags(self) -> None:
        sql = "CREATE FUNCTION f() RETURNS text AS $body$ SELECT $$x$$ || '%' $body$ LANGUAGE sql"
        self.assertEqual(_rules(sql), [("unescaped_percent", "dollar_quote")])

    def test_quote_inside_dollar_quote_does_not_open_string(self) -> None:
        self.assertEqual(_rules("SELECT $$ it's $$, '%%', %s"), [])

    def test_doubled_quote_stays_in_string(self) -> None:
        self.assertEqual(_rules("SELECT 'it''s 5%'"), [("unescaped_percent", "single_quote")])

    def test_escape_string_backslash_quote(self) -> None:
        self.assertEqual(_rules(r"SELECT E'it\'s 5%' , %s"), [("unescaped_percent", "single_quote")])

    def test_plain_string_backslash_is_not_escape(self) -> None:
        # In a standard string the backslash is literal, so the string ends after it.
        self.assertEqual(_rules(r"SELECT 'a\', id % 2"), [("invalid_placeholder", "code")])

    def test_identifier_ending_in_e_is_not_escape_prefix(self) -> None:
        self.assertEqual(_rules(r"SELECT name'a\', 5"), [])

    def test_placeholder_in_literal(self) -> None:
        self.assertEqual(
            _rules("SELECT 'value %s', '%(name)s', $$ %b $$, '%t'"),
            [
                ("placeholder_in_literal", "single_quote"),
                ("placeholder_in_literal", "single_quote"),
                ("placeholder_in_literal", "dollar_quote"),
                ("placeholder_in_literal", "single_quote"),
            ],
        )

    def test_percent_before_closing_delimiter(self) -> None:
        self.assertEqual(_rules("SELECT '50%'%s"), [("unescaped_percent", "single_quote")])


class TestCodeRegion(unittest.TestCase):
    def test_modulo_operator(self) -> None:
        self.assertEqual(_rules("SELECT id % 2 FROM t WHERE x = %s"), [("invalid_placeholder", "code")])

    def test_unsupported_format_character(self) -> None:
        self.assertEqual(_rules("SELECT %d, %(name)d, %"), [("invalid_placeholder", "code")] * 3)

    def test_positional_dollar_parameter_is_not_dollar_quote(self) -> None:
        self.assertEqual(_rules("SELECT $1, '5%'"), [("unescaped_percent", "single_quote")])

    def test_dollar_inside_identifier_is_not_dollar_quote(self) -> None:
        self.assertEqual(_rules("SELECT a$b$ FROM t WHERE x = %s"), [])


class TestUnterminated(unittest.TestCase):
    def test_unterminated_string(self) -> None:
        self.assertEqual(
            _rules("SELECT 'open 5%"),
            [("unterminated_region", "single_quote"), ("unescaped_percent", "single_quote")],
        )

    def test_unterminated_block_comment(self) -> None:
        self.assertEqual(_rules("SELECT /* a /* b */"), [("unterminated_region", "block_comment")])

    def test_unterminated_dollar_quote(self) -> None:
        self.assertEqual(_rules("SELECT $tag$ body $other$"), [("unterminated_region", "dollar_quote")])

    def test_unterminated_identifier(self) -> None:
        self.assertEqual(_rules('SELECT "col'), [("unterminated_region", "double_quote")])

    def test_line_comment_at_end_of_input_is_terminated(self) -> None:
        self.assertEqual(_rules("SELECT 1 -- note"), [])

    def test_unterminated_reported_without_parameters(self) -> None:
        self.assertEqual(_rules("SELECT 'x", parameterized=False), [("unterminated_region", "single_quote")])


class TestNeedlessEscape(unittest.TestCase):
    def test_double_percent_without_parameters(self) -> None:
        self.assertEqual(
            _rules("SELECT '50%%', id %% 2", parameterized=False),
            [("needless_escape", "single_quote"), ("needless_escape", "code")],
        )

    def test_placeholder_without_parameters_is_ignored(self) -> None:
        self.assertEqual(_rules("SELECT '%s'", parameterized=False), [])


class TestFindingDetails(unittest.TestCase):
    def test_position_snippet_and_message(self) -> None:
        sql = "SELECT 1\n  -- public repo 5%\nFROM t"
        [finding] = audit_percent_escapes(sql)
        self.assertEqual(finding.offset, sql.index("%"))
        self.assertEqual((finding.line, finding.column), (2, 19))
        self.assertEqual(finding.snippet, "%")
        self.assertEqual(finding.severity, "error")
        self.assertIn("line comment", finding.message)
        self.assertIn("'%%'", finding.message)

    def test_placeholder_snippet(self) -> None:
        [finding] = audit_percent_escapes("SELECT '%(repo)s'")
        self.assertEqual(finding.snippet, "%(repo)s")
        self.assertEqual(finding.column, 9)

    def test_needless_escape_severity(self) -> None:
        [finding] = audit_percent_escapes("SELECT 1 %% 2", parameterized=False)
        self.assertEqual((finding.severity, finding.snippet), ("warning", "%%"))

    def test_to_dict(self) -> None:
        [finding] = audit_percent_escapes("SELECT '%'")
        self.assertEqual(
            finding.to_dict(),
            {
                "offset": 8,
                "line": 1,
                "column": 9,
                "rule": "unescaped_percent",
                "severity": "error",
                "context": "single_quote",
                "snippet": "%",
                "message": "literal '%' inside a single quote must be written as '%%'",
            },
        )

    def test_findings_sorted_by_offset(self) -> None:
        findings = audit_percent_escapes("SELECT id % 2, '5%', /* 1% */ $$ %s $$")
        offsets = [finding.offset for finding in findings]
        self.assertEqual(offsets, sorted(offsets))
        self.assertEqual(len(findings), 4)

    def test_deterministic(self) -> None:
        sql = "SELECT '%', \"%\", $$%$$, /* % */ id % 2 -- %"
        self.assertEqual(audit_percent_escapes(sql), audit_percent_escapes(sql))

    def test_finding_is_frozen(self) -> None:
        [finding] = audit_percent_escapes("SELECT '%'")
        self.assertIsInstance(finding, PercentEscapeFinding)
        with self.assertRaises(AttributeError):
            finding.rule = "other"  # type: ignore[misc]

    def test_public_constants(self) -> None:
        self.assertEqual(SEVERITIES, ("error", "warning"))
        self.assertIn("unescaped_percent", RULES)
        self.assertEqual(CONTEXTS[0], "code")


class TestInvalidInput(unittest.TestCase):
    def test_non_string_sql(self) -> None:
        for value in (None, b"SELECT 1", 42, ["SELECT 1"]):
            with self.subTest(value=value), self.assertRaises(TypeError):
                audit_percent_escapes(value)  # type: ignore[arg-type]

    def test_non_bool_parameterized(self) -> None:
        for value in (1, "yes", None):
            with self.subTest(value=value), self.assertRaises(TypeError):
                audit_percent_escapes("SELECT 1", parameterized=value)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
