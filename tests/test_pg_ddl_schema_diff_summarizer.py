import unittest

from repo_ready.pg_ddl_schema_diff_summarizer import (
    CHANGE_KINDS,
    Column,
    Constraint,
    SchemaChange,
    diff_table_definitions,
    parse_table_definition,
    summarize_changes,
)


def _table(body, name="t"):
    return f"CREATE TABLE {name} ({body});"


def _diff(before, after):
    return [
        (c.kind, c.target, c.before, c.after)
        for c in diff_table_definitions(_table(before), _table(after))
    ]


class TestParsing(unittest.TestCase):
    def test_columns_and_constraints(self) -> None:
        table = parse_table_definition(
            """
            CREATE TABLE IF NOT EXISTS public.orders (
                id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY, -- key
                code VARCHAR(8) COLLATE "C" NOT NULL,
                total numeric(10, 2) DEFAULT 0 NOT NULL CHECK (total >= 0),
                owner_id int REFERENCES users (id) ON DELETE SET NULL,
                CONSTRAINT orders_code_key UNIQUE (code)
            );
            """
        )
        self.assertEqual(table.name, "public.orders")
        self.assertEqual(
            table.columns,
            (
                Column("id", "bigint", False, generated="always as identity"),
                Column("code", "character varying(8)", False, collation='"C"'),
                Column("total", "numeric(10, 2)", False, default="0"),
                Column("owner_id", "integer"),
            ),
        )
        self.assertEqual(
            table.constraints,
            (
                Constraint(None, "check", "check (total >= 0)"),
                Constraint(
                    None,
                    "foreign key",
                    "foreign key (owner_id) references users(id) on delete set null",
                ),
                Constraint(None, "primary key", "primary key (id)"),
                Constraint("orders_code_key", "unique", "unique (code)"),
            ),
        )

    def test_default_expressions_end_at_the_next_clause(self) -> None:
        cases = {
            "a text DEFAULT 'x, NOT NULL' NOT NULL": "'x, NOT NULL'",
            "a text DEFAULT NULL::character varying NOT NULL": "null::character varying",
            "a bool DEFAULT (1 IS NOT NULL) NOT NULL": "(1 is not null)",
            "a bool DEFAULT 1 IS NOT NULL NOT NULL": "1 is not null",
            "a int DEFAULT CASE WHEN true THEN 1 ELSE NULL END NOT NULL":
                "case when true then 1 else null end",
            "a int DEFAULT -1 NOT NULL": "-1",
            "a text DEFAULT $q$a)b$q$ NOT NULL": "$q$a)b$q$",
        }
        for body, expected in cases.items():
            with self.subTest(body=body):
                column = parse_table_definition(_table(body)).columns[0]
                self.assertEqual((column.default, column.nullable), (expected, False))

    def test_invalid_or_unsupported_definitions(self) -> None:
        for ddl in (
            "",
            "DROP TABLE t",
            "CREATE TABLE t",
            "CREATE TABLE t (a int",
            "CREATE TABLE t (a int,)",
            "CREATE TABLE t (a)",
            "CREATE TABLE t (a int, a text)",
            "CREATE TABLE t (a int PRIMARY KEY, b int PRIMARY KEY)",
            "CREATE TABLE t (a int, PRIMARY KEY (b))",
            "CREATE TABLE t (a int, CONSTRAINT c CHECK (a > 0), CONSTRAINT c UNIQUE (a))",
            "CREATE TABLE t (LIKE other)",
            "CREATE TABLE t (a int) PARTITION BY RANGE (a)",
            "CREATE TABLE t (a int); CREATE TABLE u (a int);",
            "CREATE TABLE t (a text STORAGE plain)",
            "CREATE TABLE t (a text DEFAULT 'open)",
            "CREATE TABLE t (a int) /* open",
        ):
            with self.subTest(ddl=ddl), self.assertRaises(ValueError):
                parse_table_definition(ddl)

    def test_non_string_input(self) -> None:
        with self.assertRaises(TypeError):
            diff_table_definitions(None, _table("a int"))


class TestEquivalence(unittest.TestCase):
    def assertSame(self, before, after) -> None:
        self.assertEqual(_diff(before, after), [])

    def test_formatting_case_comments_and_quotes(self) -> None:
        self.assertSame(
            "id integer NOT NULL, a int CHECK (a=-1)",
            '/* x /* nested */ */ "id"  INTEGER   not null,\n A INT check ( a = - 1 ) -- y\n',
        )

    def test_type_aliases(self) -> None:
        self.assertSame(
            "a int4, b varchar(3), c timestamptz(3), d timestamp, e bool[], f decimal(4,1)",
            "a integer, b character varying(3), c timestamp(3) with time zone, "
            "d timestamp without time zone, e boolean[], f numeric(4, 1)",
        )

    def test_inline_and_table_level_constraints(self) -> None:
        self.assertSame(
            "a int PRIMARY KEY, b int UNIQUE, c int REFERENCES p(id) DEFERRABLE, "
            "d int CHECK (d > 0)",
            "a int NOT NULL, b int, c int, d int, PRIMARY KEY (a), UNIQUE (b), "
            "FOREIGN KEY (c) REFERENCES p (id) DEFERRABLE, CHECK (d > 0)",
        )

    def test_unnamed_matches_named(self) -> None:
        self.assertSame(
            "a int PRIMARY KEY", "a int, CONSTRAINT t_pkey PRIMARY KEY (a)"
        )

    def test_constraint_order_is_irrelevant(self) -> None:
        self.assertSame(
            "a int, UNIQUE (a), CHECK (a > 0)", "a int, CHECK (a > 0), UNIQUE (a)"
        )


class TestChanges(unittest.TestCase):
    def test_table_rename(self) -> None:
        changes = diff_table_definitions(_table("a int", "x"), _table("a int", '"X"'))
        self.assertEqual(
            changes,
            [SchemaChange("table_renamed", "x", "x", '"X"', 'table x renamed to "X"')],
        )

    def test_added_and_removed_columns(self) -> None:
        self.assertEqual(
            _diff("a int, old text", "a int, new text NOT NULL DEFAULT ''"),
            [
                ("column_added", "new", None, "text not null default ''"),
                ("column_removed", "old", "text", None),
            ],
        )

    def test_column_attribute_changes(self) -> None:
        self.assertEqual(
            _diff(
                "a int DEFAULT 1, g int",
                'a bigint COLLATE "C" NOT NULL, g int GENERATED ALWAYS AS (a * 2) STORED',
            ),
            [
                ("column_type_changed", "a", "integer", "bigint"),
                ("column_nullability_changed", "a", "null", "not null"),
                ("column_default_changed", "a", "1", None),
                ("column_collation_changed", "a", None, '"C"'),
                ("column_generation_changed", "g", None, "always as (a * 2) stored"),
            ],
        )

    def test_string_literal_case_is_significant(self) -> None:
        self.assertEqual(
            _diff("a text DEFAULT 'x'", "a text DEFAULT 'X'"),
            [("column_default_changed", "a", "'x'", "'X'")],
        )

    def test_reorder_ignores_added_columns(self) -> None:
        self.assertEqual(_diff("a int, b int", "z int, a int, b int")[1:], [])
        self.assertEqual(
            _diff("a int, b int", "b int, a int"),
            [("columns_reordered", "t", "a, b", "b, a")],
        )

    def test_constraint_added_removed_changed_and_renamed(self) -> None:
        self.assertEqual(
            _diff(
                "a int, CONSTRAINT c CHECK (a > 0), CONSTRAINT u UNIQUE (a), "
                "CHECK (a < 9)",
                "a int, CONSTRAINT c CHECK (a > 1), CONSTRAINT v UNIQUE (a), "
                "CHECK (a < 10)",
            ),
            [
                ("constraint_added", "check (a < 10)", None, "check (a < 10)"),
                ("constraint_removed", "check (a < 9)", "check (a < 9)", None),
                ("constraint_changed", "c", "check (a > 0)", "check (a > 1)"),
                ("constraint_renamed", "u", "u", "v"),
            ],
        )

    def test_quoted_keyword_column_differs_from_keyword(self) -> None:
        self.assertEqual(
            [c[0] for c in _diff('a text DEFAULT "user"', "a text DEFAULT user")],
            ["column_default_changed"],
        )

    def test_output_is_deterministic_and_sorted(self) -> None:
        before = _table("z int, y int, a int")
        after = _table("a text, z text, b int, c int")
        first = diff_table_definitions(before, after)
        self.assertEqual(first, diff_table_definitions(before, after))
        keys = [(CHANGE_KINDS.index(c.kind), c.target) for c in first]
        self.assertEqual(keys, sorted(keys))


class TestSummary(unittest.TestCase):
    def test_no_changes(self) -> None:
        self.assertEqual(
            summarize_changes([]),
            "No structural changes.\n\nSummary by The Ormas team.\n",
        )

    def test_lines_and_to_dict(self) -> None:
        changes = diff_table_definitions(_table("a int"), _table("a int, b text"))
        self.assertEqual(
            summarize_changes(changes),
            "1 structural change:\n- column b added: text\n\n"
            "Summary by The Ormas team.\n",
        )
        self.assertEqual(
            changes[0].to_dict(),
            {
                "kind": "column_added",
                "target": "b",
                "before": None,
                "after": "text",
                "message": "column b added: text",
            },
        )


if __name__ == "__main__":
    unittest.main()
