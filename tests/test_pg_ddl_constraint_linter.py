import unittest

from repo_ready.pg_ddl_constraint_linter import (
    BTREE_KEY_LIMIT,
    RULES,
    DdlLintFinding,
    lint_ddl,
    lint_ddl_files,
)


def summary(sql: str) -> list[tuple[str, str]]:
    return [(finding.rule, finding.severity) for finding in lint_ddl("s.sql", sql)]


def messages(sql: str) -> list[str]:
    return [finding.message for finding in lint_ddl("s.sql", sql)]


NULLABLE = ("missing_not_null", "warning")
TOO_LARGE = ("unsafe_btree_key", "error")
UNBOUNDED = ("unsafe_btree_key", "warning")
VOLATILE = ("volatile_index_expression", "error")


class TestMissingNotNull(unittest.TestCase):
    def test_reports_column_with_its_line(self) -> None:
        sql = "CREATE TABLE users (\n  id bigint PRIMARY KEY,\n  email text\n);"
        self.assertEqual(
            lint_ddl("s.sql", sql),
            [
                DdlLintFinding(
                    "s.sql",
                    3,
                    "missing_not_null",
                    "warning",
                    "column users.email is missing NOT NULL (declare NULL if intended)",
                )
            ],
        )

    def test_decided_columns_are_clean(self) -> None:
        sql = """
        CREATE TABLE IF NOT EXISTS public.t (
            a serial, b int GENERATED ALWAYS AS IDENTITY, c text NOT NULL, d text NULL,
            e int, f int, PRIMARY KEY (e, f), CHECK (a > 0), LIKE other
        );
        """
        self.assertEqual(lint_ddl("s.sql", sql), [])

    def test_null_in_other_clauses_is_not_a_decision(self) -> None:
        sql = """
        CREATE TABLE t (
            a text DEFAULT NULL,
            b int REFERENCES u (id) ON DELETE SET NULL,
            c int CHECK (c IS NOT NULL)
        );
        """
        self.assertEqual(summary(sql), [NULLABLE] * 3)

    def test_later_alter_statements_change_nullability(self) -> None:
        sql = """
        CREATE TABLE t (a int, b int, c int NOT NULL);
        ALTER TABLE ONLY public.t ALTER COLUMN a SET NOT NULL, ADD PRIMARY KEY (b);
        ALTER TABLE t ALTER c DROP NOT NULL;
        """
        findings = lint_ddl("s.sql", sql)
        self.assertEqual([(f.line, f.message.split()[1]) for f in findings], [(4, "t.c")])

    def test_add_column_and_drop(self) -> None:
        self.assertEqual(summary("ALTER TABLE t ADD COLUMN IF NOT EXISTS a int;"), [NULLABLE])
        self.assertEqual(summary("ALTER TABLE t ADD a int; ALTER TABLE t DROP COLUMN a;"), [])
        self.assertEqual(summary("CREATE TABLE t (a int); DROP TABLE IF EXISTS t;"), [])


class TestBtreeKeySize(unittest.TestCase):
    def test_varchar_boundary(self) -> None:
        self.assertEqual(BTREE_KEY_LIMIT, 2704)
        self.assertEqual(summary("CREATE TABLE t (a varchar(675) PRIMARY KEY);"), [])
        self.assertEqual(
            messages("CREATE TABLE t (a varchar(676) PRIMARY KEY);"),
            ["primary key on t(a) can need 2708 bytes, over the 2704 byte B-tree limit"],
        )

    def test_composite_and_include_columns_are_summed(self) -> None:
        table = "CREATE TABLE t (a char(400) NOT NULL, b character varying(400) NOT NULL);"
        self.assertEqual(summary(table + "CREATE INDEX i ON t (a);"), [])
        self.assertEqual(summary(table + "CREATE INDEX i ON t (a, b DESC NULLS LAST);"), [TOO_LARGE])
        self.assertEqual(summary(table + "CREATE INDEX i ON t (a) INCLUDE (b);"), [TOO_LARGE])
        self.assertEqual(summary(table + "ALTER TABLE t ADD CONSTRAINT u UNIQUE (a, b);"), [TOO_LARGE])

    def test_unbounded_types_warn(self) -> None:
        for column_type in ("text", "varchar", "bytea", "jsonb", "numeric", "int[]", "bigint ARRAY"):
            with self.subTest(column_type=column_type):
                self.assertEqual(summary(f"CREATE TABLE t (a {column_type} NOT NULL UNIQUE);"), [UNBOUNDED])

    def test_fixed_and_unknown_types_are_safe(self) -> None:
        sql = """
        CREATE TABLE t (
            a uuid NOT NULL, b timestamp(3) with time zone NOT NULL, c numeric(12, 2) NOT NULL,
            d mood NOT NULL, e double precision NOT NULL, UNIQUE (a, b, c, d, e)
        );
        """
        self.assertEqual(lint_ddl("s.sql", sql), [])

    def test_only_btree_indexes_are_sized(self) -> None:
        table = "CREATE TABLE t (a text NOT NULL);"
        for method in ("hash", "gin", "gist", "brin"):
            with self.subTest(method=method):
                self.assertEqual(summary(f"{table} CREATE INDEX ON t USING {method} (a);"), [])
        self.assertEqual(summary(f"{table} CREATE INDEX ON t USING BTREE (a);"), [UNBOUNDED])

    def test_expression_keys(self) -> None:
        table = "CREATE TABLE t (a text NOT NULL);"
        for expression in ("md5(a)", "left(a, 100)", "(substr(a, 1, 100))", "custom(a)"):
            with self.subTest(expression=expression):
                self.assertEqual(summary(f"{table} CREATE INDEX ON t ({expression});"), [])
        self.assertEqual(summary(f"{table} CREATE INDEX ON t (lower(a));"), [UNBOUNDED])
        self.assertEqual(summary(f"{table} CREATE INDEX ON t (left(a, 1000));"), [TOO_LARGE])

    def test_type_change_and_dropped_index(self) -> None:
        sql = "CREATE TABLE t (a text NOT NULL); CREATE INDEX i ON t (a);"
        self.assertEqual(summary(sql + "ALTER TABLE t ALTER COLUMN a TYPE varchar(50);"), [])
        self.assertEqual(summary(sql + "DROP INDEX CONCURRENTLY IF EXISTS i;"), [])


class TestVolatileIndexExpression(unittest.TestCase):
    def test_builtin_in_expression_and_predicate(self) -> None:
        self.assertEqual(
            messages("CREATE INDEX i ON t ((created < now())) WHERE expires > CURRENT_TIMESTAMP;"),
            [
                "index i on t uses non-immutable CURRENT_TIMESTAMP",
                "index i on t uses non-immutable now()",
            ],
        )
        self.assertEqual(summary("CREATE UNIQUE INDEX ON t (pg_catalog.random());"), [VOLATILE])

    def test_immutable_expressions_and_lookalikes_are_clean(self) -> None:
        sql = """
        CREATE INDEX a ON t (lower(email), (price * 2));
        CREATE INDEX b ON t (now, "current_date") WHERE note <> 'now() random()';
        CREATE INDEX c ON t (id) WITH (fillfactor = 70) WHERE deleted_at IS NULL;
        """
        self.assertEqual(lint_ddl("s.sql", sql), [])

    def test_declared_function_volatility(self) -> None:
        create = "CREATE OR REPLACE FUNCTION f(x int) RETURNS int LANGUAGE sql {} AS $$ SELECT x $$;"
        index = "CREATE INDEX ON t (f(a));"
        self.assertEqual(summary(create.format("") + index), [VOLATILE])
        self.assertEqual(summary(create.format("STABLE") + index), [VOLATILE])
        self.assertEqual(summary(create.format("IMMUTABLE") + index), [])
        self.assertEqual(summary(create.format("") + "ALTER FUNCTION f(int) IMMUTABLE;" + index), [])


class TestLexingAndOrdering(unittest.TestCase):
    def test_comments_and_literals_are_ignored(self) -> None:
        sql = r"""
        -- CREATE TABLE a (x int);
        /* outer /* nested */ CREATE TABLE b (x int); */
        INSERT INTO log VALUES ('CREATE TABLE c (x int);', E'it\'s; CREATE TABLE d (x int);');
        DO $body$ BEGIN CREATE TABLE e (x int); END $body$;
        """
        self.assertEqual(lint_ddl("s.sql", sql), [])

    def test_quoted_identifiers_keep_case(self) -> None:
        self.assertIn("column Ab.C d is", messages('CREATE TABLE "Ab" ("C d" int);')[0])

    def test_incomplete_input_does_not_crash(self) -> None:
        for sql in ("", ";;", "CREATE TABLE t (a", "CREATE INDEX ON", "ALTER TABLE t ADD", "SELECT '", "/*"):
            with self.subTest(sql=sql):
                lint_ddl("s.sql", sql)

    def test_files_are_one_history_in_sorted_order(self) -> None:
        files = {
            "2.sql": "CREATE INDEX i ON t (a) WHERE b > now();",
            "1.sql": "CREATE TABLE t (a text, b timestamptz NOT NULL);",
        }
        findings = lint_ddl_files(files)
        self.assertEqual(
            [(f.file, f.rule) for f in findings],
            [("1.sql", "missing_not_null"), ("2.sql", "unsafe_btree_key"), ("2.sql", "volatile_index_expression")],
        )
        self.assertEqual(findings, lint_ddl_files(dict(reversed(files.items()))))
        self.assertEqual(lint_ddl_files({}), [])

    def test_to_dict_and_rule_catalogue(self) -> None:
        finding = DdlLintFinding("s.sql", 1, RULES[0], "warning", "m")
        self.assertEqual(
            finding.to_dict(),
            {"file": "s.sql", "line": 1, "rule": "missing_not_null", "severity": "warning", "message": "m"},
        )
        self.assertEqual(len(RULES), 3)


if __name__ == "__main__":
    unittest.main()
