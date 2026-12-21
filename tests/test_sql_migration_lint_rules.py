"""Unit tests for repo_ready.sql_migration_lint_rules."""

from __future__ import annotations

import json
import unittest

from repo_ready.sql_migration_lint_rules import (
    DIALECTS,
    SqlLintFinding,
    lint_sql_migration,
)


def codes(findings: list[SqlLintFinding]) -> list[str]:
    return [finding.code for finding in findings]


class TestCleanMigrations(unittest.TestCase):
    def test_empty_and_comment_only_scripts_have_no_findings(self) -> None:
        for dialect in DIALECTS:
            self.assertEqual(lint_sql_migration("", dialect), [])
            self.assertEqual(lint_sql_migration(" ;\n; -- note\n/* block */", dialect), [])

    def test_guarded_postgresql_migration_is_clean(self) -> None:
        sql = """
            CREATE SCHEMA IF NOT EXISTS billing;
            CREATE EXTENSION IF NOT EXISTS pgcrypto;
            CREATE TABLE IF NOT EXISTS billing.invoices (id bigint PRIMARY KEY);
            CREATE UNLOGGED TABLE IF NOT EXISTS scratch (id int);
            CREATE UNIQUE INDEX CONCURRENTLY IF NOT EXISTS invoices_id ON billing.invoices (id);
            CREATE SEQUENCE IF NOT EXISTS invoice_seq;
            ALTER TABLE billing.invoices ADD COLUMN note text DEFAULT 'n/a';
            ALTER TABLE billing.invoices ADD COLUMN created_at timestamptz DEFAULT now();
            ALTER TABLE billing.invoices ALTER COLUMN note SET DEFAULT 'none';
            ALTER TABLE billing.invoices ADD CONSTRAINT note_len CHECK (length(note) < 99);
            DROP TABLE IF EXISTS billing.legacy;
            INSERT INTO billing.invoices (id) VALUES (1);
        """
        self.assertEqual(lint_sql_migration(sql, "postgresql"), [])

    def test_guarded_sqlite_migration_is_clean(self) -> None:
        sql = """
            CREATE TABLE IF NOT EXISTS users (id INTEGER PRIMARY KEY, name TEXT);
            CREATE TEMP TABLE IF NOT EXISTS scratch (id INTEGER);
            CREATE VIRTUAL TABLE IF NOT EXISTS docs USING fts5(body);
            CREATE UNIQUE INDEX IF NOT EXISTS users_name ON users (name);
            CREATE VIEW IF NOT EXISTS named AS SELECT name FROM users;
            ALTER TABLE users ADD COLUMN email TEXT;
            ALTER TABLE users RENAME COLUMN email TO mail;
            ALTER TABLE users RENAME TO members;
            DROP TABLE IF EXISTS old_users;
        """
        self.assertEqual(lint_sql_migration(sql, "sqlite"), [])

    def test_default_dialect_is_postgresql(self) -> None:
        sql = "ALTER TABLE t ALTER COLUMN c TYPE bigint;"
        self.assertEqual(lint_sql_migration(sql), lint_sql_migration(sql, "postgresql"))
        self.assertEqual(codes(lint_sql_migration(sql)), ["table-rewriting-alter"])


class TestUnguardedDropTable(unittest.TestCase):
    def test_drop_table_without_if_exists_is_an_error(self) -> None:
        for dialect in DIALECTS:
            findings = lint_sql_migration("drop   table\n  users;", dialect)
            self.assertEqual(
                findings,
                [
                    SqlLintFinding(
                        code="unguarded-drop-table",
                        severity="error",
                        statement=1,
                        line=1,
                        message="DROP TABLE without IF EXISTS fails when the table is absent",
                    )
                ],
            )

    def test_drop_of_other_objects_is_not_flagged(self) -> None:
        sql = "DROP INDEX users_name; DROP VIEW v; ALTER TABLE t DROP COLUMN IF EXISTS c;"
        self.assertEqual(lint_sql_migration(sql, "postgresql"), [])

    def test_drop_table_inside_string_or_comment_is_ignored(self) -> None:
        sql = (
            "-- DROP TABLE users;\n"
            "/* DROP TABLE users; */\n"
            "INSERT INTO audit (note) VALUES ('DROP TABLE users; done');\n"
        )
        for dialect in DIALECTS:
            self.assertEqual(lint_sql_migration(sql, dialect), [])


class TestMissingIfNotExists(unittest.TestCase):
    def test_postgresql_object_kinds(self) -> None:
        sql = """
            CREATE TABLE a (id int);
            CREATE TEMPORARY TABLE b (id int);
            CREATE GLOBAL TEMP TABLE c (id int);
            CREATE INDEX a_id ON a (id);
            CREATE UNIQUE INDEX CONCURRENTLY a_uid ON a (id);
            CREATE SEQUENCE s;
            CREATE SCHEMA app;
            CREATE EXTENSION citext;
        """
        findings = lint_sql_migration(sql, "postgresql")
        self.assertEqual(codes(findings), ["missing-if-not-exists"] * 8)
        self.assertEqual({finding.severity for finding in findings}, {"warning"})
        self.assertEqual([finding.statement for finding in findings], list(range(1, 9)))
        self.assertEqual([finding.line for finding in findings], list(range(2, 10)))
        self.assertIn("CREATE INDEX", findings[3].message)
        self.assertIn("CREATE EXTENSION", findings[7].message)

    def test_sqlite_object_kinds(self) -> None:
        sql = (
            "CREATE TABLE a (id INTEGER);\n"
            "CREATE VIRTUAL TABLE d USING fts5(body);\n"
            "CREATE UNIQUE INDEX a_id ON a (id);\n"
            "CREATE TEMP VIEW v AS SELECT id FROM a;\n"
            "CREATE TRIGGER t AFTER INSERT ON a BEGIN\n"
            "  UPDATE a SET id = CASE WHEN id < 0 THEN 0 ELSE id END;\n"
            "  DELETE FROM a WHERE id = 0;\n"
            "END;\n"
            "CREATE TRIGGER IF NOT EXISTS u AFTER DELETE ON a BEGIN SELECT 1; END;\n"
        )
        findings = lint_sql_migration(sql, "sqlite")
        self.assertEqual(codes(findings), ["missing-if-not-exists"] * 5)
        self.assertEqual([finding.line for finding in findings], [1, 2, 3, 4, 5])
        self.assertIn("CREATE TRIGGER", findings[4].message)

    def test_dialect_specific_kinds_are_not_cross_flagged(self) -> None:
        self.assertEqual(lint_sql_migration("CREATE VIEW v AS SELECT 1;", "postgresql"), [])
        self.assertEqual(lint_sql_migration("CREATE SCHEMA app;", "sqlite"), [])

    def test_create_or_replace_and_other_statements_are_ignored(self) -> None:
        sql = "CREATE OR REPLACE VIEW v AS SELECT 1; CREATE ROLE reader; SELECT 'CREATE TABLE x';"
        self.assertEqual(lint_sql_migration(sql, "postgresql"), [])


class TestPostgresqlTableRewrites(unittest.TestCase):
    def assert_rewrite(self, sql: str, fragment: str) -> None:
        findings = lint_sql_migration(sql, "postgresql")
        self.assertEqual(codes(findings), ["table-rewriting-alter"], sql)
        self.assertEqual(findings[0].severity, "warning")
        self.assertIn(fragment, findings[0].message)

    def test_column_type_change(self) -> None:
        self.assert_rewrite("ALTER TABLE t ALTER COLUMN c TYPE bigint;", "column type")
        self.assert_rewrite("ALTER TABLE ONLY s.t ALTER c SET DATA TYPE text;", "column type")
        self.assert_rewrite('ALTER TABLE IF EXISTS "My Table" ALTER COLUMN "a b" TYPE int;', "column type")

    def test_add_column_with_volatile_default(self) -> None:
        self.assert_rewrite(
            "ALTER TABLE t ADD COLUMN id uuid DEFAULT gen_random_uuid();", "volatile default"
        )
        self.assert_rewrite(
            "ALTER TABLE t ADD seen timestamptz NOT NULL DEFAULT clock_timestamp ();",
            "volatile default",
        )

    def test_add_serial_and_generated_columns(self) -> None:
        self.assert_rewrite("ALTER TABLE t ADD COLUMN n bigserial;", "serial column")
        self.assert_rewrite(
            "ALTER TABLE t ADD COLUMN IF NOT EXISTS n int GENERATED ALWAYS AS IDENTITY;",
            "generated column",
        )
        self.assert_rewrite(
            "ALTER TABLE t ADD COLUMN total int GENERATED ALWAYS AS (a + b) STORED;",
            "generated column",
        )

    def test_persistence_and_access_method_changes(self) -> None:
        self.assert_rewrite("ALTER TABLE t SET LOGGED;", "persistence")
        self.assert_rewrite("ALTER TABLE t SET UNLOGGED;", "persistence")
        self.assert_rewrite("ALTER TABLE t SET ACCESS METHOD heap;", "access method")

    def test_each_comma_separated_action_is_checked(self) -> None:
        sql = (
            "ALTER TABLE t ADD COLUMN a numeric(10, 2) DEFAULT 0,"
            " ALTER COLUMN b TYPE bigint, ADD COLUMN c uuid DEFAULT gen_random_uuid(),"
            " ALTER COLUMN d SET NOT NULL;"
        )
        findings = lint_sql_migration(sql, "postgresql")
        self.assertEqual(codes(findings), ["table-rewriting-alter"] * 2)
        self.assertIn("column type", findings[0].message)
        self.assertIn("volatile default", findings[1].message)

    def test_cheap_alters_are_not_flagged(self) -> None:
        sql = """
            ALTER TABLE t ADD COLUMN flag boolean NOT NULL DEFAULT false;
            ALTER TABLE t ADD CONSTRAINT fk FOREIGN KEY (a) REFERENCES u (id) NOT VALID;
            ALTER TABLE t DROP COLUMN legacy;
            ALTER TABLE t RENAME COLUMN a TO b;
            ALTER TABLE t ALTER COLUMN b DROP DEFAULT;
            ALTER TABLE t ADD COLUMN note text DEFAULT 'random()';
            ALTER INDEX i RENAME TO j;
        """
        self.assertEqual(lint_sql_migration(sql, "postgresql"), [])


class TestSqliteTableRewrites(unittest.TestCase):
    def test_drop_column_rewrites_the_table(self) -> None:
        for sql in ("ALTER TABLE t DROP COLUMN c;", "ALTER TABLE `t` DROP c;"):
            findings = lint_sql_migration(sql, "sqlite")
            self.assertEqual(codes(findings), ["table-rewriting-alter"])
            self.assertEqual(findings[0].severity, "warning")
            self.assertIn("dropping a column", findings[0].message)

    def test_unsupported_actions_are_errors(self) -> None:
        statements = [
            "ALTER TABLE t ALTER COLUMN c TYPE INTEGER;",
            "ALTER TABLE [main].[t] ADD CONSTRAINT u UNIQUE (c);",
            "ALTER TABLE t DROP CONSTRAINT u;",
            "ALTER TABLE t ADD PRIMARY KEY (c);",
        ]
        for sql in statements:
            findings = lint_sql_migration(sql, "sqlite")
            self.assertEqual(codes(findings), ["table-rewriting-alter"], sql)
            self.assertEqual(findings[0].severity, "error")
            self.assertIn("must be rebuilt", findings[0].message)


class TestLexing(unittest.TestCase):
    def test_statement_index_and_line_skip_leading_comments(self) -> None:
        sql = "SELECT 1;\n\n-- note\n/* multi\nline */\n  DROP TABLE t;"
        findings = lint_sql_migration(sql, "postgresql")
        self.assertEqual([(f.statement, f.line) for f in findings], [(2, 6)])

    def test_multiline_strings_advance_line_numbers(self) -> None:
        sql = "INSERT INTO t VALUES ('a\nb\nc');\nDROP TABLE t"
        self.assertEqual(lint_sql_migration(sql, "sqlite")[0].line, 4)

    def test_postgresql_dollar_quoted_bodies_are_opaque(self) -> None:
        sql = """
            CREATE OR REPLACE FUNCTION f() RETURNS void AS $body$
            BEGIN
                DROP TABLE scratch;
                CREATE TABLE scratch (id int);
            END;
            $body$ LANGUAGE plpgsql;
            DO $$ BEGIN DROP TABLE x; END $$;
        """
        self.assertEqual(lint_sql_migration(sql, "postgresql"), [])

    def test_postgresql_escape_strings_and_nested_comments(self) -> None:
        sql = (
            "INSERT INTO t VALUES (E'it\\'s; DROP TABLE t');\n"
            "/* outer /* inner */ DROP TABLE t; */\n"
            "SELECT a$b$c FROM t;\n"
            "DROP TABLE u;"
        )
        findings = lint_sql_migration(sql, "postgresql")
        self.assertEqual([(f.code, f.statement, f.line) for f in findings], [
            ("unguarded-drop-table", 3, 4),
        ])

    def test_quoted_identifiers_with_semicolons_and_doubled_quotes(self) -> None:
        sql = 'CREATE TABLE IF NOT EXISTS "odd;""name" (id int); DROP TABLE IF EXISTS "odd;""name";'
        self.assertEqual(lint_sql_migration(sql, "postgresql"), [])

    def test_unterminated_tokens_raise_value_error(self) -> None:
        cases = [
            ("SELECT 'open", "postgresql"),
            ('SELECT "open', "sqlite"),
            ("SELECT [open", "sqlite"),
            ("SELECT 1 /* open", "postgresql"),
            ("/* outer /* inner */", "postgresql"),
            ("DO $tag$ BEGIN END $other$", "postgresql"),
        ]
        for sql, dialect in cases:
            with self.assertRaises(ValueError, msg=sql) as ctx:
                lint_sql_migration(sql, dialect)
            self.assertNotIn("open", str(ctx.exception))

    def test_sqlite_has_no_dollar_quoting(self) -> None:
        sql = "SELECT $$;\nDROP TABLE t;"
        self.assertEqual(codes(lint_sql_migration(sql, "sqlite")), ["unguarded-drop-table"])


class TestInvalidInput(unittest.TestCase):
    def test_non_string_sql_raises_type_error(self) -> None:
        for value in (None, 1, b"DROP TABLE t", ["DROP TABLE t"]):
            with self.assertRaises(TypeError):
                lint_sql_migration(value, "postgresql")  # type: ignore[arg-type]

    def test_non_string_dialect_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            lint_sql_migration("SELECT 1", None)  # type: ignore[arg-type]

    def test_unknown_dialect_raises_value_error(self) -> None:
        for dialect in ("mysql", "PostgreSQL", ""):
            with self.assertRaises(ValueError):
                lint_sql_migration("SELECT 1", dialect)


class TestOutput(unittest.TestCase):
    def test_findings_are_deterministic_and_json_ready(self) -> None:
        sql = "CREATE TABLE a (id int);\nALTER TABLE a ALTER COLUMN id TYPE bigint;\nDROP TABLE a;"
        first = lint_sql_migration(sql, "postgresql")
        self.assertEqual(first, lint_sql_migration(sql, "postgresql"))
        payload = [finding.to_dict() for finding in first]
        self.assertEqual(
            [(item["code"], item["severity"], item["statement"], item["line"]) for item in payload],
            [
                ("missing-if-not-exists", "warning", 1, 1),
                ("table-rewriting-alter", "warning", 2, 2),
                ("unguarded-drop-table", "error", 3, 3),
            ],
        )
        self.assertEqual(json.loads(json.dumps(payload)), payload)

    def test_findings_are_immutable(self) -> None:
        finding = lint_sql_migration("DROP TABLE t;", "sqlite")[0]
        with self.assertRaises(AttributeError):
            finding.code = "other"  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
