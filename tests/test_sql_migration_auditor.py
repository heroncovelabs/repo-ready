import unittest

from repo_ready.sql_migration_auditor import (
    RULES,
    SqlAuditFinding,
    audit_migration_directory,
    audit_sql_migration,
)


def rules(findings: list[SqlAuditFinding]) -> list[str]:
    return [finding.rule for finding in findings]


class TestSafeMigrations(unittest.TestCase):
    def test_empty_and_comment_only_text_has_no_findings(self) -> None:
        self.assertEqual(audit_sql_migration("0001.sql", ""), [])
        self.assertEqual(audit_sql_migration("0001.sql", "-- nothing\n/* still\nnothing */\n;;\n"), [])

    def test_fully_guarded_migration_is_clean(self) -> None:
        sql = """
        CREATE TABLE IF NOT EXISTS users (id bigint PRIMARY KEY, email text NOT NULL);
        CREATE TABLE IF NOT EXISTS orders (
            id bigint PRIMARY KEY,
            user_id bigint NOT NULL REFERENCES users (id),
            note text
        );
        CREATE INDEX CONCURRENTLY IF NOT EXISTS orders_user_id_idx ON orders (user_id);
        ALTER TABLE users ADD COLUMN IF NOT EXISTS active boolean NOT NULL DEFAULT true;
        ALTER TABLE users DROP COLUMN IF EXISTS legacy;
        DROP TABLE IF EXISTS old_sessions;
        INSERT INTO users (id, email) VALUES (1, 'a@example.com');
        """
        self.assertEqual(audit_sql_migration("0002.sql", sql), [])


class TestDropRules(unittest.TestCase):
    def test_drop_table_without_guard(self) -> None:
        findings = audit_sql_migration("m.sql", "DROP TABLE Users, \"Audit Log\" CASCADE;")
        self.assertEqual(
            findings,
            [
                SqlAuditFinding(
                    "m.sql", 1, "drop_table", "error", "DROP TABLE users, Audit Log without IF EXISTS guard"
                )
            ],
        )

    def test_drop_table_with_guard_is_allowed(self) -> None:
        self.assertEqual(audit_sql_migration("m.sql", "drop table if exists users;"), [])

    def test_drop_column_without_guard(self) -> None:
        findings = audit_sql_migration("m.sql", "ALTER TABLE users DROP COLUMN email, DROP legacy;")
        self.assertEqual(rules(findings), ["drop_column", "drop_column"])
        self.assertEqual(findings[0].message, "DROP COLUMN users.email without IF EXISTS guard")
        self.assertEqual(findings[1].message, "DROP COLUMN users.legacy without IF EXISTS guard")
        self.assertEqual({finding.severity for finding in findings}, {"error"})

    def test_drop_constraint_is_not_a_column_drop(self) -> None:
        self.assertEqual(audit_sql_migration("m.sql", "ALTER TABLE users DROP CONSTRAINT users_email_key;"), [])


class TestAddColumn(unittest.TestCase):
    def test_not_null_without_default(self) -> None:
        findings = audit_sql_migration("m.sql", "ALTER TABLE users ADD COLUMN IF NOT EXISTS age int NOT NULL;")
        self.assertEqual(rules(findings), ["add_column_not_null"])
        self.assertEqual(findings[0].severity, "error")
        self.assertEqual(findings[0].message, "ADD COLUMN users.age is NOT NULL without a DEFAULT")

    def test_not_null_with_default_is_allowed(self) -> None:
        sql = "ALTER TABLE users ADD COLUMN IF NOT EXISTS age int NOT NULL DEFAULT 0;"
        self.assertEqual(audit_sql_migration("m.sql", sql), [])

    def test_nullable_column_without_if_not_exists_is_non_idempotent(self) -> None:
        findings = audit_sql_migration("m.sql", "ALTER TABLE users ADD nickname text;")
        self.assertEqual(rules(findings), ["non_idempotent_ddl"])
        self.assertEqual(findings[0].severity, "warning")

    def test_column_name_starting_with_keyword_is_still_a_column(self) -> None:
        findings = audit_sql_migration("m.sql", "ALTER TABLE users ADD unique_code text NOT NULL;")
        self.assertEqual(rules(findings), ["add_column_not_null", "non_idempotent_ddl"])

    def test_multiple_actions_in_one_alter(self) -> None:
        sql = "ALTER TABLE t ADD COLUMN IF NOT EXISTS a int NOT NULL, ADD COLUMN IF NOT EXISTS b int;"
        self.assertEqual(rules(audit_sql_migration("m.sql", sql)), ["add_column_not_null"])


class TestCreateIndex(unittest.TestCase):
    def test_index_without_concurrently(self) -> None:
        findings = audit_sql_migration("m.sql", "CREATE UNIQUE INDEX IF NOT EXISTS u_email ON users (email);")
        self.assertEqual(rules(findings), ["create_index_not_concurrent"])
        self.assertEqual(findings[0].severity, "warning")

    def test_unnamed_index_reports_both_rules(self) -> None:
        findings = audit_sql_migration("m.sql", "CREATE INDEX ON public.users USING btree (email);")
        self.assertEqual(rules(findings), ["create_index_not_concurrent", "non_idempotent_ddl"])
        self.assertIn("public.users", findings[0].message)


class TestTruncate(unittest.TestCase):
    def test_truncate_is_reported(self) -> None:
        findings = audit_sql_migration("m.sql", "TRUNCATE TABLE ONLY sessions, tokens RESTART IDENTITY;")
        self.assertEqual(
            findings,
            [SqlAuditFinding("m.sql", 1, "truncate", "error", "TRUNCATE sessions, tokens deletes every row")],
        )

    def test_truncate_inside_string_literal_is_ignored(self) -> None:
        sql = "INSERT INTO log (msg) VALUES ('TRUNCATE users; DROP TABLE users;');"
        self.assertEqual(audit_sql_migration("m.sql", sql), [])


class TestForeignKeys(unittest.TestCase):
    def test_inline_reference_without_index(self) -> None:
        sql = "CREATE TABLE IF NOT EXISTS orders (id int PRIMARY KEY, user_id int REFERENCES users (id));"
        findings = audit_sql_migration("m.sql", sql)
        self.assertEqual(rules(findings), ["unindexed_foreign_key"])
        self.assertEqual(findings[0].message, "foreign key orders(user_id) has no supporting index")

    def test_table_level_composite_key_covered_by_leading_index_columns(self) -> None:
        sql = """
        CREATE TABLE IF NOT EXISTS line_items (
            order_id int, product_id int, qty int,
            CONSTRAINT fk_op FOREIGN KEY (order_id, product_id) REFERENCES order_products (o, p)
        );
        CREATE INDEX CONCURRENTLY IF NOT EXISTS li_idx ON line_items (order_id, product_id, qty);
        """
        self.assertEqual(audit_sql_migration("m.sql", sql), [])

    def test_index_on_wrong_leading_column_does_not_cover(self) -> None:
        sql = """
        ALTER TABLE line_items ADD CONSTRAINT fk_order FOREIGN KEY (order_id) REFERENCES orders (id);
        CREATE INDEX CONCURRENTLY IF NOT EXISTS li_idx ON line_items (product_id, order_id);
        """
        findings = audit_sql_migration("m.sql", sql)
        self.assertEqual(rules(findings), ["unindexed_foreign_key"])
        self.assertEqual(findings[0].line, 2)

    def test_primary_and_unique_constraints_count_as_indexes(self) -> None:
        sql = """
        CREATE TABLE IF NOT EXISTS profiles (user_id int PRIMARY KEY REFERENCES users (id));
        CREATE TABLE IF NOT EXISTS links (
            a int REFERENCES things (id), b int REFERENCES things (id), UNIQUE (b, a)
        );
        ALTER TABLE links ADD CONSTRAINT links_a UNIQUE (a);
        """
        self.assertEqual(audit_sql_migration("m.sql", sql), [])

    def test_expression_index_does_not_cover_column(self) -> None:
        sql = """
        ALTER TABLE t ADD COLUMN IF NOT EXISTS owner_id int REFERENCES owners (id);
        CREATE INDEX CONCURRENTLY IF NOT EXISTS t_expr ON t (lower(owner_id::text));
        """
        self.assertEqual(rules(audit_sql_migration("m.sql", sql)), ["unindexed_foreign_key"])

    def test_quoted_identifiers_match_case_sensitively(self) -> None:
        sql = """
        CREATE TABLE IF NOT EXISTS "Orders" ("UserId" int REFERENCES users (id));
        CREATE INDEX CONCURRENTLY IF NOT EXISTS i ON "Orders" ("UserId");
        """
        self.assertEqual(audit_sql_migration("m.sql", sql), [])


class TestNonIdempotentDdl(unittest.TestCase):
    def test_create_table_without_if_not_exists(self) -> None:
        findings = audit_sql_migration("m.sql", "CREATE UNLOGGED TABLE cache (k text PRIMARY KEY);")
        self.assertEqual(
            findings,
            [
                SqlAuditFinding(
                    "m.sql", 1, "non_idempotent_ddl", "warning", "CREATE TABLE cache without IF NOT EXISTS"
                )
            ],
        )

    def test_create_table_as_select(self) -> None:
        findings = audit_sql_migration("m.sql", "CREATE TABLE snapshot AS SELECT * FROM users;")
        self.assertEqual(rules(findings), ["non_idempotent_ddl"])


class TestLexing(unittest.TestCase):
    def test_line_numbers_follow_comments_and_multiline_strings(self) -> None:
        sql = (
            "-- header\n"
            "/* block\n comment */\n"
            "INSERT INTO t VALUES ('line\nbreak; TRUNCATE x');\n"
            "\n"
            "TRUNCATE t;\n"
        )
        findings = audit_sql_migration("m.sql", sql)
        self.assertEqual([(f.rule, f.line) for f in findings], [("truncate", 7)])

    def test_dollar_quoted_function_bodies_are_ignored(self) -> None:
        sql = """
        CREATE OR REPLACE FUNCTION wipe() RETURNS void AS $body$
        BEGIN
            TRUNCATE users;
            DROP TABLE users;
        END;
        $body$ LANGUAGE plpgsql;
        DO $$ BEGIN DROP TABLE x; END $$;
        """
        self.assertEqual(audit_sql_migration("m.sql", sql), [])

    def test_escaped_quotes_and_trailing_statement_without_semicolon(self) -> None:
        sql = "INSERT INTO t VALUES ('it''s; DROP TABLE t');\nDROP TABLE t"
        findings = audit_sql_migration("m.sql", sql)
        self.assertEqual([(f.rule, f.line) for f in findings], [("drop_table", 2)])

    def test_unterminated_comment_and_string_do_not_crash(self) -> None:
        self.assertEqual(audit_sql_migration("m.sql", "SELECT 1; /* open"), [])
        self.assertEqual(audit_sql_migration("m.sql", "SELECT 'open"), [])

    def test_findings_are_ordered_by_line_then_rule(self) -> None:
        sql = "CREATE INDEX i ON t (a);\nTRUNCATE t;\nDROP TABLE t;"
        findings = audit_sql_migration("m.sql", sql)
        self.assertEqual(
            [(f.line, f.rule) for f in findings],
            [(1, "create_index_not_concurrent"), (1, "non_idempotent_ddl"), (2, "truncate"), (3, "drop_table")],
        )
        self.assertEqual(findings, audit_sql_migration("m.sql", sql))


class TestDirectory(unittest.TestCase):
    def test_files_are_processed_in_sorted_order(self) -> None:
        files = {"0002_b.sql": "TRUNCATE b;", "0001_a.sql": "DROP TABLE a;", "0003_c.sql": "SELECT 1;"}
        findings = audit_migration_directory(files)
        self.assertEqual(
            [(f.file, f.rule) for f in findings],
            [("0001_a.sql", "drop_table"), ("0002_b.sql", "truncate")],
        )

    def test_index_in_later_file_covers_foreign_key(self) -> None:
        files = {
            "0001.sql": "ALTER TABLE orders ADD COLUMN IF NOT EXISTS user_id int REFERENCES users (id);",
            "0002.sql": "CREATE INDEX CONCURRENTLY IF NOT EXISTS o_u ON orders (user_id);",
        }
        self.assertEqual(audit_migration_directory(files), [])
        self.assertEqual(rules(audit_sql_migration("0001.sql", files["0001.sql"])), ["unindexed_foreign_key"])

    def test_empty_directory(self) -> None:
        self.assertEqual(audit_migration_directory({}), [])


class TestFindingModel(unittest.TestCase):
    def test_to_dict_and_rule_catalogue(self) -> None:
        finding = SqlAuditFinding("m.sql", 3, "truncate", "error", "msg")
        self.assertEqual(
            finding.to_dict(),
            {"file": "m.sql", "line": 3, "rule": "truncate", "severity": "error", "message": "msg"},
        )
        self.assertEqual(len(RULES), len(set(RULES)))
        self.assertIn("unindexed_foreign_key", RULES)


if __name__ == "__main__":
    unittest.main()
