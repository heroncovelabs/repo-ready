import ast
import json
import os
import sys
import tempfile
import unittest
from dataclasses import FrozenInstanceError
from pathlib import Path

from repo_ready import sql_migration_reversibility_checker
from repo_ready.sql_migration_reversibility_checker import (
    DOWN,
    ERROR,
    RULES,
    SEVERITIES,
    UP,
    WARNING,
    MigrationReversibilityReport,
    ReversibilityFinding,
    checkSqlMigrationReversibility,
    check_sql_migration_reversibility,
    classify_migration_role,
)


def rules(report: MigrationReversibilityReport) -> list[str]:
    return [finding.rule for finding in report.findings]


def messages(report: MigrationReversibilityReport) -> list[str]:
    return [finding.message for finding in report.findings]


def pair(root: str = "migrations", stem: str = "0001_create_users") -> dict[str, str]:
    """A clean, fully reversible pair."""
    return {
        f"{root}/{stem}.up.sql": "CREATE TABLE users (id bigint PRIMARY KEY, email text);",
        f"{root}/{stem}.down.sql": "DROP TABLE users;",
    }


class TestConstants(unittest.TestCase):
    def test_rules_are_distinct_and_ordered(self) -> None:
        self.assertEqual(
            RULES,
            ("missing_down_migration", "orphan_down_migration", "irreversible_statement"),
        )
        self.assertEqual(len(RULES), len(set(RULES)))

    def test_severities_and_roles(self) -> None:
        self.assertEqual(SEVERITIES, ("error", "warning"))
        self.assertEqual((ERROR, WARNING), ("error", "warning"))
        self.assertEqual((UP, DOWN), ("up", "down"))


class TestModuleSurface(unittest.TestCase):
    def test_exports(self) -> None:
        expected = [
            "DOWN",
            "ERROR",
            "RULES",
            "SEVERITIES",
            "UP",
            "WARNING",
            "MigrationReversibilityReport",
            "ReversibilityFinding",
            "checkSqlMigrationReversibility",
            "check_sql_migration_reversibility",
            "classify_migration_role",
        ]
        self.assertEqual(sorted(sql_migration_reversibility_checker.__all__), sorted(expected))
        for name in sql_migration_reversibility_checker.__all__:
            self.assertTrue(hasattr(sql_migration_reversibility_checker, name), name)

    def test_snake_case_alias(self) -> None:
        self.assertIs(
            sql_migration_reversibility_checker.check_sql_migration_reversibility,
            checkSqlMigrationReversibility,
        )

    def test_module_uses_only_the_standard_library(self) -> None:
        source = Path(sql_migration_reversibility_checker.__file__).read_text(encoding="utf-8")
        tree = ast.parse(source)
        imported: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
                imported.add(node.module.split(".")[0])
        allowed = set(sys.stdlib_module_names) | {"__future__", "typing"}
        self.assertTrue(imported <= allowed, imported - allowed)

    def test_module_import_is_side_effect_free(self) -> None:
        source = Path(sql_migration_reversibility_checker.__file__).read_text(encoding="utf-8")
        tree = ast.parse(source)
        allowed_assign = (
            ast.Constant,
            ast.Tuple,
            ast.Set,
            ast.Dict,
            ast.DictComp,
            ast.List,
            ast.UnaryOp,
        )
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.ClassDef, ast.Import, ast.ImportFrom, ast.AnnAssign)):
                continue
            if (
                isinstance(node, ast.Expr)
                and isinstance(node.value, ast.Constant)
                and isinstance(node.value.value, str)
            ):
                continue
            if isinstance(node, ast.Assign):
                value = node.value
                if isinstance(value, allowed_assign):
                    continue
                if isinstance(value, ast.Name) and value.id == "checkSqlMigrationReversibility":
                    continue
                if isinstance(value, ast.BinOp):
                    continue
                if isinstance(value, ast.Call) and isinstance(value.func, ast.Name) and value.func.id == "frozenset":
                    continue
                if (
                    isinstance(value, ast.Call)
                    and isinstance(value.func, ast.Attribute)
                    and value.func.attr == "compile"
                ):
                    continue
                self.fail(f"unexpected import-time assignment: {ast.dump(value)[:100]}")
                continue
            self.fail(f"unexpected top-level statement: {type(node).__name__}")


class TestFinding(unittest.TestCase):
    def test_is_frozen(self) -> None:
        finding = ReversibilityFinding("a.sql", 1, "missing_down_migration", ERROR, "message")
        with self.assertRaises(FrozenInstanceError):
            finding.file = "b.sql"  # type: ignore[misc]

    def test_default_statement_is_empty(self) -> None:
        finding = ReversibilityFinding("a.sql", 1, "missing_down_migration", ERROR, "m")
        self.assertEqual(finding.statement, "")

    def test_to_dict_is_json_serializable(self) -> None:
        finding = ReversibilityFinding(
            "a.sql", 3, "irreversible_statement", ERROR, "m", "DROP TABLE x"
        )
        data = finding.to_dict()
        self.assertEqual(
            data,
            {
                "file": "a.sql",
                "line": 3,
                "rule": "irreversible_statement",
                "severity": ERROR,
                "message": "m",
                "statement": "DROP TABLE x",
            },
        )
        json.dumps(data)
        self.assertEqual(ReversibilityFinding(**data), finding)


class TestClassifyRole(unittest.TestCase):
    def test_down_suffixes(self) -> None:
        for name in (
            "0001_create_users.down.sql",
            "0001_create_users_down.sql",
            "0001_create_users.rollback.sql",
            "0001_create_users_rollback.sql",
            "0001_create_users.revert.sql",
            "0001_create_users_revert.sql",
            "0001_create_users.DOWN.SQL",
        ):
            with self.subTest(name=name):
                self.assertEqual(classify_migration_role(name), DOWN)

    def test_down_directories(self) -> None:
        self.assertEqual(classify_migration_role("migrations/down/0001_create_users.sql"), DOWN)
        self.assertEqual(classify_migration_role("migrations/rollback/0001_create_users.sql"), DOWN)
        self.assertEqual(classify_migration_role("DOWN/0001_create_users.sql"), DOWN)

    def test_up_and_plain_sql(self) -> None:
        for name in (
            "0001_create_users.sql",
            "0001_create_users.up.sql",
            "0001_create_users_up.sql",
            "migrations/up/0001_create_users.sql",
            "migrations/0001_create_users.sql",
        ):
            with self.subTest(name=name):
                self.assertEqual(classify_migration_role(name), UP)

    def test_windows_separators(self) -> None:
        self.assertEqual(classify_migration_role("migrations\\down\\0001.sql"), DOWN)
        self.assertEqual(classify_migration_role("migrations\\up\\0001.sql"), UP)


class TestHappyPaths(unittest.TestCase):
    def test_empty_inputs_are_clean(self) -> None:
        for files in ({}, [], ()):
            with self.subTest(files=files):
                report = checkSqlMigrationReversibility(files)
                self.assertTrue(report.ok)
                self.assertTrue(report.reversible)
                self.assertEqual(report.findings, ())
                self.assertEqual(report.pairs, ())
                self.assertEqual(report.migrations_checked, 0)

    def test_clean_pair_with_explicit_up_and_down(self) -> None:
        files = {
            "migrations/0001_create_users.up.sql": (
                "CREATE TABLE users (id bigint PRIMARY KEY, email text NOT NULL);"
            ),
            "migrations/0001_create_users.down.sql": "DROP TABLE users;",
        }
        report = checkSqlMigrationReversibility(files)
        self.assertTrue(report.ok)
        self.assertTrue(report.reversible)
        self.assertEqual(
            report.pairs,
            (("migrations/0001_create_users.up.sql", "migrations/0001_create_users.down.sql"),),
        )
        self.assertEqual(report.migrations_checked, 2)

    def test_clean_pair_with_plain_sql_and_rollback(self) -> None:
        files = {
            "migrations/0001_create_users.sql": "CREATE TABLE users (id bigint PRIMARY KEY);",
            "migrations/0001_create_users.rollback.sql": "DROP TABLE users;",
        }
        report = checkSqlMigrationReversibility(files)
        self.assertTrue(report.ok, messages(report))
        self.assertEqual(
            report.pairs,
            (("migrations/0001_create_users.sql", "migrations/0001_create_users.rollback.sql"),),
        )

    def test_default_pair_helper_is_clean(self) -> None:
        report = checkSqlMigrationReversibility(pair())
        self.assertTrue(report.ok, messages(report))
        self.assertTrue(report.reversible)

    def test_clean_pair_in_up_and_down_directories(self) -> None:
        files = {
            "migrations/up/0001_create_users.sql": "CREATE TABLE users (id bigint);",
            "migrations/down/0001_create_users.sql": "DROP TABLE users;",
        }
        report = checkSqlMigrationReversibility(files)
        self.assertTrue(report.ok, messages(report))
        self.assertEqual(
            report.pairs,
            (("migrations/up/0001_create_users.sql", "migrations/down/0001_create_users.sql"),),
        )

    def test_down_directory_pairs_with_plain_sibling(self) -> None:
        files = {
            "migrations/0001_create_users.sql": "CREATE TABLE users (id bigint);",
            "migrations/down/0001_create_users.sql": "DROP TABLE users;",
        }
        report = checkSqlMigrationReversibility(files)
        self.assertTrue(report.ok, messages(report))

    def test_non_sql_files_are_ignored(self) -> None:
        files = {
            "README.md": "not sql",
            "migrations/0001_create_users.up.sql": "CREATE TABLE users (id bigint);",
            "migrations/0001_create_users.down.sql": "DROP TABLE users;",
            "migrations/notes.txt": "DROP TABLE everything;",
        }
        report = checkSqlMigrationReversibility(files)
        self.assertTrue(report.ok)
        self.assertEqual(report.migrations_checked, 2)

    def test_safe_statements_have_no_findings(self) -> None:
        files = {
            "migrations/0001_safe.sql": (
                "CREATE TABLE users (id bigint);\n"
                "ALTER TABLE users ADD COLUMN email text;\n"
                "CREATE INDEX users_email_idx ON users (email);\n"
                "INSERT INTO users (id) VALUES (1);\n"
                "UPDATE users SET email = 'a' WHERE id = 1;\n"
                "DELETE FROM users WHERE id = 1;\n"
            ),
            "migrations/0001_safe.down.sql": (
                "DELETE FROM users WHERE id = 1;\n"
                "DROP INDEX users_email_idx;\n"
                "ALTER TABLE users DROP COLUMN email;\n"
                "DROP TABLE users;\n"
            ),
        }
        report = checkSqlMigrationReversibility(files)
        self.assertTrue(report.ok, messages(report))

    def test_empty_sql_files_with_both_sides_are_unpaired(self) -> None:
        files = {"migrations/0001_empty.sql": "", "migrations/0001_empty.down.sql": ""}
        report = checkSqlMigrationReversibility(files)
        self.assertEqual(rules(report), ["missing_down_migration"])

    def test_comment_only_sql_has_no_statements(self) -> None:
        files = {
            "migrations/0001_comments.sql": "-- nothing here\n/* also nothing */\n;;\n",
            "migrations/0001_comments.down.sql": "-- also empty\n",
        }
        report = checkSqlMigrationReversibility(files)
        self.assertEqual(rules(report), ["missing_down_migration"])


class TestMissingDownMigration(unittest.TestCase):
    def test_up_without_down_is_an_error(self) -> None:
        report = checkSqlMigrationReversibility(
            {"migrations/0001_create_users.sql": "CREATE TABLE users (id bigint);"}
        )
        self.assertFalse(report.ok)
        self.assertFalse(report.reversible)
        self.assertEqual(rules(report), ["missing_down_migration"])
        finding = report.findings[0]
        self.assertEqual(finding.file, "migrations/0001_create_users.sql")
        self.assertEqual(finding.line, 1)
        self.assertEqual(finding.severity, ERROR)
        self.assertIn("no paired down/rollback migration", finding.message)
        self.assertEqual(report.pairs, (("migrations/0001_create_users.sql", ""),))
        self.assertIsNone(report.down_for("migrations/0001_create_users.sql"))

    def test_up_with_up_suffix_without_down_is_an_error(self) -> None:
        report = checkSqlMigrationReversibility(
            {"migrations/0001_create_users.up.sql": "CREATE TABLE users (id bigint);"}
        )
        self.assertEqual(rules(report), ["missing_down_migration"])

    def test_down_with_no_statements_counts_as_missing(self) -> None:
        report = checkSqlMigrationReversibility(
            {
                "migrations/0001_create_users.up.sql": "CREATE TABLE users (id bigint);",
                "migrations/0001_create_users.down.sql": "-- intentionally blank\n",
            }
        )
        self.assertEqual(rules(report), ["missing_down_migration"])
        self.assertIn("contains no SQL statements", report.findings[0].message)
        self.assertEqual(
            report.down_for("migrations/0001_create_users.up.sql"),
            "migrations/0001_create_users.down.sql",
        )

    def test_missing_down_reported_before_irreversible_on_same_line(self) -> None:
        report = checkSqlMigrationReversibility({"migrations/0001_drop.sql": "DROP TABLE legacy;"})
        self.assertEqual(rules(report), ["missing_down_migration", "irreversible_statement"])
        self.assertEqual([f.line for f in report.findings], [1, 1])

    def test_irreversible_without_any_down_still_flags_statement(self) -> None:
        report = checkSqlMigrationReversibility({"migrations/0001_drop.sql": "DROP TABLE legacy;"})
        irreversible = [f for f in report.findings if f.rule == "irreversible_statement"]
        self.assertEqual(len(irreversible), 1)
        self.assertIn("DROP TABLE legacy", irreversible[0].message)
        self.assertEqual(irreversible[0].statement, "DROP TABLE legacy")


class TestOrphanDownMigration(unittest.TestCase):
    def test_down_without_up_is_a_warning(self) -> None:
        report = checkSqlMigrationReversibility(
            {"migrations/0001_create_users.down.sql": "DROP TABLE users;"}
        )
        self.assertFalse(report.ok)
        self.assertTrue(report.reversible)
        self.assertEqual(rules(report), ["orphan_down_migration"])
        finding = report.findings[0]
        self.assertEqual(finding.severity, WARNING)
        self.assertEqual(finding.line, 1)
        self.assertIn("no paired up migration", finding.message)
        self.assertEqual(report.orphaned_down, ("migrations/0001_create_users.down.sql",))

    def test_orphan_down_detected_in_directory_layout(self) -> None:
        report = checkSqlMigrationReversibility(
            {"migrations/down/0001_create_users.sql": "DROP TABLE users;"}
        )
        self.assertEqual(rules(report), ["orphan_down_migration"])
        self.assertEqual(report.orphaned_down, ("migrations/down/0001_create_users.sql",))


class TestReversibleCounterparts(unittest.TestCase):
    def test_drop_table_reversed_by_create_table(self) -> None:
        files = {
            "migrations/0001_drop.up.sql": "DROP TABLE legacy;",
            "migrations/0001_drop.down.sql": "CREATE TABLE legacy (id bigint);",
        }
        self.assertEqual(checkSqlMigrationReversibility(files).findings, ())

    def test_drop_table_keywords_and_unquoted_identifiers_are_case_insensitive(self) -> None:
        files = {
            "migrations/0001_drop.up.sql": "drop table if exists Legacy;",
            "migrations/0001_drop.down.sql": "CREATE TABLE IF NOT EXISTS LEGACY (id bigint);",
        }
        self.assertEqual(checkSqlMigrationReversibility(files).findings, ())

    def test_quoted_identifiers_keep_their_case(self) -> None:
        # A quoted identifier is case-sensitive in SQL, so "Legacy" does not
        # match an unquoted ``legacy``.
        files = {
            "migrations/0001_drop.up.sql": 'DROP TABLE IF EXISTS "Legacy";',
            "migrations/0001_drop.down.sql": "CREATE TABLE IF NOT EXISTS legacy (id bigint);",
        }
        self.assertEqual(rules(checkSqlMigrationReversibility(files)), ["irreversible_statement"])

    def test_quoted_identifiers_with_matching_case_pair(self) -> None:
        files = {
            "migrations/0001_drop.up.sql": 'DROP TABLE IF EXISTS "Legacy";',
            "migrations/0001_drop.down.sql": 'CREATE TABLE IF NOT EXISTS "Legacy" (id bigint);',
        }
        self.assertEqual(checkSqlMigrationReversibility(files).findings, ())

    def test_drop_table_without_create_is_irreversible(self) -> None:
        files = {
            "migrations/0001_drop.up.sql": "DROP TABLE legacy;",
            "migrations/0001_drop.down.sql": "CREATE TABLE other (id bigint);",
        }
        report = checkSqlMigrationReversibility(files)
        self.assertEqual(rules(report), ["irreversible_statement"])
        self.assertIn("drop of table legacy", report.findings[0].message)

    def test_drop_table_cascade_still_matches(self) -> None:
        files = {
            "migrations/0001_drop.up.sql": "DROP TABLE legacy CASCADE;",
            "migrations/0001_drop.down.sql": "CREATE TABLE legacy (id bigint);",
        }
        self.assertEqual(checkSqlMigrationReversibility(files).findings, ())

    def test_drop_multiple_tables_needs_every_create(self) -> None:
        files = {
            "migrations/0001_drop.up.sql": "DROP TABLE a, b;",
            "migrations/0001_drop.down.sql": "CREATE TABLE a (id bigint);",
        }
        report = checkSqlMigrationReversibility(files)
        self.assertEqual(rules(report), ["irreversible_statement"])
        self.assertIn("b", report.findings[0].message)

    def test_drop_table_with_schema_qualified_name(self) -> None:
        files = {
            "migrations/0001_drop.up.sql": "DROP TABLE public.legacy;",
            "migrations/0001_drop.down.sql": "CREATE TABLE public.legacy (id bigint);",
        }
        self.assertEqual(checkSqlMigrationReversibility(files).findings, ())

    def test_drop_table_with_wrong_schema_does_not_match(self) -> None:
        files = {
            "migrations/0001_drop.up.sql": "DROP TABLE public.legacy;",
            "migrations/0001_drop.down.sql": "CREATE TABLE other.legacy (id bigint);",
        }
        self.assertEqual(rules(checkSqlMigrationReversibility(files)), ["irreversible_statement"])

    def test_drop_view_type_index_schema_database_sequence(self) -> None:
        for kind, drop, create in (
            ("view", "DROP VIEW v;", "CREATE VIEW v AS SELECT 1;"),
            ("type", "DROP TYPE mood;", "CREATE TYPE mood AS ENUM ('a');"),
            ("index", "DROP INDEX idx_users;", "CREATE INDEX idx_users ON users (id);"),
            ("schema", "DROP SCHEMA audit;", "CREATE SCHEMA audit;"),
            ("database", "DROP DATABASE olddb;", "CREATE DATABASE olddb;"),
            ("sequence", "DROP SEQUENCE seq;", "CREATE SEQUENCE seq;"),
        ):
            with self.subTest(kind=kind):
                good = {
                    "migrations/0001_up.sql": drop,
                    "migrations/0001_up.down.sql": create,
                }
                self.assertEqual(checkSqlMigrationReversibility(good).findings, ())
                bad = {
                    "migrations/0001_up.sql": drop,
                    "migrations/0001_up.down.sql": "SELECT 1;",
                }
                report = checkSqlMigrationReversibility(bad)
                self.assertEqual(rules(report), ["irreversible_statement"])
                self.assertIn(f"drop of {kind}", report.findings[0].message)

    def test_drop_materialized_view(self) -> None:
        files = {
            "migrations/0001_up.sql": "DROP MATERIALIZED VIEW mv;",
            "migrations/0001_up.down.sql": "CREATE MATERIALIZED VIEW mv AS SELECT 1;",
        }
        self.assertEqual(checkSqlMigrationReversibility(files).findings, ())

    def test_drop_view_matches_or_replace_create_view(self) -> None:
        files = {
            "migrations/0001_up.sql": "DROP VIEW v;",
            "migrations/0001_up.down.sql": "CREATE OR REPLACE VIEW v AS SELECT 1;",
        }
        self.assertEqual(checkSqlMigrationReversibility(files).findings, ())

    def test_drop_unique_index_matches_create_unique_index(self) -> None:
        files = {
            "migrations/0001_up.sql": "DROP INDEX idx;",
            "migrations/0001_up.down.sql": "CREATE UNIQUE INDEX idx ON users (email);",
        }
        self.assertEqual(checkSqlMigrationReversibility(files).findings, ())

    def test_alter_drop_column_reversed_by_add_column(self) -> None:
        files = {
            "migrations/0001_up.sql": "ALTER TABLE users DROP COLUMN email;",
            "migrations/0001_up.down.sql": "ALTER TABLE users ADD COLUMN email text;",
        }
        self.assertEqual(checkSqlMigrationReversibility(files).findings, ())

    def test_alter_drop_column_without_column_keyword(self) -> None:
        files = {
            "migrations/0001_up.sql": "ALTER TABLE users DROP email;",
            "migrations/0001_up.down.sql": "ALTER TABLE users ADD email text;",
        }
        self.assertEqual(checkSqlMigrationReversibility(files).findings, ())

    def test_alter_drop_column_reversed_by_create_table(self) -> None:
        files = {
            "migrations/0001_up.sql": "ALTER TABLE users DROP COLUMN email;",
            "migrations/0001_up.down.sql": "CREATE TABLE users (id bigint, email text);",
        }
        self.assertEqual(checkSqlMigrationReversibility(files).findings, ())

    def test_alter_drop_column_without_counterpart_is_irreversible(self) -> None:
        files = {
            "migrations/0001_up.sql": "ALTER TABLE users DROP COLUMN email;",
            "migrations/0001_up.down.sql": "ALTER TABLE users ADD COLUMN nickname text;",
        }
        report = checkSqlMigrationReversibility(files)
        self.assertEqual(rules(report), ["irreversible_statement"])
        self.assertIn("users.email", report.findings[0].message)

    def test_alter_drop_column_matches_create_table_only_when_column_defined(self) -> None:
        files = {
            "migrations/0001_up.sql": "ALTER TABLE users DROP COLUMN email;",
            "migrations/0001_up.down.sql": "CREATE TABLE users (id bigint);",
        }
        report = checkSqlMigrationReversibility(files)
        self.assertEqual(rules(report), ["irreversible_statement"])

    def test_create_table_columns_skip_table_constraints(self) -> None:
        files = {
            "migrations/0001_up.sql": "ALTER TABLE users DROP COLUMN email;",
            "migrations/0001_up.down.sql": (
                "CREATE TABLE users (id bigint, email text, "
                "CONSTRAINT users_email_key UNIQUE (email), PRIMARY KEY (id));"
            ),
        }
        self.assertEqual(checkSqlMigrationReversibility(files).findings, ())

    def test_multiple_alter_actions_are_checked_independently(self) -> None:
        files = {
            "migrations/0001_up.sql": "ALTER TABLE users DROP COLUMN email, DROP COLUMN nickname;",
            "migrations/0001_up.down.sql": "ALTER TABLE users ADD COLUMN email text;",
        }
        report = checkSqlMigrationReversibility(files)
        self.assertEqual(rules(report), ["irreversible_statement"])
        self.assertIn("users.nickname", report.findings[0].message)

    def test_drop_constraint_reversed_by_add_constraint(self) -> None:
        files = {
            "migrations/0001_up.sql": "ALTER TABLE users DROP CONSTRAINT users_email_key;",
            "migrations/0001_up.down.sql": "ALTER TABLE users ADD CONSTRAINT users_email_key UNIQUE (email);",
        }
        self.assertEqual(checkSqlMigrationReversibility(files).findings, ())

    def test_drop_constraint_without_counterpart_is_irreversible(self) -> None:
        files = {
            "migrations/0001_up.sql": "ALTER TABLE users DROP CONSTRAINT users_email_key;",
            "migrations/0001_up.down.sql": "ALTER TABLE users ADD CONSTRAINT users_other_key UNIQUE (id);",
        }
        report = checkSqlMigrationReversibility(files)
        self.assertEqual(rules(report), ["irreversible_statement"])
        self.assertIn("constraint users_email_key", report.findings[0].message)

    def test_rename_table_reversed_by_rename_back(self) -> None:
        files = {
            "migrations/0001_up.sql": "ALTER TABLE users RENAME TO accounts;",
            "migrations/0001_up.down.sql": "ALTER TABLE accounts RENAME TO users;",
        }
        self.assertEqual(checkSqlMigrationReversibility(files).findings, ())

    def test_rename_column_reversed_by_rename_back(self) -> None:
        files = {
            "migrations/0001_up.sql": "ALTER TABLE users RENAME COLUMN email TO mail;",
            "migrations/0001_up.down.sql": "ALTER TABLE users RENAME COLUMN mail TO email;",
        }
        self.assertEqual(checkSqlMigrationReversibility(files).findings, ())

    def test_rename_without_rename_counterpart_is_irreversible(self) -> None:
        files = {
            "migrations/0001_up.sql": "ALTER TABLE users RENAME TO accounts;",
            "migrations/0001_up.down.sql": "DROP TABLE accounts;",
        }
        report = checkSqlMigrationReversibility(files)
        self.assertEqual(rules(report), ["irreversible_statement"])
        self.assertIn("rename of users", report.findings[0].message)

    def test_destructive_statement_in_down_is_expected_and_not_reported(self) -> None:
        files = {
            "migrations/0001_up.sql": "CREATE TABLE users (id bigint);",
            "migrations/0001_up.down.sql": "DROP TABLE users; TRUNCATE users; DELETE FROM users;",
        }
        self.assertEqual(checkSqlMigrationReversibility(files).findings, ())


class TestUnconditionalIrreversible(unittest.TestCase):
    def test_truncate_is_always_irreversible(self) -> None:
        files = {
            "migrations/0001_up.sql": "TRUNCATE TABLE logs;",
            "migrations/0001_up.down.sql": "INSERT INTO logs (id) VALUES (1);",
        }
        report = checkSqlMigrationReversibility(files)
        self.assertEqual(rules(report), ["irreversible_statement"])
        self.assertIn("TRUNCATE TABLE logs", report.findings[0].message)

    def test_truncate_without_table_keyword(self) -> None:
        files = {
            "migrations/0001_up.sql": "TRUNCATE logs, events;",
            "migrations/0001_up.down.sql": "SELECT 1;",
        }
        self.assertEqual(rules(checkSqlMigrationReversibility(files)), ["irreversible_statement"])

    def test_delete_without_where_is_irreversible(self) -> None:
        files = {
            "migrations/0001_up.sql": "DELETE FROM users;",
            "migrations/0001_up.down.sql": "INSERT INTO users (id) VALUES (1);",
        }
        report = checkSqlMigrationReversibility(files)
        self.assertEqual(rules(report), ["irreversible_statement"])
        self.assertIn("DELETE FROM users", report.findings[0].message)

    def test_delete_with_where_is_fine(self) -> None:
        files = {
            "migrations/0001_up.sql": "DELETE FROM users WHERE expired = true;",
            "migrations/0001_up.down.sql": "SELECT 1;",
        }
        self.assertEqual(checkSqlMigrationReversibility(files).findings, ())

    def test_update_without_where_is_irreversible(self) -> None:
        files = {
            "migrations/0001_up.sql": "UPDATE users SET active = false;",
            "migrations/0001_up.down.sql": "SELECT 1;",
        }
        report = checkSqlMigrationReversibility(files)
        self.assertEqual(rules(report), ["irreversible_statement"])
        self.assertIn("UPDATE users SET active = false", report.findings[0].message)

    def test_update_with_where_is_fine(self) -> None:
        files = {
            "migrations/0001_up.sql": "UPDATE users SET active = false WHERE id = 1;",
            "migrations/0001_up.down.sql": "SELECT 1;",
        }
        self.assertEqual(checkSqlMigrationReversibility(files).findings, ())

    def test_where_inside_string_literal_does_not_count(self) -> None:
        files = {
            "migrations/0001_up.sql": "DELETE FROM users; -- WHERE id = 1\n",
            "migrations/0001_up.down.sql": "SELECT 'WHERE id = 1';",
        }
        self.assertEqual(rules(checkSqlMigrationReversibility(files)), ["irreversible_statement"])

    def test_truncate_inside_cascade_or_comment_only_is_ignored(self) -> None:
        files = {
            "migrations/0001_up.sql": "-- TRUNCATE logs;\nSELECT 'TRUNCATE logs';",
            "migrations/0001_up.down.sql": "SELECT 1;",
        }
        self.assertEqual(checkSqlMigrationReversibility(files).findings, ())


class TestSqlScanner(unittest.TestCase):
    def test_statement_line_numbers_follow_the_start_line(self) -> None:
        sql = (
            "-- header comment\n"
            "CREATE TABLE users (id bigint);\n"
            "\n"
            "ALTER TABLE users DROP COLUMN email;\n"
            "TRUNCATE logs;\n"
        )
        files = {"migrations/0001_up.sql": sql, "migrations/0001_up.down.sql": "SELECT 1;"}
        report = checkSqlMigrationReversibility(files)
        self.assertEqual([f.line for f in report.findings], [4, 5])

    def test_line_comments_hide_statements(self) -> None:
        files = {
            "migrations/0001_up.sql": "-- DROP TABLE users;\nCREATE TABLE users (id bigint);\n",
            "migrations/0001_up.down.sql": "DROP TABLE users;",
        }
        self.assertEqual(checkSqlMigrationReversibility(files).findings, ())

    def test_block_comments_hide_statements(self) -> None:
        files = {
            "migrations/0001_up.sql": "/* DROP TABLE users; */\nCREATE TABLE users (id bigint);\n",
            "migrations/0001_up.down.sql": "DROP TABLE users;",
        }
        self.assertEqual(checkSqlMigrationReversibility(files).findings, ())

    def test_single_quoted_literal_hides_statements_and_semicolons(self) -> None:
        files = {
            "migrations/0001_up.sql": "INSERT INTO notes (body) VALUES ('DROP TABLE users; TRUNCATE logs;');",
            "migrations/0001_up.down.sql": "SELECT 1;",
        }
        self.assertEqual(checkSqlMigrationReversibility(files).findings, ())

    def test_doubled_quotes_inside_literal_escape(self) -> None:
        files = {
            "migrations/0001_up.sql": "INSERT INTO notes (body) VALUES ('it''s; DROP TABLE users;');",
            "migrations/0001_up.down.sql": "SELECT 1;",
        }
        self.assertEqual(checkSqlMigrationReversibility(files).findings, ())

    def test_dollar_quoted_body_hides_statements(self) -> None:
        sql = "CREATE FUNCTION f() RETURNS void AS $$ BEGIN TRUNCATE logs; END $$ LANGUAGE plpgsql;"
        files = {"migrations/0001_up.sql": sql, "migrations/0001_up.down.sql": "SELECT 1;"}
        self.assertEqual(checkSqlMigrationReversibility(files).findings, ())

    def test_tagged_dollar_quote_hides_statements(self) -> None:
        sql = "CREATE FUNCTION f() RETURNS void AS $body$ BEGIN DELETE FROM users; END $body$ LANGUAGE plpgsql;"
        files = {"migrations/0001_up.sql": sql, "migrations/0001_up.down.sql": "SELECT 1;"}
        self.assertEqual(checkSqlMigrationReversibility(files).findings, ())

    def test_quoted_identifier_is_kept_and_normalised(self) -> None:
        files = {
            "migrations/0001_up.sql": 'DROP TABLE "Audit Log";',
            "migrations/0001_up.down.sql": 'CREATE TABLE "Audit Log" (id bigint);',
        }
        self.assertEqual(checkSqlMigrationReversibility(files).findings, ())

    def test_identifier_case_is_normalised(self) -> None:
        files = {
            "migrations/0001_up.sql": "drop table USERS;",
            "migrations/0001_up.down.sql": "create table users (id bigint);",
        }
        self.assertEqual(checkSqlMigrationReversibility(files).findings, ())

    def test_multiple_statements_on_one_line_share_the_line(self) -> None:
        files = {
            "migrations/0001_up.sql": "DROP TABLE a; DROP TABLE b;",
            "migrations/0001_up.down.sql": "CREATE TABLE a (id bigint);",
        }
        report = checkSqlMigrationReversibility(files)
        self.assertEqual(rules(report), ["irreversible_statement"])
        self.assertEqual(report.findings[0].line, 1)

    def test_last_statement_without_semicolon_is_scanned(self) -> None:
        files = {
            "migrations/0001_up.sql": "DROP TABLE a",
            "migrations/0001_up.down.sql": "SELECT 1",
        }
        self.assertEqual(rules(checkSqlMigrationReversibility(files)), ["irreversible_statement"])

    def test_statement_excerpt_is_bounded_in_messages(self) -> None:
        long_comment_free = "DROP TABLE " + "x" * 300 + ";"
        files = {
            "migrations/0001_up.sql": long_comment_free,
            "migrations/0001_up.down.sql": "SELECT 1;",
        }
        report = checkSqlMigrationReversibility(files)
        finding = report.findings[0]
        self.assertTrue(finding.message.endswith("..."))
        self.assertLess(len(finding.message), 400)
        # The finding keeps the full normalised statement for callers that need it.
        self.assertEqual(finding.statement, "DROP TABLE " + "x" * 300)


class TestReport(unittest.TestCase):
    def test_ok_reversible_and_counts(self) -> None:
        files = {
            "migrations/0001_drop.sql": "DROP TABLE a; TRUNCATE b;",
            "migrations/0001_drop.down.sql": "CREATE TABLE a (id bigint);",
            "migrations/0002_orphan.down.sql": "DROP TABLE x;",
        }
        report = checkSqlMigrationReversibility(files)
        self.assertFalse(report.ok)
        self.assertFalse(report.reversible)
        # ``DROP TABLE a`` is reversed by the down's CREATE TABLE; only the
        # unconditional TRUNCATE is an error.
        self.assertEqual(report.error_count, 1)
        self.assertEqual(report.warning_count, 1)
        self.assertEqual(report.totals, {
            "missing_down_migration": 0,
            "orphan_down_migration": 1,
            "irreversible_statement": 1,
        })

    def test_warning_only_report_is_still_reversible(self) -> None:
        report = checkSqlMigrationReversibility({"migrations/0001.down.sql": "DROP TABLE x;"})
        self.assertFalse(report.ok)
        self.assertTrue(report.reversible)
        self.assertEqual(report.error_count, 0)
        self.assertEqual(report.warning_count, 1)

    def test_errors_and_warnings_partition_findings(self) -> None:
        files = {
            "migrations/0001_drop.sql": "DROP TABLE a;",
            "migrations/0001_drop.down.sql": "SELECT 1;",
            "migrations/0002_orphan.down.sql": "DROP TABLE x;",
        }
        report = checkSqlMigrationReversibility(files)
        self.assertEqual(len(report.errors) + len(report.warnings), len(report.findings))
        self.assertEqual({f.severity for f in report.errors}, {ERROR})
        self.assertEqual({f.severity for f in report.warnings}, {WARNING})

    def test_for_file_and_rules(self) -> None:
        files = {
            "migrations/0001_drop.sql": "DROP TABLE a;",
            "migrations/0001_drop.down.sql": "SELECT 1;",
            "migrations/0002_orphan.down.sql": "DROP TABLE x;",
        }
        report = checkSqlMigrationReversibility(files)
        self.assertEqual([f.rule for f in report.for_file("migrations/0001_drop.sql")], ["irreversible_statement"])
        self.assertEqual(report.for_file("nope.sql"), ())
        self.assertEqual(report.rules(), ("irreversible_statement", "orphan_down_migration"))

    def test_down_for_returns_paired_path(self) -> None:
        report = checkSqlMigrationReversibility(pair())
        self.assertEqual(
            report.down_for("migrations/0001_create_users.up.sql"),
            "migrations/0001_create_users.down.sql",
        )
        self.assertIsNone(report.down_for("migrations/missing.up.sql"))

    def test_to_dict_is_json_serializable(self) -> None:
        files = {
            "migrations/0001_drop.sql": "DROP TABLE a;",
            "migrations/0002_orphan.down.sql": "DROP TABLE x;",
        }
        report = checkSqlMigrationReversibility(files)
        data = report.to_dict()
        json.dumps(data)
        self.assertEqual(data["ok"], report.ok)
        self.assertEqual(data["reversible"], report.reversible)
        self.assertEqual(data["migrations_checked"], 2)
        self.assertEqual(data["error_count"], report.error_count)
        self.assertEqual(data["warning_count"], report.warning_count)
        self.assertEqual(data["totals"], report.totals)
        self.assertEqual(data["pairs"], [{"up": up, "down": down} for up, down in report.pairs])
        self.assertEqual(data["orphaned_down"], list(report.orphaned_down))
        self.assertEqual(data["findings"], [f.to_dict() for f in report.findings])
        self.assertEqual(data["errors"], [f.to_dict() for f in report.errors])
        self.assertEqual(data["warnings"], [f.to_dict() for f in report.warnings])

    def test_report_is_frozen(self) -> None:
        report = checkSqlMigrationReversibility({})
        with self.assertRaises(FrozenInstanceError):
            report.findings = ()  # type: ignore[misc]


class TestFindingOrder(unittest.TestCase):
    def test_sorted_by_file_then_line_then_rule_then_message(self) -> None:
        files = {
            "migrations/0002_drop.sql": "DROP TABLE b;\nTRUNCATE c;",
            "migrations/0002_drop.down.sql": "SELECT 1;",
            "migrations/0001_orphan.down.sql": "DROP TABLE z;",
            "migrations/0003_missing.sql": "CREATE TABLE x (id bigint);",
        }
        report = checkSqlMigrationReversibility(files)
        keys = [(f.file, f.line) for f in report.findings]
        self.assertEqual(keys, sorted(keys))

    def test_all_findings_on_one_file_sorted_by_line(self) -> None:
        sql = "\n".join(f"DROP TABLE t{i};" for i in range(1, 6))
        files = {"migrations/0001_drop.sql": sql, "migrations/0001_drop.down.sql": "SELECT 1;"}
        report = checkSqlMigrationReversibility(files)
        self.assertEqual([f.line for f in report.findings], [1, 2, 3, 4, 5])

    def test_two_rules_on_the_same_line_follow_rules_order(self) -> None:
        report = checkSqlMigrationReversibility({"migrations/0001_drop.sql": "DROP TABLE t;"})
        self.assertEqual(rules(report), ["missing_down_migration", "irreversible_statement"])


class TestDeterminism(unittest.TestCase):
    def test_input_order_does_not_change_the_report(self) -> None:
        files = {
            "migrations/0001_drop.sql": "DROP TABLE a;",
            "migrations/0001_drop.down.sql": "SELECT 1;",
            "migrations/0002_orphan.down.sql": "DROP TABLE x;",
            "migrations/0003_ok.up.sql": "CREATE TABLE ok (id bigint);",
            "migrations/0003_ok.down.sql": "DROP TABLE ok;",
        }
        first = checkSqlMigrationReversibility(files)
        second = checkSqlMigrationReversibility(dict(reversed(list(files.items()))))
        self.assertEqual(first, second)
        self.assertEqual(first.to_dict(), second.to_dict())

    def test_repeated_calls_are_stable(self) -> None:
        files = pair()
        first = checkSqlMigrationReversibility(files)
        second = checkSqlMigrationReversibility(files)
        self.assertEqual(first, second)

    def test_findings_do_not_depend_on_environment_or_clock(self) -> None:
        files = pair()
        before = checkSqlMigrationReversibility(files)
        os.environ["SQL_REVERSIBILITY_NOISE"] = "ignored"
        try:
            after = checkSqlMigrationReversibility(files)
        finally:
            del os.environ["SQL_REVERSIBILITY_NOISE"]
        self.assertEqual(before, after)

    def test_keys_with_leading_dot_slash_are_normalised(self) -> None:
        files = {
            "./migrations/0001_drop.sql": "DROP TABLE a;",
            "./migrations/0001_drop.down.sql": "SELECT 1;",
        }
        report = checkSqlMigrationReversibility(files)
        self.assertEqual(report.findings[0].file, "migrations/0001_drop.sql")
        self.assertEqual(report.pairs, (("migrations/0001_drop.sql", "migrations/0001_drop.down.sql"),))

    def test_windows_separator_keys_are_normalised(self) -> None:
        files = {
            "migrations\\0001_drop.sql": "DROP TABLE a;",
            "migrations\\0001_drop.down.sql": "SELECT 1;",
        }
        report = checkSqlMigrationReversibility(files)
        self.assertEqual(report.findings[0].file, "migrations/0001_drop.sql")
        self.assertEqual(report.pairs, (("migrations/0001_drop.sql", "migrations/0001_drop.down.sql"),))


class TestFileInputForms(unittest.TestCase):
    def test_bytes_content(self) -> None:
        files = {
            "migrations/0001_drop.sql": b"DROP TABLE a;",
            "migrations/0001_drop.down.sql": b"CREATE TABLE a (id bigint);",
        }
        self.assertEqual(checkSqlMigrationReversibility(files).findings, ())

    def test_sequence_of_lines_content(self) -> None:
        files = {
            "migrations/0001_drop.sql": ["DROP TABLE a;", ""],
            "migrations/0001_drop.down.sql": ["CREATE TABLE a (id bigint);"],
        }
        self.assertEqual(checkSqlMigrationReversibility(files).findings, ())

    def test_mapping_content_with_text_content_source_keys(self) -> None:
        for field in ("text", "content", "source"):
            with self.subTest(field=field):
                files = {
                    "migrations/0001_drop.sql": {field: "DROP TABLE a;"},
                    "migrations/0001_drop.down.sql": {field: "CREATE TABLE a (id bigint);"},
                }
                self.assertEqual(checkSqlMigrationReversibility(files).findings, ())

    def test_single_record_mapping(self) -> None:
        files = {"name": "0001_drop.sql", "content": "DROP TABLE a;"}
        report = checkSqlMigrationReversibility(files)
        self.assertEqual(rules(report), ["missing_down_migration", "irreversible_statement"])
        self.assertEqual(report.findings[0].file, "0001_drop.sql")

    def test_iterable_of_records(self) -> None:
        files = [
            {"name": "0001_drop.sql", "content": "DROP TABLE a;"},
            {"path": "0001_drop.down.sql", "text": "CREATE TABLE a (id bigint);"},
            {"file": "notes.md", "content": "DROP TABLE ignored;"},
        ]
        report = checkSqlMigrationReversibility(files)
        self.assertTrue(report.ok, messages(report))
        self.assertEqual(report.migrations_checked, 2)

    def test_record_accepts_sql_and_source_keys(self) -> None:
        files = [
            {"filename": "0001_drop.sql", "sql": "DROP TABLE a;"},
            {"name": "0001_drop.down.sql", "source": "SELECT 1;"},
        ]
        report = checkSqlMigrationReversibility(files)
        self.assertEqual(rules(report), ["irreversible_statement"])

    def test_record_without_string_name_raises(self) -> None:
        with self.assertRaises(TypeError):
            checkSqlMigrationReversibility([{"content": "DROP TABLE a;"}])

    def test_mapping_without_text_key_raises(self) -> None:
        files = {"migrations/0001_drop.sql": {"other": "DROP TABLE a;"}}
        with self.assertRaises(TypeError):
            checkSqlMigrationReversibility(files)

    def test_non_string_mapping_key_raises(self) -> None:
        with self.assertRaises(TypeError):
            checkSqlMigrationReversibility({1: "DROP TABLE a;"})

    def test_bad_content_type_raises(self) -> None:
        with self.assertRaises(TypeError):
            checkSqlMigrationReversibility({"migrations/0001.sql": 42})

    def test_bad_files_type_raises(self) -> None:
        for bad in (42, None, 3.5, b"DROP TABLE a;"):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    checkSqlMigrationReversibility(bad)

    def test_iterable_of_bad_paths_raises(self) -> None:
        with self.assertRaises(TypeError):
            checkSqlMigrationReversibility([1, 2])

    def test_empty_file_placeholder_reads_from_disk(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "0001_drop.sql").write_text("DROP TABLE a;", encoding="utf-8")
            (root / "0001_drop.down.sql").write_text("CREATE TABLE a (id bigint);", encoding="utf-8")
            report = checkSqlMigrationReversibility(
                {
                    "0001_drop.sql": None,
                    "0001_drop.down.sql": "<file>",
                }
            )
            self.assertEqual(report.findings, ())

    def test_none_content_for_missing_path_is_skipped(self) -> None:
        report = checkSqlMigrationReversibility({"missing/0001.sql": None})
        self.assertTrue(report.ok)
        self.assertEqual(report.migrations_checked, 0)

    def test_directory_path_walks_sql_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "migrations").mkdir()
            (root / "migrations" / "0001_drop.up.sql").write_text("DROP TABLE a;", encoding="utf-8")
            (root / "migrations" / "0001_drop.down.sql").write_text("SELECT 1;", encoding="utf-8")
            (root / "migrations" / "README.md").write_text("DROP TABLE ignored;", encoding="utf-8")
            report = checkSqlMigrationReversibility(root / "migrations")
            self.assertEqual(rules(report), ["irreversible_statement"])
            self.assertEqual(report.migrations_checked, 2)

    def test_directory_walk_skips_ignored_directories(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for ignored in (".git", ".venv", "venv", "node_modules", "__pycache__"):
                (root / ignored).mkdir()
                (root / ignored / "0001_drop.sql").write_text("DROP TABLE a;", encoding="utf-8")
            (root / "0001_ok.sql").write_text("CREATE TABLE ok (id bigint);", encoding="utf-8")
            (root / "0001_ok.down.sql").write_text("DROP TABLE ok;", encoding="utf-8")
            report = checkSqlMigrationReversibility(root)
            self.assertTrue(report.ok, messages(report))
            self.assertEqual(report.migrations_checked, 2)

    def test_missing_directory_yields_empty_report(self) -> None:
        report = checkSqlMigrationReversibility("/nonexistent/path/for/reversibility/tests")
        self.assertTrue(report.ok)
        self.assertEqual(report.migrations_checked, 0)

    def test_single_sql_file_path_is_read(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            up = root / "0001_drop.sql"
            up.write_text("DROP TABLE a;", encoding="utf-8")
            report = checkSqlMigrationReversibility(str(up))
            self.assertEqual(rules(report), ["missing_down_migration", "irreversible_statement"])
            self.assertTrue(report.findings[0].file.endswith("0001_drop.sql"))

    def test_iterable_of_paths_reads_from_disk(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            up = root / "0001_drop.sql"
            down = root / "0001_drop.down.sql"
            up.write_text("DROP TABLE a;", encoding="utf-8")
            down.write_text("SELECT 1;", encoding="utf-8")
            report = checkSqlMigrationReversibility([str(up), str(down)])
            self.assertEqual(rules(report), ["irreversible_statement"])

    def test_iterable_of_paths_ignores_non_sql(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "notes.txt").write_text("DROP TABLE a;", encoding="utf-8")
            report = checkSqlMigrationReversibility([str(root / "notes.txt")])
            self.assertTrue(report.ok)
            self.assertEqual(report.migrations_checked, 0)

    def test_symlinked_directory_is_not_walked(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            real = root / "real"
            real.mkdir()
            (real / "0001_drop.sql").write_text("DROP TABLE a;", encoding="utf-8")
            link = root / "link"
            try:
                link.symlink_to(real, target_is_directory=True)
            except OSError:
                self.skipTest("symlinks are unavailable")
            report = checkSqlMigrationReversibility(link)
            self.assertTrue(report.ok)
            self.assertEqual(report.migrations_checked, 0)


class TestEdgeCases(unittest.TestCase):
    def test_unpaired_up_and_orphan_down_in_same_report(self) -> None:
        files = {
            "migrations/0001_up.sql": "CREATE TABLE users (id bigint);",
            "migrations/0002_orphan.down.sql": "DROP TABLE users;",
        }
        report = checkSqlMigrationReversibility(files)
        self.assertEqual(rules(report), ["orphan_down_migration", "missing_down_migration"][::-1])
        self.assertEqual(report.orphaned_down, ("migrations/0002_orphan.down.sql",))

    def test_pairing_is_scoped_to_a_directory(self) -> None:
        files = {
            "a/0001_x.sql": "CREATE TABLE x (id bigint);",
            "b/0001_x.down.sql": "DROP TABLE x;",
        }
        report = checkSqlMigrationReversibility(files)
        self.assertEqual(rules(report), ["missing_down_migration", "orphan_down_migration"])

    def test_plain_up_pairs_with_down_suffix_alternatives(self) -> None:
        for down_name in (
            "0001_create_users.down.sql",
            "0001_create_users_down.sql",
            "0001_create_users.rollback.sql",
            "0001_create_users_rollback.sql",
            "0001_create_users.revert.sql",
            "0001_create_users_revert.sql",
        ):
            with self.subTest(down_name=down_name):
                files = {
                    "migrations/0001_create_users.sql": "CREATE TABLE users (id bigint);",
                    f"migrations/{down_name}": "DROP TABLE users;",
                }
                report = checkSqlMigrationReversibility(files)
                self.assertTrue(report.ok, messages(report))

    def test_explicit_up_pairs_with_rollback(self) -> None:
        files = {
            "0001_create_users.up.sql": "CREATE TABLE users (id bigint);",
            "0001_create_users.rollback.sql": "DROP TABLE users;",
        }
        self.assertTrue(checkSqlMigrationReversibility(files).ok)

    def test_multiple_ups_with_same_key_are_all_checked(self) -> None:
        files = {
            "0001_x.sql": "CREATE TABLE x (id bigint);",
            "0001_x.up.sql": "DROP TABLE y;",
            "0001_x.down.sql": "CREATE TABLE y (id bigint);",
        }
        report = checkSqlMigrationReversibility(files)
        self.assertTrue(report.ok, messages(report))
        self.assertEqual(len(report.pairs), 2)

    def test_sql_without_trailing_newline_and_crlf(self) -> None:
        files = {
            "0001_drop.sql": "DROP TABLE a;\r\nTRUNCATE b;\r\n",
            "0001_drop.down.sql": "CREATE TABLE a (id bigint);\r\n",
        }
        report = checkSqlMigrationReversibility(files)
        self.assertEqual(rules(report), ["irreversible_statement"])
        self.assertEqual(report.findings[0].line, 2)

    def test_unicode_identifiers_and_literals(self) -> None:
        files = {
            "0001_up.sql": "DROP TABLE café;",
            "0001_up.down.sql": "CREATE TABLE café (id bigint); INSERT INTO café VALUES ('naïve');",
        }
        self.assertEqual(checkSqlMigrationReversibility(files).findings, ())

    def test_identity_and_equality_of_findings(self) -> None:
        first = ReversibilityFinding("a.sql", 1, "irreversible_statement", ERROR, "m", "DROP TABLE x")
        second = ReversibilityFinding("a.sql", 1, "irreversible_statement", ERROR, "m", "DROP TABLE x")
        self.assertEqual(first, second)
        self.assertEqual(hash(first), hash(second))

    def test_report_with_only_safe_migrations_has_empty_totals(self) -> None:
        report = checkSqlMigrationReversibility(pair())
        self.assertEqual(report.totals, {rule: 0 for rule in RULES})
        self.assertEqual(report.errors, ())
        self.assertEqual(report.warnings, ())
        self.assertEqual(report.error_count, 0)
        self.assertEqual(report.warning_count, 0)


if __name__ == "__main__":
    unittest.main()
