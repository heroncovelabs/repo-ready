import json
import tempfile
import unittest
from pathlib import Path

from repo_ready.pg_ddl_pgbouncer_compat_checker import (
    ERROR,
    WARNING,
    audit_connection_string,
    audit_sql,
    check_pgbouncer_compat,
)


def rules(findings) -> list[str]:
    return [finding.rule for finding in findings]


class TestSqlRules(unittest.TestCase):
    def assert_rule(self, rule: str, *statements: str) -> None:
        for sql in statements:
            with self.subTest(sql=sql):
                self.assertEqual(rules(audit_sql(sql)), [rule])

    def assert_clean(self, *statements: str) -> None:
        for sql in statements:
            with self.subTest(sql=sql):
                self.assertEqual(audit_sql(sql), ())

    def test_session_set(self) -> None:
        self.assert_rule(
            "session_set",
            "SET search_path TO public_repo;",
            "set session statement_timeout = '5s';",
            "SET ROLE private_repo_reader;",
            "SET SESSION AUTHORIZATION graded;",
            "SET SESSION CHARACTERISTICS AS TRANSACTION READ ONLY;",
            "RESET ALL;",
            "SELECT set_config('search_path', 'public_repo', false);",
            "SELECT pg_catalog.set_config('a.b', coalesce('x', 'y'), $1);",
        )

    def test_transaction_scoped_set_is_clean(self) -> None:
        self.assert_clean(
            "SET LOCAL lock_timeout = '1s';",
            "SET TRANSACTION ISOLATION LEVEL SERIALIZABLE;",
            "SET CONSTRAINTS ALL DEFERRED;",
            "SELECT set_config('a.b', 'x', true);",
            "UPDATE graded SET score = 1;",
            "ALTER TABLE graded ALTER COLUMN score SET NOT NULL;",
            "ALTER ROLE app SET search_path = public_repo;",
        )

    def test_prepared_statements(self) -> None:
        self.assert_rule(
            "sql_prepared",
            "PREPARE q AS SELECT 1;",
            "EXECUTE q;",
            "DEALLOCATE ALL;",
        )
        self.assert_clean(
            "PREPARE TRANSACTION 'graded';",
            "GRANT EXECUTE ON FUNCTION f() TO app;",
            "CREATE TRIGGER t AFTER INSERT ON g EXECUTE FUNCTION f();",
        )

    def test_other_session_features(self) -> None:
        self.assert_rule("listen", "LISTEN graded;", "UNLISTEN *;")
        self.assert_rule("load", "LOAD 'auto_explain';")
        self.assert_rule("holdable_cursor", "DECLARE c CURSOR WITH HOLD FOR SELECT 1;")
        self.assert_rule(
            "advisory_lock",
            "SELECT pg_advisory_lock(1);",
            "SELECT pg_try_advisory_lock_shared(1);",
            "SELECT pg_advisory_unlock_all();",
        )
        self.assert_clean(
            "NOTIFY graded;",
            "SELECT pg_advisory_xact_lock(1);",
            "DECLARE c CURSOR WITHOUT HOLD FOR SELECT 1;",
        )

    def test_temp_objects(self) -> None:
        self.assert_rule(
            "temp_object",
            "CREATE TEMP TABLE t (id int);",
            "CREATE LOCAL TEMPORARY TABLE t (id int) ON COMMIT DELETE ROWS;",
            "CREATE TEMP SEQUENCE s;",
            "SELECT * INTO TEMP t FROM graded;",
        )
        self.assert_clean(
            "CREATE TEMP TABLE t (id int) ON COMMIT DROP;",
            "CREATE TABLE temp (id int);",
        )

    def test_discard_is_a_warning(self) -> None:
        (finding,) = audit_sql("DISCARD ALL;")
        self.assertEqual((finding.rule, finding.severity), ("discard", WARNING))
        self.assertTrue(check_pgbouncer_compat({"a.sql": "DISCARD ALL;"}).compatible)


class TestSqlScanning(unittest.TestCase):
    def test_comments_literals_and_bodies_are_ignored(self) -> None:
        sql = (
            "-- SET a = 1;\n"
            "/* outer /* nested */ LISTEN x; */\n"
            "SELECT 'it''s; SET a = 1', E'\\'; LISTEN x';\n"
            "CREATE FUNCTION f() RETURNS void AS $body$ SET a = 1; $body$ LANGUAGE sql;\n"
            '\\set ON_ERROR_STOP on\n'
        )
        self.assertEqual(audit_sql(sql), ())

    def test_line_numbers_and_masked_detail(self) -> None:
        findings = audit_sql("\ufeffSELECT 1;\n\n-- note\nSET app.token =\n 'private-value';\nLISTEN a;", "m.sql")
        self.assertEqual([(f.line, f.rule) for f in findings], [(4, "session_set"), (6, "listen")])
        self.assertEqual(findings[0].detail, "SET app.token = ''")

    def test_long_detail_is_bounded(self) -> None:
        (finding,) = audit_sql("SET search_path = " + "a, " * 100 + "b")
        self.assertEqual(len(finding.detail), 120)

    def test_unterminated_input_is_reported(self) -> None:
        for sql in ("SELECT 'oops", "/* oops", "SELECT $$ oops", 'SELECT "oops'):
            with self.subTest(sql=sql):
                self.assertEqual(rules(audit_sql(sql)), ["unterminated_sql"])

    def test_non_string_rejected(self) -> None:
        with self.assertRaises(TypeError):
            audit_sql(b"SELECT 1")


class TestConnectionStrings(unittest.TestCase):
    def test_clean_strings(self) -> None:
        for value in (
            "postgresql://app@db:6432/public_repo?application_name=graded",
            "host=db port=6432 dbname=private_repo password='a b\\'c'",
            "jdbc:postgresql://db:6432/public_repo?prepareThreshold=0",
            "jdbc:postgresql://db/public_repo?preferQueryMode=simple",
            "postgresql+asyncpg://db/public_repo?statement_cache_size=0",
            "postgresql://db/public_repo?prepare_threshold=None",
        ):
            with self.subTest(value=value):
                self.assertEqual(audit_connection_string(value), ())

    def test_startup_and_session_parameters(self) -> None:
        cases = {
            "postgresql://db/x?options=-c%20search_path%3Da": "startup_options",
            "host=db options='-c statement_timeout=5s'": "startup_options",
            "postgresql://db/x?statement_timeout=5000": "session_parameter",
            "Host=db;Database=x;Search Path=public_repo": "session_parameter",
        }
        for value, rule in cases.items():
            with self.subTest(value=value):
                self.assertEqual(rules(audit_connection_string(value)), [rule])

    def test_protocol_prepared_statements(self) -> None:
        for value in (
            "jdbc:postgresql://db/x",
            "jdbc:postgresql://db/x?prepareThreshold=5",
            "postgresql+asyncpg://db/x",
            "postgresql://db/x?prepare_threshold=0",
            "Host=db;Max Auto Prepare=10",
        ):
            with self.subTest(value=value):
                (finding,) = audit_connection_string(value)
                self.assertEqual(finding.rule, "protocol_prepared_statements")
                self.assertEqual(finding.severity, WARNING)
                self.assertEqual(audit_connection_string(value, max_prepared_statements=100), ())

    def test_credentials_never_reported(self) -> None:
        report = check_pgbouncer_compat(
            connection_strings=["postgresql://app:hunter2@db/x?options=-csearch_path%3Da"]
        )
        self.assertNotIn("hunter2", report.render_text() + json.dumps(report.to_dict()))
        self.assertEqual(report.findings[0].source, "connection[0]")

    def test_invalid_strings(self) -> None:
        for value in ("", "   ", "hunter2", "host='open", "postgresql://[bad/x", "postgresql://a:p#w@db/x"):
            with self.subTest(value=value):
                with self.assertRaises(ValueError) as caught:
                    audit_connection_string(value)
                self.assertNotIn("hunter2", str(caught.exception))


class TestReport(unittest.TestCase):
    def test_deterministic_and_counted(self) -> None:
        first = check_pgbouncer_compat(
            {"b.sql": "LISTEN x;", "a.sql": "SET a = 1;"}, {"main": "jdbc:postgresql://db/x"}
        )
        second = check_pgbouncer_compat(
            {"a.sql": "SET a = 1;", "b.sql": "LISTEN x;"}, {"main": "jdbc:postgresql://db/x"}
        )
        self.assertEqual(first, second)
        self.assertEqual([f.source for f in first.findings], ["a.sql", "b.sql", "main"])
        self.assertEqual((first.scripts_checked, first.connections_checked), (2, 1))
        self.assertFalse(first.compatible)
        self.assertEqual(first.findings[0].severity, ERROR)
        self.assertIn("a.sql:1 session_set", first.render_text())
        self.assertTrue(first.render_text().endswith("-- The Ormas team\n"))

    def test_empty_input(self) -> None:
        report = check_pgbouncer_compat()
        self.assertTrue(report.compatible)
        self.assertEqual(report.findings, ())

    def test_bytes_and_path_scripts(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory, "a.sql")
            path.write_text("LISTEN x;", encoding="utf-8")
            report = check_pgbouncer_compat({"a.sql": path, "b.sql": b"LISTEN y;"})
            self.assertEqual(rules(report.findings), ["listen", "listen"])
            with self.assertRaises(ValueError):
                check_pgbouncer_compat({"c.sql": Path(directory, "missing.sql")})

    def test_invalid_arguments(self) -> None:
        with self.assertRaises(ValueError):
            check_pgbouncer_compat({"a.sql": b"\xff"})
        with self.assertRaises(ValueError):
            check_pgbouncer_compat(max_prepared_statements=-1)
        for kwargs in (
            {"scripts": ["SELECT 1"]},
            {"scripts": {1: "SELECT 1"}},
            {"scripts": {"a.sql": 1}},
            {"connection_strings": "host=db"},
            {"connection_strings": [1]},
            {"max_prepared_statements": True},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(TypeError):
                check_pgbouncer_compat(**kwargs)


if __name__ == "__main__":
    unittest.main()
