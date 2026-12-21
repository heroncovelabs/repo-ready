import unittest

from repo_ready.postgres_trigger_parity_lint import check_trigger_parity

RESULT_KEYS = {"sqlite_triggers", "postgres_triggers", "checked", "issues", "ok"}
ISSUE_KEYS = {"source", "kind", "trigger", "line", "message"}

SQLITE_SCHEMA = """\
-- private repo lifecycle triggers
CREATE TRIGGER users_touch AFTER UPDATE ON users
BEGIN
  UPDATE users SET updated_at = CURRENT_TIMESTAMP WHERE id = NEW.id;
END;
CREATE TRIGGER IF NOT EXISTS jobs_audit AFTER INSERT ON main.jobs
BEGIN
  INSERT INTO audit (note) VALUES ('Graded job created');
END;
"""

POSTGRES_SCHEMA = """\
CREATE FUNCTION touch() RETURNS trigger AS $$
BEGIN
  NEW.updated_at = now();
  RETURN NEW;
END;
$$ LANGUAGE plpgsql;
CREATE TRIGGER users_touch BEFORE UPDATE ON public.users
  FOR EACH ROW EXECUTE FUNCTION touch();
CREATE OR REPLACE TRIGGER jobs_audit AFTER INSERT OR UPDATE OF state ON jobs
  FOR EACH ROW EXECUTE FUNCTION audit_job();
"""


class TriggerParityTestCase(unittest.TestCase):
    def kinds(self, result: dict) -> list[str]:
        return [issue["kind"] for issue in result["issues"]]

    def test_matching_schemas_are_ok(self) -> None:
        result = check_trigger_parity(SQLITE_SCHEMA, POSTGRES_SCHEMA)
        self.assertEqual(set(result), RESULT_KEYS)
        self.assertTrue(result["ok"])
        self.assertEqual(result["issues"], [])
        self.assertEqual(result["checked"], ["jobs_audit", "users_touch"])
        self.assertEqual(
            result["sqlite_triggers"],
            [
                {"name": "jobs_audit", "table": "jobs", "line": 6},
                {"name": "users_touch", "table": "users", "line": 2},
            ],
        )
        self.assertEqual(
            result["postgres_triggers"],
            [
                {"name": "jobs_audit", "table": "jobs", "line": 9},
                {"name": "users_touch", "table": "users", "line": 7},
            ],
        )

    def test_empty_inputs_are_ok(self) -> None:
        result = check_trigger_parity("", "")
        self.assertTrue(result["ok"])
        self.assertEqual(result["checked"], [])

    def test_missing_postgres_trigger(self) -> None:
        postgres = "CREATE TRIGGER users_touch BEFORE UPDATE ON users EXECUTE FUNCTION touch();"
        result = check_trigger_parity(SQLITE_SCHEMA, postgres)
        self.assertFalse(result["ok"])
        self.assertEqual(len(result["issues"]), 1)
        issue = result["issues"][0]
        self.assertEqual(set(issue), ISSUE_KEYS)
        self.assertEqual(issue["source"], "sqlite")
        self.assertEqual(issue["kind"], "missing_in_postgres")
        self.assertEqual(issue["trigger"], "jobs_audit")
        self.assertEqual(issue["line"], 6)
        self.assertIn("no PostgreSQL counterpart", issue["message"])

    def test_table_mismatch(self) -> None:
        sqlite = "CREATE TRIGGER t1 AFTER DELETE ON orders BEGIN SELECT 1; END;"
        postgres = (
            "CREATE TRIGGER t1 AFTER DELETE ON invoices EXECUTE FUNCTION f();\n"
            "CREATE TRIGGER t1 AFTER DELETE ON archive EXECUTE FUNCTION f();\n"
        )
        result = check_trigger_parity(sqlite, postgres)
        self.assertEqual(self.kinds(result), ["table_mismatch"])
        self.assertIn("'archive', 'invoices'", result["issues"][0]["message"])

    def test_same_name_on_several_postgres_tables_matches(self) -> None:
        sqlite = "CREATE TRIGGER stamp AFTER INSERT ON a BEGIN SELECT 1; END;"
        postgres = (
            "CREATE TRIGGER stamp AFTER INSERT ON b EXECUTE FUNCTION f();\n"
            "CREATE TRIGGER stamp AFTER INSERT ON a EXECUTE FUNCTION f();\n"
        )
        self.assertTrue(check_trigger_parity(sqlite, postgres)["ok"])

    def test_names_and_tables_compare_case_insensitively_and_unquoted(self) -> None:
        sqlite = 'CREATE TRIGGER "Users_Touch" AFTER UPDATE OF name, email ON [Users] BEGIN SELECT 1; END;'
        postgres = 'create trigger users_touch after update on "public"."USERS" execute function f();'
        result = check_trigger_parity(sqlite, postgres)
        self.assertTrue(result["ok"], result["issues"])
        self.assertEqual(result["sqlite_triggers"][0]["table"], "users")

    def test_backtick_and_temp_sqlite_trigger(self) -> None:
        sqlite = "CREATE TEMP TRIGGER `t``x` INSTEAD OF INSERT ON v BEGIN SELECT 1; END;"
        postgres = 'CREATE TRIGGER "t`x" INSTEAD OF INSERT ON v FOR EACH ROW EXECUTE FUNCTION f();'
        self.assertTrue(check_trigger_parity(sqlite, postgres)["ok"])

    def test_sqlite_trigger_without_timing(self) -> None:
        sqlite = "CREATE TRIGGER t DELETE ON items BEGIN SELECT 1; END;"
        postgres = "CREATE CONSTRAINT TRIGGER t AFTER DELETE ON ONLY items EXECUTE FUNCTION f();"
        self.assertTrue(check_trigger_parity(sqlite, postgres)["ok"])

    def test_required_subset_limits_checks(self) -> None:
        result = check_trigger_parity(SQLITE_SCHEMA, "", required=["USERS_TOUCH"])
        self.assertEqual(result["checked"], ["users_touch"])
        self.assertEqual(self.kinds(result), ["missing_in_postgres"])
        self.assertEqual(result["issues"][0]["trigger"], "users_touch")

    def test_required_trigger_missing_from_sqlite(self) -> None:
        result = check_trigger_parity(SQLITE_SCHEMA, POSTGRES_SCHEMA, required=["purge_old", '"Jobs_Audit"'])
        self.assertEqual(result["checked"], ["jobs_audit", "purge_old"])
        self.assertEqual(self.kinds(result), ["missing_required"])
        issue = result["issues"][0]
        self.assertEqual(issue["trigger"], "purge_old")
        self.assertIsNone(issue["line"])

    def test_empty_required_checks_nothing(self) -> None:
        result = check_trigger_parity(SQLITE_SCHEMA, "", required=[])
        self.assertTrue(result["ok"])
        self.assertEqual(result["checked"], [])

    def test_duplicate_sqlite_trigger(self) -> None:
        sqlite = (
            "CREATE TRIGGER t AFTER INSERT ON a BEGIN SELECT 1; END;\n"
            "CREATE TRIGGER T AFTER INSERT ON b BEGIN SELECT 1; END;\n"
        )
        postgres = "CREATE TRIGGER t AFTER INSERT ON a EXECUTE FUNCTION f();"
        result = check_trigger_parity(sqlite, postgres)
        self.assertEqual(self.kinds(result), ["duplicate_trigger"])
        self.assertEqual(result["issues"][0]["line"], 2)
        self.assertIn("line 1", result["issues"][0]["message"])

    def test_comments_and_strings_are_ignored(self) -> None:
        sqlite = (
            "-- CREATE TRIGGER ghost AFTER INSERT ON a BEGIN END;\n"
            "/* CREATE TRIGGER ghost2 AFTER INSERT ON a */\n"
            "INSERT INTO notes VALUES ('CREATE TRIGGER ghost3 AFTER INSERT ON a');\n"
        )
        result = check_trigger_parity(sqlite, "")
        self.assertTrue(result["ok"])
        self.assertEqual(result["sqlite_triggers"], [])

    def test_postgres_dollar_and_escape_strings_are_ignored(self) -> None:
        postgres = (
            "DO $body$ BEGIN EXECUTE 'x'; END $body$;\n"
            "SELECT $$CREATE TRIGGER ghost AFTER INSERT ON a$$;\n"
            "SELECT E'it\\'s CREATE TRIGGER ghost2';\n"
            "SELECT $1;\n"
            "CREATE TRIGGER real_one AFTER TRUNCATE ON a EXECUTE FUNCTION f();\n"
        )
        result = check_trigger_parity("", postgres)
        self.assertTrue(result["ok"], result["issues"])
        self.assertEqual(result["postgres_triggers"], [{"name": "real_one", "table": "a", "line": 5}])

    def test_unparsable_trigger_header(self) -> None:
        sqlite = "\nCREATE TRIGGER broken AFTER ON a BEGIN SELECT 1; END;"
        postgres = "CREATE TRIGGER schema_x.bad AFTER INSERT ON a EXECUTE FUNCTION f();"
        result = check_trigger_parity(sqlite, postgres)
        self.assertEqual(
            [(issue["source"], issue["kind"], issue["line"]) for issue in result["issues"]],
            [("postgres", "unparsable_trigger", 1), ("sqlite", "unparsable_trigger", 2)],
        )

    def test_unterminated_constructs(self) -> None:
        cases = {
            "sqlite": ("CREATE TRIGGER t AFTER INSERT ON a BEGIN SELECT 1; END;\n/* open", ""),
            "postgres": ("", "SELECT 1;\nSELECT 'open"),
        }
        for source, (sqlite, postgres) in cases.items():
            with self.subTest(source=source):
                result = check_trigger_parity(sqlite, postgres, required=[])
                self.assertEqual(self.kinds(result), ["unterminated"])
                self.assertEqual(result["issues"][0]["source"], source)
                self.assertEqual(result["issues"][0]["line"], 2)

    def test_unterminated_dollar_quote_and_identifier(self) -> None:
        self.assertEqual(self.kinds(check_trigger_parity("", "SELECT $tag$ body")), ["unterminated"])
        self.assertEqual(self.kinds(check_trigger_parity('SELECT "open', "")), ["unterminated"])

    def test_issue_order_is_deterministic(self) -> None:
        sqlite = (
            "CREATE TRIGGER b AFTER INSERT ON x BEGIN SELECT 1; END;\n"
            "CREATE TRIGGER a AFTER INSERT ON y BEGIN SELECT 1; END;\n"
        )
        postgres = "CREATE TRIGGER a AFTER INSERT ON z EXECUTE FUNCTION f();"
        first = check_trigger_parity(sqlite, postgres)
        self.assertEqual(first, check_trigger_parity(sqlite, postgres))
        self.assertEqual(
            [(issue["kind"], issue["trigger"]) for issue in first["issues"]],
            [("missing_in_postgres", "b"), ("table_mismatch", "a")],
        )

    def test_invalid_argument_types(self) -> None:
        with self.assertRaises(TypeError):
            check_trigger_parity(None, "")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            check_trigger_parity("", b"")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            check_trigger_parity("", "", required="users_touch")
        with self.assertRaises(TypeError):
            check_trigger_parity("", "", required=[1])  # type: ignore[list-item]

    def test_blank_required_name(self) -> None:
        with self.assertRaises(ValueError):
            check_trigger_parity("", "", required=["  "])


if __name__ == "__main__":
    unittest.main()
