import unittest

from repo_ready.pg_ddl_trigger_action_extractor import (
    TriggerAction,
    TriggerDefinitionError,
    extract_trigger_action,
    extract_trigger_actions,
)

NORMALIZED = (
    "CREATE TRIGGER audit_price BEFORE UPDATE OF price, qty ON public.items "
    "FOR EACH ROW WHEN ((old.price IS DISTINCT FROM new.price)) "
    "EXECUTE FUNCTION audit.log_change()"
)


class TestExtractTriggerAction(unittest.TestCase):
    def test_normalized_definition(self) -> None:
        action = extract_trigger_action(NORMALIZED)
        self.assertEqual(
            action,
            TriggerAction(
                name="audit_price",
                timing="BEFORE",
                events=("UPDATE",),
                table="public.items",
                level="ROW",
                function="audit.log_change",
                update_columns=("price", "qty"),
                when_columns=("price",),
                referenced_columns=("price", "qty"),
            ),
        )

    def test_to_dict_is_deterministic(self) -> None:
        action = extract_trigger_action(NORMALIZED)
        self.assertEqual(action.to_dict(), extract_trigger_action(NORMALIZED).to_dict())
        self.assertEqual(action.to_dict()["referenced_columns"], ["price", "qty"])
        self.assertIsNone(action.to_dict()["referenced_table"])

    def test_events_are_ordered_canonically(self) -> None:
        action = extract_trigger_action(
            "CREATE TRIGGER t AFTER DELETE OR INSERT OR UPDATE ON repos "
            "FOR EACH STATEMENT EXECUTE PROCEDURE sync_repos();"
        )
        self.assertEqual(action.events, ("INSERT", "UPDATE", "DELETE"))
        self.assertEqual(action.timing, "AFTER")
        self.assertEqual(action.level, "STATEMENT")
        self.assertEqual(action.function, "sync_repos")
        self.assertEqual(action.referenced_columns, ())

    def test_default_level_is_statement(self) -> None:
        action = extract_trigger_action(
            "CREATE TRIGGER t AFTER TRUNCATE ON public_repo EXECUTE FUNCTION f()"
        )
        self.assertEqual(action.level, "STATEMENT")
        self.assertEqual(action.events, ("TRUNCATE",))

    def test_instead_of_on_view(self) -> None:
        action = extract_trigger_action(
            "CREATE OR REPLACE TRIGGER v_ins INSTEAD OF INSERT ON graded_view "
            "FOR EACH ROW EXECUTE FUNCTION graded_insert()"
        )
        self.assertEqual(action.timing, "INSTEAD OF")
        self.assertEqual(action.table, "graded_view")

    def test_identifier_folding_and_quoting(self) -> None:
        action = extract_trigger_action(
            'CREATE TRIGGER "Mixed" BEFORE UPDATE OF "Owner", Status '
            'ON "Private Repo"."Repos" FOR EACH ROW '
            'WHEN (NEW."Owner" <> OLD."Owner" AND new.visibility = \'public repo\') '
            "EXECUTE FUNCTION f()"
        )
        self.assertEqual(action.name, "Mixed")
        self.assertEqual(action.table, "Private Repo.Repos")
        self.assertEqual(action.update_columns, ("Owner", "status"))
        self.assertEqual(action.when_columns, ("Owner", "visibility"))
        self.assertEqual(action.referenced_columns, ("Owner", "status", "visibility"))

    def test_when_ignores_string_and_comment_contents(self) -> None:
        action = extract_trigger_action(
            "CREATE TRIGGER t BEFORE INSERT ON repos FOR EACH ROW -- old.ignored\n"
            "WHEN (new.kind = 'old.fake' /* new.also_ignored */) EXECUTE FUNCTION f()"
        )
        self.assertEqual(action.when_columns, ("kind",))

    def test_when_ignores_qualified_old_new_names(self) -> None:
        action = extract_trigger_action(
            "CREATE TRIGGER t BEFORE UPDATE ON repos FOR EACH ROW "
            "WHEN (new.score > s.old.limit_value) EXECUTE FUNCTION f()"
        )
        self.assertEqual(action.when_columns, ("score",))

    def test_constraint_trigger_with_from_and_deferral(self) -> None:
        action = extract_trigger_action(
            "CREATE CONSTRAINT TRIGGER fk_check AFTER INSERT OR UPDATE ON graded.jobs "
            "FROM graded.repos DEFERRABLE INITIALLY DEFERRED FOR EACH ROW "
            "EXECUTE FUNCTION check_fk('repos', 1)"
        )
        self.assertTrue(action.is_constraint)
        self.assertEqual(action.referenced_table, "graded.repos")
        self.assertEqual(action.events, ("INSERT", "UPDATE"))

    def test_not_deferrable_and_initially_immediate(self) -> None:
        action = extract_trigger_action(
            "CREATE CONSTRAINT TRIGGER c AFTER DELETE ON t NOT DEFERRABLE "
            "INITIALLY IMMEDIATE FOR EACH ROW EXECUTE FUNCTION f()"
        )
        self.assertEqual(action.events, ("DELETE",))

    def test_referencing_transition_tables(self) -> None:
        action = extract_trigger_action(
            "CREATE TRIGGER t AFTER UPDATE ON repos REFERENCING OLD TABLE AS old_rows "
            "NEW TABLE new_rows FOR EACH STATEMENT EXECUTE FUNCTION f()"
        )
        self.assertEqual(action.level, "STATEMENT")

    def test_multiple_statements(self) -> None:
        actions = extract_trigger_actions(
            "CREATE TRIGGER a BEFORE INSERT ON x FOR EACH ROW EXECUTE FUNCTION f();\n"
            "CREATE TRIGGER b AFTER DELETE ON y EXECUTE FUNCTION g();;"
        )
        self.assertEqual([action.name for action in actions], ["a", "b"])
        self.assertEqual([action.table for action in actions], ["x", "y"])

    def test_single_extractor_rejects_multiple_statements(self) -> None:
        with self.assertRaisesRegex(TriggerDefinitionError, "found 2"):
            extract_trigger_action(
                "CREATE TRIGGER a BEFORE INSERT ON x EXECUTE FUNCTION f();"
                "CREATE TRIGGER b BEFORE INSERT ON x EXECUTE FUNCTION f();"
            )


class TestInvalidInput(unittest.TestCase):
    def assert_invalid(self, sql: str, message: str) -> None:
        with self.assertRaisesRegex(TriggerDefinitionError, message):
            extract_trigger_action(sql)

    def test_non_string_input(self) -> None:
        with self.assertRaises(TypeError):
            extract_trigger_action(None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            extract_trigger_actions(b"CREATE TRIGGER")  # type: ignore[arg-type]

    def test_empty_input(self) -> None:
        for sql in ("", "   ", "-- comment only\n", ";;"):
            with self.subTest(sql=sql):
                self.assert_invalid(sql, "empty")

    def test_not_a_trigger(self) -> None:
        self.assert_invalid("CREATE TABLE t (id int)", "expected TRIGGER")
        self.assert_invalid("DROP TRIGGER t ON x", "expected CREATE")

    def test_missing_or_bad_timing(self) -> None:
        self.assert_invalid("CREATE TRIGGER t INSERT ON x EXECUTE FUNCTION f()", "BEFORE, AFTER")
        self.assert_invalid("CREATE TRIGGER t INSTEAD INSERT ON x EXECUTE FUNCTION f()", "BEFORE, AFTER")

    def test_bad_events(self) -> None:
        self.assert_invalid("CREATE TRIGGER t BEFORE SELECT ON x EXECUTE FUNCTION f()", "trigger event")
        self.assert_invalid("CREATE TRIGGER t BEFORE INSERT OR ON x EXECUTE FUNCTION f()", "trigger event")
        self.assert_invalid(
            "CREATE TRIGGER t BEFORE INSERT OR INSERT ON x EXECUTE FUNCTION f()", "duplicate trigger event"
        )
        self.assert_invalid(
            "CREATE TRIGGER t BEFORE UPDATE OF a, a ON x EXECUTE FUNCTION f()", "duplicate column"
        )
        self.assert_invalid("CREATE TRIGGER t BEFORE UPDATE OF ON x EXECUTE FUNCTION f()", "column name")

    def test_missing_table_or_function(self) -> None:
        self.assert_invalid("CREATE TRIGGER t BEFORE INSERT EXECUTE FUNCTION f()", "expected ON")
        self.assert_invalid("CREATE TRIGGER t BEFORE INSERT ON x", "end of input")
        self.assert_invalid("CREATE TRIGGER t BEFORE INSERT ON x EXECUTE f()", "FUNCTION or PROCEDURE")
        self.assert_invalid("CREATE TRIGGER t BEFORE INSERT ON x EXECUTE FUNCTION f", "expected '\\('")
        self.assert_invalid("CREATE TRIGGER t BEFORE INSERT ON a.b.c.d EXECUTE FUNCTION f()", "too many")

    def test_bad_clauses(self) -> None:
        self.assert_invalid("CREATE TRIGGER t BEFORE INSERT ON x FOR EACH COLUMN EXECUTE FUNCTION f()", "ROW or")
        self.assert_invalid("CREATE TRIGGER t BEFORE INSERT ON x INITIALLY LATER EXECUTE FUNCTION f()", "IMMEDIATE")
        self.assert_invalid("CREATE TRIGGER t BEFORE INSERT ON x REFERENCING EXECUTE FUNCTION f()", "OLD or NEW")
        self.assert_invalid(
            "CREATE TRIGGER t AFTER UPDATE ON x REFERENCING OLD TABLE a OLD TABLE b EXECUTE FUNCTION f()",
            "duplicate REFERENCING",
        )
        self.assert_invalid("CREATE TRIGGER t BEFORE INSERT ON x BOGUS EXECUTE FUNCTION f()", "unexpected 'BOGUS'")
        self.assert_invalid(
            "CREATE TRIGGER t BEFORE INSERT ON x FOR EACH ROW WHEN () EXECUTE FUNCTION f()", "WHEN condition is empty"
        )
        self.assert_invalid(
            "CREATE TRIGGER t BEFORE INSERT ON x FOR EACH ROW WHEN (new.a EXECUTE FUNCTION f()", "unbalanced"
        )
        self.assert_invalid("CREATE TRIGGER t BEFORE INSERT ON x EXECUTE FUNCTION f() extra", "trailing")

    def test_unterminated_quotes_and_comments(self) -> None:
        self.assert_invalid("CREATE TRIGGER \"t BEFORE INSERT ON x EXECUTE FUNCTION f()", "unterminated quoted")
        self.assert_invalid("CREATE TRIGGER t BEFORE INSERT ON x WHEN (new.a = 'x) EXECUTE FUNCTION f()", "unterminated quoted")
        self.assert_invalid("CREATE TRIGGER t /* BEFORE INSERT ON x EXECUTE FUNCTION f()", "unterminated block")
        self.assert_invalid('CREATE TRIGGER "" BEFORE INSERT ON x EXECUTE FUNCTION f()', "trigger name")

    def test_semantic_rules(self) -> None:
        self.assert_invalid("CREATE TRIGGER t INSTEAD OF INSERT ON v EXECUTE FUNCTION f()", "FOR EACH ROW")
        self.assert_invalid(
            "CREATE TRIGGER t INSTEAD OF UPDATE OF a ON v FOR EACH ROW EXECUTE FUNCTION f()", "column lists"
        )
        self.assert_invalid(
            "CREATE TRIGGER t BEFORE TRUNCATE ON x FOR EACH ROW EXECUTE FUNCTION f()", "FOR EACH STATEMENT"
        )
        self.assert_invalid(
            "CREATE TRIGGER t BEFORE UPDATE ON x WHEN (new.a > 0) EXECUTE FUNCTION f()", "statement-level WHEN"
        )
        self.assert_invalid(
            "CREATE CONSTRAINT TRIGGER t BEFORE INSERT ON x FOR EACH ROW EXECUTE FUNCTION f()", "constraint triggers"
        )


if __name__ == "__main__":
    unittest.main()
