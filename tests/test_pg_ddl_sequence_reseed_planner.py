import unittest

from repo_ready.pg_ddl_sequence_reseed_planner import (
    SKIP_REASONS,
    PrimaryKeyColumn,
    ReseedPlan,
    SkippedColumn,
    TableMetadata,
    plan_sequence_reseeds,
    quote_identifier,
    quote_literal,
    render_reseed_script,
)


def serial_table(table: str, schema: str = "public") -> TableMetadata:
    return TableMetadata(table, [PrimaryKeyColumn("id", "serial")], schema=schema)


class TestStatements(unittest.TestCase):
    def test_nextval_default_names_sequence_explicitly(self) -> None:
        column = PrimaryKeyColumn("id", "bigint", default="nextval('orders_id_seq'::regclass)")
        plan = plan_sequence_reseeds([TableMetadata("orders", [column])])
        self.assertEqual(plan.skipped, ())
        (statement,) = plan.statements
        self.assertEqual(statement.source, "explicit")
        self.assertEqual(
            statement.sql,
            "SELECT setval('orders_id_seq'::regclass, COALESCE(MAX(\"id\"), 0) + 1, false) "
            'FROM "public"."orders";',
        )

    def test_schema_qualified_nextval_without_cast(self) -> None:
        column = PrimaryKeyColumn("id", "integer", default="NEXTVAL( 'app.user_seq' )")
        (statement,) = plan_sequence_reseeds([TableMetadata("users", [column], schema="app")]).statements
        self.assertTrue(statement.sql.startswith("SELECT setval('app.user_seq'::regclass,"))
        self.assertTrue(statement.sql.endswith('FROM "app"."users";'))

    def test_serial_type_uses_owned_sequence_lookup(self) -> None:
        (statement,) = plan_sequence_reseeds([serial_table("repos")]).statements
        self.assertEqual(statement.source, "owned")
        self.assertEqual(
            statement.sql,
            "SELECT setval(pg_get_serial_sequence('\"public\".\"repos\"', 'id'), "
            'COALESCE(MAX("id"), 0) + 1, false) FROM "public"."repos";',
        )

    def test_identity_column_uses_owned_sequence_lookup(self) -> None:
        column = PrimaryKeyColumn("job_id", "BIGINT", identity=True)
        (statement,) = plan_sequence_reseeds([TableMetadata("graded_jobs", [column])]).statements
        self.assertEqual(statement.source, "owned")
        self.assertIn("pg_get_serial_sequence('\"public\".\"graded_jobs\"', 'job_id')", statement.sql)

    def test_all_serial_and_integer_spellings_are_recognised(self) -> None:
        for data_type in ("smallserial", "serial2", "serial4", "BigSerial", "serial8"):
            column = PrimaryKeyColumn("id", data_type)
            self.assertEqual(len(plan_sequence_reseeds([TableMetadata("t", [column])]).statements), 1)
        for data_type in ("smallint", "int", "int2", "int4", "int8", "  Integer "):
            column = PrimaryKeyColumn("id", data_type, identity=True)
            self.assertEqual(len(plan_sequence_reseeds([TableMetadata("t", [column])]).statements), 1)

    def test_identifiers_and_literals_are_quoted(self) -> None:
        column = PrimaryKeyColumn('We"ird', "serial")
        table = TableMetadata("it's", [column], schema="Private Repo")
        (statement,) = plan_sequence_reseeds([table]).statements
        self.assertEqual(
            statement.sql,
            "SELECT setval(pg_get_serial_sequence('\"Private Repo\".\"it''s\"', 'We\"ird'), "
            'COALESCE(MAX("We""ird"), 0) + 1, false) FROM "Private Repo"."it\'s";',
        )

    def test_nextval_literal_with_doubled_quote_is_preserved(self) -> None:
        column = PrimaryKeyColumn("id", "int8", default="nextval('\"o''s\"'::regclass)")
        (statement,) = plan_sequence_reseeds([TableMetadata("t", [column])]).statements
        self.assertTrue(statement.sql.startswith("SELECT setval('\"o''s\"'::regclass,"))

    def test_composite_key_reseeds_only_sequence_columns(self) -> None:
        table = TableMetadata(
            "events",
            [PrimaryKeyColumn("tenant", "text"), PrimaryKeyColumn("seq", "bigserial")],
        )
        plan = plan_sequence_reseeds([table])
        self.assertEqual([s.column for s in plan.statements], ["seq"])
        self.assertEqual(plan.skipped, (SkippedColumn("public", "events", "tenant", "non_integer"),))

    def test_statement_is_identical_when_planned_twice(self) -> None:
        tables = [serial_table("b"), serial_table("a")]
        self.assertEqual(plan_sequence_reseeds(tables), plan_sequence_reseeds(tables))


class TestSkipped(unittest.TestCase):
    def test_each_skip_reason(self) -> None:
        tables = [
            TableMetadata("no_key", []),
            TableMetadata("uuid_key", [PrimaryKeyColumn("id", "uuid", default="gen_random_uuid()")]),
            TableMetadata("manual_key", [PrimaryKeyColumn("id", "integer", default="0")]),
            TableMetadata("bare_key", [PrimaryKeyColumn("id", "bigint")]),
        ]
        plan = plan_sequence_reseeds(tables)
        self.assertEqual(plan.statements, ())
        self.assertEqual(
            [(s.table, s.column, s.reason) for s in plan.skipped],
            [
                ("bare_key", "id", "no_sequence"),
                ("manual_key", "id", "no_sequence"),
                ("no_key", None, "no_primary_key"),
                ("uuid_key", "id", "non_integer"),
            ],
        )
        self.assertTrue({s.reason for s in plan.skipped} <= set(SKIP_REASONS))

    def test_empty_input_gives_empty_plan(self) -> None:
        self.assertEqual(plan_sequence_reseeds([]), ReseedPlan((), ()))


class TestOrdering(unittest.TestCase):
    def test_results_are_sorted_by_schema_table_and_column(self) -> None:
        tables = [
            serial_table("zeta", schema="public"),
            TableMetadata("multi", [PrimaryKeyColumn("b", "serial"), PrimaryKeyColumn("a", "serial")]),
            serial_table("alpha", schema="private"),
            serial_table("alpha", schema="public"),
        ]
        plan = plan_sequence_reseeds(tables)
        self.assertEqual(
            [(s.schema, s.table, s.column) for s in plan.statements],
            [
                ("private", "alpha", "id"),
                ("public", "alpha", "id"),
                ("public", "multi", "a"),
                ("public", "multi", "b"),
                ("public", "zeta", "id"),
            ],
        )

    def test_input_order_does_not_change_plan(self) -> None:
        tables = [serial_table("c"), serial_table("a"), serial_table("b")]
        self.assertEqual(plan_sequence_reseeds(tables), plan_sequence_reseeds(reversed(tables)))

    def test_same_table_name_in_different_schemas_is_allowed(self) -> None:
        plan = plan_sequence_reseeds([serial_table("repos", "public"), serial_table("repos", "archive")])
        self.assertEqual([s.schema for s in plan.statements], ["archive", "public"])


class TestInvalidInput(unittest.TestCase):
    def test_empty_identifiers_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            PrimaryKeyColumn("", "serial")
        with self.assertRaises(ValueError):
            TableMetadata("  ", [])
        with self.assertRaises(ValueError):
            TableMetadata("t", [], schema="")

    def test_non_string_identifiers_are_rejected(self) -> None:
        with self.assertRaises(TypeError):
            PrimaryKeyColumn(7, "serial")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            TableMetadata(None, [])  # type: ignore[arg-type]

    def test_over_long_identifier_is_rejected(self) -> None:
        TableMetadata("a" * 63, [])
        with self.assertRaises(ValueError):
            TableMetadata("a" * 64, [])
        with self.assertRaises(ValueError):
            TableMetadata("é" * 32, [])

    def test_control_characters_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            TableMetadata("bad\nname", [])
        with self.assertRaises(ValueError):
            PrimaryKeyColumn("id\x00", "serial")

    def test_empty_data_type_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            PrimaryKeyColumn("id", " ")

    def test_bad_default_and_identity_types_are_rejected(self) -> None:
        with self.assertRaises(TypeError):
            PrimaryKeyColumn("id", "integer", default=1)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            PrimaryKeyColumn("id", "integer", identity="yes")  # type: ignore[arg-type]

    def test_identity_on_non_integer_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            PrimaryKeyColumn("id", "uuid", identity=True)

    def test_identity_with_nextval_default_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            PrimaryKeyColumn("id", "bigint", default="nextval('s'::regclass)", identity=True)

    def test_unparseable_nextval_default_is_rejected(self) -> None:
        column = PrimaryKeyColumn("id", "bigint", default="nextval(some_seq)")
        with self.assertRaises(ValueError):
            plan_sequence_reseeds([TableMetadata("t", [column])])

    def test_duplicate_key_column_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            TableMetadata("t", [PrimaryKeyColumn("id", "serial"), PrimaryKeyColumn("id", "serial")])

    def test_primary_key_must_be_a_sequence_of_columns(self) -> None:
        with self.assertRaises(TypeError):
            TableMetadata("t", "id")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            TableMetadata("t", [{"name": "id"}])  # type: ignore[list-item]

    def test_duplicate_table_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_sequence_reseeds([serial_table("repos"), serial_table("repos")])

    def test_non_table_entries_are_rejected(self) -> None:
        with self.assertRaises(TypeError):
            plan_sequence_reseeds(["repos"])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            plan_sequence_reseeds("repos")  # type: ignore[arg-type]


class TestRendering(unittest.TestCase):
    def test_script_lists_skips_then_statements(self) -> None:
        plan = plan_sequence_reseeds([serial_table("repos"), TableMetadata("audit", [])])
        script = render_reseed_script(plan)
        self.assertEqual(
            script.splitlines(),
            [
                "-- Idempotent sequence reseed plan generated by repo-ready.",
                "-- The Ormas team",
                '-- skipped "public"."audit": no_primary_key',
                plan.statements[0].sql,
            ],
        )
        self.assertTrue(script.endswith(";\n"))

    def test_skipped_column_is_named_in_script(self) -> None:
        plan = plan_sequence_reseeds([TableMetadata("t", [PrimaryKeyColumn("id", "uuid")])])
        self.assertIn('-- skipped "public"."t"."id": non_integer', render_reseed_script(plan))

    def test_to_dict_round_trips_plan_fields(self) -> None:
        plan = plan_sequence_reseeds([serial_table("repos"), TableMetadata("audit", [])])
        data = plan.to_dict()
        self.assertEqual(data["statements"][0]["column"], "id")
        self.assertEqual(data["statements"][0]["source"], "owned")
        self.assertEqual(
            data["skipped"], [{"schema": "public", "table": "audit", "column": None, "reason": "no_primary_key"}]
        )

    def test_quote_helpers(self) -> None:
        self.assertEqual(quote_identifier('a"b'), '"a""b"')
        self.assertEqual(quote_literal("a'b"), "'a''b'")


if __name__ == "__main__":
    unittest.main()
