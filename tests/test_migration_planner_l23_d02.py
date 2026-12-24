import pytest

from repo_ready.migration_planner_l23_d02 import MigrationPlan, diff_schemas, plan_migration
from repo_ready.sql_schema_model_l23_d02 import (
    Schema,
    SchemaParseError,
    SchemaValidationError,
    parse_schema,
)


def test_parse_normalizes_names_and_types():
    schema = parse_schema('CREATE TABLE "Users" (Id integer primary key, name  varchar( 10 ) NOT NULL);')
    table = schema.table("users")
    assert table is not None
    assert [c.name for c in table.columns] == ["id", "name"]
    assert table.column("name").type == "VARCHAR(10)"
    assert table.column("name").nullable is False
    assert table.column("id").primary_key is True


def test_parse_attaches_indexes_to_their_table():
    schema = parse_schema(
        "CREATE TABLE t (a INT, b INT); CREATE UNIQUE INDEX ix_ab ON t (a, b);"
    )
    index = schema.table("t").indexes[0]
    assert (index.name, index.table, index.columns, index.unique) == ("ix_ab", "t", ("a", "b"), True)


def test_parse_inline_and_table_foreign_keys():
    schema = parse_schema(
        "CREATE TABLE p (id INT PRIMARY KEY);"
        "CREATE TABLE c (id INT, pid INT REFERENCES p(id), "
        "CONSTRAINT fk_c_p2 FOREIGN KEY (id) REFERENCES p (id));"
    )
    kinds = sorted((con.name, con.ref_table) for con in schema.table("c").constraints if con.kind == "foreign_key")
    assert kinds == [("fk_c_p2", "p"), ("fk_pid_p", "p")]


def test_parse_rejects_unsupported_and_malformed_ddl():
    with pytest.raises(SchemaParseError):
        parse_schema("CREATE VIEW v AS SELECT 1;")
    with pytest.raises(SchemaParseError):
        parse_schema("CREATE TABLE t ();")
    with pytest.raises(SchemaParseError):
        parse_schema("CREATE TABLE t (a INT, b);")


def test_duplicate_table_names_fail_closed():
    with pytest.raises(SchemaValidationError, match="duplicate table names: a"):
        parse_schema("CREATE TABLE a (x INT); CREATE TABLE A (y INT);")


def test_duplicate_column_names_fail_closed():
    with pytest.raises(SchemaValidationError, match="duplicate column names"):
        parse_schema("CREATE TABLE a (x INT, X TEXT);")


def test_dangling_foreign_key_table_fails_closed():
    with pytest.raises(SchemaValidationError, match="unknown table"):
        parse_schema("CREATE TABLE a (id INT REFERENCES missing(id));")


def test_dangling_foreign_key_column_fails_closed():
    with pytest.raises(SchemaValidationError, match="invalid target columns"):
        parse_schema("CREATE TABLE p (id INT); CREATE TABLE c (pid INT REFERENCES p(nope));")


def test_index_on_unknown_table_fails_closed():
    with pytest.raises(SchemaValidationError, match="unknown table"):
        parse_schema("CREATE INDEX ix ON ghost (a);")


def test_additive_column_is_safe_and_reversible():
    plan = plan_migration(
        "CREATE TABLE users (id INTEGER PRIMARY KEY);",
        "CREATE TABLE users (id INTEGER PRIMARY KEY, nick TEXT);",
    )
    assert plan.forward_sql == ('ALTER TABLE "users" ADD COLUMN "nick" TEXT',)
    assert plan.rollback_sql == ('ALTER TABLE "users" DROP COLUMN "nick"',)
    assert plan.risk == "safe"
    assert plan.reversible is True


def test_not_null_column_without_default_is_lock_warning():
    plan = plan_migration(
        "CREATE TABLE t (id INT);",
        "CREATE TABLE t (id INT, code TEXT NOT NULL);",
    )
    assert plan.operations[0].kind == "add_column"
    assert plan.operations[0].risk == "lock_warning"


def test_column_drop_is_destructive_and_not_reversible():
    plan = plan_migration(
        "CREATE TABLE t (id INT, legacy TEXT);",
        "CREATE TABLE t (id INT);",
    )
    op = plan.operations[0]
    assert (op.kind, op.subject, op.risk) == ("drop_column", "legacy", "destructive")
    assert op.forward == 'ALTER TABLE "t" DROP COLUMN "legacy"'
    assert op.rollback is None
    assert plan.reversible is False
    assert plan.rollback_sql == ()
    assert plan.risk == "destructive"


def test_type_change_is_lock_warning_with_exact_rollback():
    plan = plan_migration("CREATE TABLE t (v VARCHAR(10));", "CREATE TABLE t (v VARCHAR(20));")
    op = plan.operations[0]
    assert op.kind == "alter_column"
    assert op.risk == "lock_warning"
    assert op.forward == 'ALTER TABLE "t" ALTER COLUMN "v" TYPE VARCHAR(20)'
    assert op.rollback == 'ALTER TABLE "t" ALTER COLUMN "v" TYPE VARCHAR(10)'


def test_index_rebuild_drops_then_recreates_with_rollback():
    plan = plan_migration(
        "CREATE TABLE t (a INT, b INT); CREATE INDEX ix ON t (a);",
        "CREATE TABLE t (a INT, b INT); CREATE INDEX ix ON t (a, b);",
    )
    assert len(plan.operations) == 1
    op = plan.operations[0]
    assert op.kind == "rebuild_index"
    assert op.risk == "lock_warning"
    assert op.forward == 'DROP INDEX "ix";\nCREATE INDEX "ix" ON "t" ("a", "b")'
    assert op.rollback == 'DROP INDEX "ix";\nCREATE INDEX "ix" ON "t" ("a")'
    assert plan.rollback_sql == (op.rollback,)


def test_index_add_and_drop_are_classified():
    added = plan_migration("CREATE TABLE t (a INT);", "CREATE TABLE t (a INT); CREATE INDEX ix ON t (a);")
    assert added.operations[0].kind == "create_index"
    assert added.operations[0].risk == "lock_warning"
    assert added.rollback_sql == ('DROP INDEX "ix"',)

    dropped = plan_migration("CREATE TABLE t (a INT); CREATE INDEX ix ON t (a);", "CREATE TABLE t (a INT);")
    assert dropped.operations[0].kind == "drop_index"
    assert dropped.operations[0].risk == "safe"
    assert dropped.rollback_sql == ('CREATE INDEX "ix" ON "t" ("a")',)


def test_create_table_is_safe_and_rolls_back_with_drop():
    plan = plan_migration("", "CREATE TABLE audit (id INT NOT NULL);")
    op = plan.operations[0]
    assert op.kind == "create_table"
    assert op.risk == "safe"
    assert op.forward == 'CREATE TABLE "audit" ("id" INT NOT NULL)'
    assert op.rollback == 'DROP TABLE "audit"'


def test_drop_table_is_destructive_and_not_reversible():
    plan = plan_migration("CREATE TABLE old (id INT);", "")
    assert plan.operations[0].kind == "drop_table"
    assert plan.operations[0].risk == "destructive"
    assert plan.operations[0].rollback is None
    assert plan.reversible is False


def test_identical_schemas_yield_empty_plan():
    sql = "CREATE TABLE t (a INT);"
    plan = plan_migration(sql, sql)
    assert plan == MigrationPlan(operations=())
    assert plan.is_empty
    assert plan.risk == "safe"
    assert plan.reversible is True


def test_empty_inputs_yield_empty_plan():
    assert plan_migration("", "").is_empty


def test_plan_is_deterministic_and_phase_ordered():
    base = "CREATE TABLE a (x INT); CREATE INDEX ia ON a (x);"
    target = "CREATE TABLE b (y INT); CREATE INDEX ib ON b (y);"
    first = plan_migration(base, target)
    assert first == plan_migration(base, target)
    assert [op.kind for op in first.operations] == [
        "drop_index",
        "drop_table",
        "create_table",
        "create_index",
    ]


def test_diff_schemas_rejects_invalid_schema():
    good = parse_schema("CREATE TABLE t (a INT);")
    dup = Schema(tables=(good.table("t"), good.table("t")))
    with pytest.raises(SchemaValidationError, match="duplicate table names"):
        diff_schemas(dup, good)
