import unittest

from repo_ready.pg_ddl_index_bloat_classifier import (
    CLASSES,
    RULES,
    SEVERITIES,
    classifyIndexBloat,
    renderIndexBloatReport,
)

TABLE = """CREATE TABLE users (
    id bigint,
    tenant integer NOT NULL,
    flag boolean DEFAULT false,
    code varchar(20),
    name character varying(100),
    bio text,
    tags integer[],
    mood mood_enum,
    token uuid
);
"""


def classify(sql: str, **limits: int) -> dict:
    return classifyIndexBloat(TABLE + sql, **limits)


def index(include: str) -> str:
    return f"CREATE INDEX i ON users (id) INCLUDE ({include});"


def only(include: str, **limits: int) -> tuple[str, list[tuple[str | None, str]]]:
    result = classify(index(include), **limits)
    (profile,) = result["indexes"]
    return profile.overhead_class, [(f.column, f.rule) for f in result["findings"]]


class TestClasses(unittest.TestCase):
    def test_no_include_is_none(self) -> None:
        result = classify("CREATE INDEX i ON users (bio);")
        self.assertEqual(result["indexes"][0].overhead_class, "none")
        self.assertEqual(result["findings"], [])

    def test_small_include_is_light(self) -> None:
        self.assertEqual(only("tenant, flag, token"), ("light", []))

    def test_medium_include_is_moderate(self) -> None:
        self.assertEqual(only("code, token"), ("moderate", []))

    def test_light_boundary_is_inclusive(self) -> None:
        self.assertEqual(only("token", light_include_bytes=16)[0], "light")
        self.assertEqual(only("token", light_include_bytes=15)[0], "moderate")

    def test_wide_column_is_heavy(self) -> None:
        self.assertEqual(only("name"), ("heavy", [("name", "oversized_include_column")]))

    def test_column_limit_boundary(self) -> None:
        self.assertEqual(only("name", max_column_bytes=101), ("moderate", []))

    def test_unbounded_columns_are_heavy(self) -> None:
        self.assertEqual(
            only("tags, bio"),
            ("heavy", [("bio", "oversized_include_column"), ("tags", "oversized_include_column")]),
        )

    def test_total_over_limit_is_heavy(self) -> None:
        self.assertEqual(only("code, token", max_include_bytes=36), ("heavy", [(None, "include_bytes_exceeded")]))
        self.assertEqual(only("code, token", max_include_bytes=37)[0], "moderate")

    def test_unsized_types_are_unknown(self) -> None:
        for column in ("mood", "missing"):
            self.assertEqual(only(column), ("unknown", [(column, "unknown_include_width")]))
        self.assertTrue(classify(index("mood"))["summary"]["ok"])

    def test_oversized_wins_over_unknown(self) -> None:
        self.assertEqual(only("mood, bio")[0], "heavy")


class TestWidths(unittest.TestCase):
    def test_type_estimates(self) -> None:
        cases = {
            "char": 2,
            "character(10)": 11,
            "varchar(200)": 204,
            "numeric(10, 2)": 13,
            "bit(16)": 7,
            "double precision": 8,
            "timestamp(3) with time zone": 8,
            "pg_catalog.int4": 4,
        }
        for type_name, width in cases.items():
            with self.subTest(type_name):
                sql = f"CREATE TABLE t (k int, v {type_name}); CREATE INDEX i ON t (k) INCLUDE (v);"
                self.assertEqual(classifyIndexBloat(sql)["indexes"][0].include_bytes, width)

    def test_unbounded_declarations(self) -> None:
        for type_name in ("varchar", "numeric", "jsonb", "bytea", "int array"):
            with self.subTest(type_name):
                sql = f"CREATE TABLE t (k int, v {type_name}); CREATE INDEX i ON t (k) INCLUDE (v);"
                self.assertTrue(classifyIndexBloat(sql)["indexes"][0].include_columns[0].unbounded)


class TestParsing(unittest.TestCase):
    def test_full_create_index_syntax(self) -> None:
        sql = (
            'CREATE UNIQUE INDEX CONCURRENTLY IF NOT EXISTS "Idx" ON ONLY public.users USING BTREE\n'
            '  (tenant DESC NULLS LAST, lower(code)) INCLUDE ("flag") WHERE bio IS NOT NULL;'
        )
        profile = classify(sql)["indexes"][0]
        self.assertEqual((profile.name, profile.table, profile.method, profile.unique), ("Idx", "users", "btree", True))
        self.assertEqual([c.name for c in profile.key_columns], ["tenant", "lower(code)"])
        self.assertEqual([c.width for c in profile.key_columns], [4, None])
        self.assertEqual((profile.key_bytes, profile.include_bytes, profile.line), (4, 1, 12))

    def test_unnamed_index(self) -> None:
        profile = classify("CREATE INDEX ON users (id);")["indexes"][0]
        self.assertEqual(profile.name, "<unnamed on users line 12>")

    def test_constraint_indexes(self) -> None:
        sql = (
            "CREATE TABLE t (a int PRIMARY KEY, b text, c int UNIQUE, UNIQUE (a, c) INCLUDE (b));\n"
            "ALTER TABLE t ADD CONSTRAINT t_cov UNIQUE (c) INCLUDE (a);"
        )
        result = classifyIndexBloat(sql)
        self.assertEqual(
            [(p.name, p.overhead_class) for p in result["indexes"]],
            [("t_a_c_key", "heavy"), ("t_c_key", "none"), ("t_pkey", "none"), ("t_cov", "light")],
        )

    def test_table_primary_key_with_include(self) -> None:
        sql = "CREATE TABLE t (a int, b uuid, CONSTRAINT pk PRIMARY KEY (a) INCLUDE (b));"
        profile = classifyIndexBloat(sql)["indexes"][0]
        self.assertEqual((profile.name, profile.include_bytes), ("pk", 16))

    def test_alter_add_and_change_type(self) -> None:
        sql = (
            "CREATE INDEX i ON t (a) INCLUDE (b, c);\n"
            "CREATE TABLE t (a int, b int);\n"
            "ALTER TABLE t ADD COLUMN IF NOT EXISTS c uuid, ALTER COLUMN b SET DATA TYPE text;"
        )
        columns = classifyIndexBloat(sql)["indexes"][0].include_columns
        self.assertEqual([(c.type, c.width, c.unbounded) for c in columns], [("text", None, True), ("uuid", 16, False)])

    def test_comments_and_literals_are_ignored(self) -> None:
        sql = "-- CREATE INDEX x ON users (id);\nSELECT 'CREATE INDEX y ON users (id)';"
        self.assertEqual(classify(sql)["indexes"], [])


class TestResults(unittest.TestCase):
    def test_empty_input(self) -> None:
        result = classifyIndexBloat("")
        self.assertEqual((result["indexes"], result["findings"]), ([], []))
        self.assertTrue(result["summary"]["ok"])

    def test_ordering_and_summary(self) -> None:
        sql = "CREATE INDEX b ON users (id) INCLUDE (mood);\nCREATE INDEX a ON users (id) INCLUDE (bio);"
        result = classify(sql)
        self.assertEqual([f.severity for f in result["findings"]], ["warning", "info"])
        summary = result["summary"]
        self.assertEqual((summary["indexes"], summary["heavy"], summary["unknown"]), (2, 1, 1))
        self.assertEqual((summary["warning"], summary["info"], summary["ok"]), (1, 1, False))
        self.assertEqual(result, classify(sql))

    def test_serialisation_and_report(self) -> None:
        result = classify(index("bio"))
        self.assertEqual(result["indexes"][0].to_dict()["overhead_class"], "heavy")
        self.assertEqual(result["findings"][0].to_dict()["column"], "bio")
        self.assertEqual(
            renderIndexBloatReport(result),
            "Graded index overhead report: 1 index(es), 1 finding(s)\n"
            "  [heavy] i on users (line 12): key ~8 B, include ~0 B\n"
            "  WARNING oversized_include_column: index i on users: INCLUDE column bio (text) is unbounded\n"
            "The Ormas team\n",
        )

    def test_invalid_arguments(self) -> None:
        with self.assertRaises(TypeError):
            classifyIndexBloat(None)
        for limits in ({"max_column_bytes": -1}, {"max_include_bytes": True}, {"light_include_bytes": 200}):
            with self.subTest(limits), self.assertRaises(ValueError):
                classifyIndexBloat("", **limits)

    def test_constants(self) -> None:
        self.assertEqual(SEVERITIES, ("warning", "info"))
        self.assertEqual(len(RULES), 3)
        self.assertEqual(CLASSES, ("none", "light", "moderate", "heavy", "unknown"))


if __name__ == "__main__":
    unittest.main()
