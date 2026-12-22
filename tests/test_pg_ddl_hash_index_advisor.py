import unittest
from typing import Any

from repo_ready.pg_ddl_hash_index_advisor import (
    BTREE_MAX_ENTRY_BYTES,
    HASH_INDEX,
    KEEP_BTREE,
    HashIndexAdvice,
    HashIndexRecommendation,
    KeyColumn,
    advise_hash_indexes,
    quote_ident,
)


def _single(column: Any, **kwargs: Any) -> HashIndexRecommendation:
    advice = advise_hash_indexes([column], **kwargs)
    assert len(advice.recommendations) == 1
    return advice.recommendations[0]


class TestRecommendations(unittest.TestCase):
    def test_unbounded_unique_text_gets_sha256_unique_and_hash_lookup(self) -> None:
        rec = _single(KeyColumn("repos", "url"))
        self.assertEqual(rec.action, HASH_INDEX)
        self.assertIsNone(rec.size_bytes)
        self.assertEqual(
            rec.statements,
            (
                "CREATE UNIQUE INDEX repos_url_sha256_key ON repos ((sha256(convert_to(url, 'UTF8'))))",
                "CREATE INDEX repos_url_hash_idx ON repos USING hash (url)",
            ),
        )
        self.assertEqual(rec.lookup_sql, "SELECT * FROM repos WHERE url = $1")
        self.assertIn("unbounded", rec.reason)
        self.assertIn("SHA-256", rec.reason)

    def test_bytea_hashes_raw_bytes(self) -> None:
        rec = _single(KeyColumn("blobs", "payload", "BYTEA"))
        self.assertEqual(rec.data_type, "bytea")
        self.assertEqual(
            rec.statements[0],
            "CREATE UNIQUE INDEX blobs_payload_sha256_key ON blobs ((sha256(payload)))",
        )

    def test_non_unique_column_only_gets_hash_lookup(self) -> None:
        rec = _single(KeyColumn("events", "body", unique=False))
        self.assertEqual(rec.statements, ("CREATE INDEX events_body_hash_idx ON events USING hash (body)",))
        self.assertNotIn("SHA-256", rec.reason)

    def test_small_varchar_keeps_btree(self) -> None:
        rec = _single(KeyColumn("repos", "slug", "varchar(255)"))
        self.assertEqual(rec.action, KEEP_BTREE)
        self.assertEqual(rec.size_bytes, 1020)
        self.assertEqual(rec.statements, ())

    def test_large_varchar_is_oversized_by_worst_case_utf8(self) -> None:
        rec = _single(KeyColumn("repos", "title", "character varying(1000)"))
        self.assertEqual(rec.data_type, "character varying(1000)")
        self.assertEqual(rec.size_bytes, 4000)
        self.assertEqual(rec.action, HASH_INDEX)

    def test_boundary_at_limit(self) -> None:
        at_limit = _single(KeyColumn("t", "c", "varchar(676)"))
        over_limit = _single(KeyColumn("t", "c", "varchar(677)"))
        self.assertEqual(at_limit.size_bytes, BTREE_MAX_ENTRY_BYTES)
        self.assertEqual(at_limit.action, KEEP_BTREE)
        self.assertEqual(over_limit.action, HASH_INDEX)

    def test_max_bytes_overrides_declared_type(self) -> None:
        self.assertEqual(_single(KeyColumn("t", "c", "text", max_bytes=200)).action, KEEP_BTREE)
        self.assertEqual(_single(KeyColumn("t", "c", "varchar(10)", max_bytes=5000)).action, HASH_INDEX)
        self.assertEqual(_single(KeyColumn("t", "c", max_bytes=0)).action, KEEP_BTREE)

    def test_char_types(self) -> None:
        self.assertEqual(_single(KeyColumn("t", "c", "char")).size_bytes, 4)
        self.assertEqual(_single(KeyColumn("t", "c", "character(800)")).action, HASH_INDEX)
        self.assertIsNone(_single(KeyColumn("t", "c", "bpchar")).size_bytes)
        self.assertIsNone(_single(KeyColumn("t", "c", "varchar")).size_bytes)

    def test_custom_limit(self) -> None:
        advice = advise_hash_indexes([KeyColumn("t", "c", "varchar(10)")], btree_limit_bytes=16)
        self.assertEqual(advice.btree_limit_bytes, 16)
        self.assertEqual(advice.recommendations[0].action, HASH_INDEX)
        self.assertIn("16-byte", advice.recommendations[0].reason)

    def test_concurrently(self) -> None:
        rec = _single(KeyColumn("t", "c"), concurrently=True)
        self.assertTrue(rec.statements[0].startswith("CREATE UNIQUE INDEX CONCURRENTLY t_c_sha256_key ON t "))
        self.assertTrue(rec.statements[1].startswith("CREATE INDEX CONCURRENTLY t_c_hash_idx ON t "))

    def test_schema_and_quoting(self) -> None:
        rec = _single({"schema": "Graded", "table": "user", "column": "Key Path"})
        self.assertEqual(
            rec.statements,
            (
                'CREATE UNIQUE INDEX "user_Key Path_sha256_key" ON "Graded"."user" '
                "((sha256(convert_to(\"Key Path\", 'UTF8'))))",
                'CREATE INDEX "user_Key Path_hash_idx" ON "Graded"."user" USING hash ("Key Path")',
            ),
        )

    def test_long_names_are_truncated_deterministically(self) -> None:
        table = "public_repo_" + "x" * 60
        first = _single(KeyColumn(table, "private_repo_url"))
        second = _single(KeyColumn(table, "private_repo_url"))
        self.assertEqual(first.statements, second.statements)
        unique_name = first.statements[0].split()[3]
        hash_name = first.statements[1].split()[2]
        self.assertEqual(len(unique_name), 63)
        self.assertTrue(unique_name.endswith("_sha256_key"))
        self.assertTrue(hash_name.endswith("_hash_idx"))
        self.assertLessEqual(len(hash_name), 63)

    def test_truncated_names_do_not_collide(self) -> None:
        base = "t" * 70
        advice = advise_hash_indexes([KeyColumn(base, "a"), KeyColumn(base, "b")])
        names = [rec.statements[0].split()[3] for rec in advice.recommendations]
        self.assertNotEqual(names[0], names[1])


class TestAdvice(unittest.TestCase):
    def test_sorted_and_order_independent(self) -> None:
        columns = [
            KeyColumn("b", "x"),
            KeyColumn("a", "y", "varchar(5)"),
            KeyColumn("a", "x"),
            KeyColumn("z", "x", schema="audit"),
        ]
        forward = advise_hash_indexes(columns)
        backward = advise_hash_indexes(list(reversed(columns)))
        self.assertEqual(forward, backward)
        self.assertEqual(
            [(r.schema, r.table, r.column) for r in forward.recommendations],
            [("", "a", "x"), ("", "a", "y"), ("", "b", "x"), ("audit", "z", "x")],
        )
        self.assertEqual(len(forward.flagged), 3)
        self.assertEqual(len(forward.statements), 6)

    def test_empty_input(self) -> None:
        advice = advise_hash_indexes([])
        self.assertEqual(advice, HashIndexAdvice((), BTREE_MAX_ENTRY_BYTES))
        self.assertEqual(advice.to_dict()["flagged_count"], 0)

    def test_generator_input(self) -> None:
        advice = advise_hash_indexes(KeyColumn("t", name) for name in ("b", "a"))
        self.assertEqual([r.column for r in advice.recommendations], ["a", "b"])

    def test_to_dict(self) -> None:
        data = advise_hash_indexes([KeyColumn("t", "c", max_bytes=9000)]).to_dict()
        self.assertEqual(data["btree_limit_bytes"], BTREE_MAX_ENTRY_BYTES)
        self.assertEqual(data["flagged_count"], 1)
        rec = data["recommendations"][0]
        self.assertEqual(rec["size_bytes"], 9000)
        self.assertEqual(rec["action"], HASH_INDEX)
        self.assertIsInstance(rec["statements"], list)

    def test_render_markdown(self) -> None:
        advice = advise_hash_indexes([KeyColumn("t", "c"), KeyColumn("t", "d", "varchar(8)", schema="s")])
        text = advice.render_markdown()
        self.assertTrue(text.startswith("# Hash index advice\n"))
        self.assertIn("Columns flagged: 1 of 2.", text)
        self.assertIn("```sql\nCREATE UNIQUE INDEX t_c_sha256_key", text)
        self.assertIn("## `s.t.d` (varchar(8)): keep_btree", text)
        self.assertTrue(text.endswith("The Ormas team\n"))
        self.assertEqual(text, advice.render_markdown())


class TestQuoteIdent(unittest.TestCase):
    def test_quote_ident(self) -> None:
        self.assertEqual(quote_ident("repo_url"), "repo_url")
        self.assertEqual(quote_ident("RepoUrl"), '"RepoUrl"')
        self.assertEqual(quote_ident("order"), '"order"')
        self.assertEqual(quote_ident("1st"), '"1st"')
        self.assertEqual(quote_ident('a"b'), '"a""b"')


class TestInvalidInput(unittest.TestCase):
    def test_unsupported_types(self) -> None:
        for data_type in ("integer", "citext", "text(10)", "varchar(0)", "", "varchar(-1)", "json"):
            with self.subTest(data_type=data_type), self.assertRaises(ValueError):
                advise_hash_indexes([KeyColumn("t", "c", data_type)])

    def test_bad_names(self) -> None:
        with self.assertRaises(ValueError):
            advise_hash_indexes([KeyColumn("", "c")])
        with self.assertRaises(ValueError):
            advise_hash_indexes([KeyColumn("t", "   ")])
        with self.assertRaises(ValueError):
            advise_hash_indexes([KeyColumn("t", "c", schema=" ")])
        with self.assertRaises(ValueError):
            advise_hash_indexes([KeyColumn("t", "c\x00")])
        with self.assertRaises(TypeError):
            advise_hash_indexes([KeyColumn(1, "c")])  # type: ignore[arg-type]

    def test_bad_field_types(self) -> None:
        with self.assertRaises(TypeError):
            advise_hash_indexes([KeyColumn("t", "c", 5)])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            advise_hash_indexes([KeyColumn("t", "c", max_bytes=True)])
        with self.assertRaises(TypeError):
            advise_hash_indexes([KeyColumn("t", "c", max_bytes=1.5)])  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            advise_hash_indexes([KeyColumn("t", "c", max_bytes=-1)])
        with self.assertRaises(TypeError):
            advise_hash_indexes([KeyColumn("t", "c", unique="yes")])  # type: ignore[arg-type]

    def test_bad_mappings(self) -> None:
        with self.assertRaisesRegex(ValueError, "unknown key column fields: colour"):
            advise_hash_indexes([{"table": "t", "column": "c", "colour": "red"}])
        with self.assertRaises(ValueError):
            advise_hash_indexes([{"table": "t"}])
        with self.assertRaises(TypeError):
            advise_hash_indexes([("t", "c")])  # type: ignore[list-item]

    def test_duplicates(self) -> None:
        with self.assertRaisesRegex(ValueError, "duplicate key column s.t.c"):
            advise_hash_indexes([KeyColumn("t", "c", schema="s"), {"schema": "s", "table": "t", "column": "c"}])

    def test_bad_arguments(self) -> None:
        for columns in ("t.c", b"t", {"table": "t", "column": "c"}, None, 3):
            with self.subTest(columns=columns), self.assertRaises(TypeError):
                advise_hash_indexes(columns)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            advise_hash_indexes([], btree_limit_bytes=0)
        with self.assertRaises(TypeError):
            advise_hash_indexes([], btree_limit_bytes=True)
        with self.assertRaises(TypeError):
            advise_hash_indexes([], concurrently=1)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
