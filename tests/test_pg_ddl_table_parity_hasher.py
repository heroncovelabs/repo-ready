import datetime
import hashlib
import math
import unittest
import uuid
from decimal import Decimal

from repo_ready.pg_ddl_table_parity_hasher import (
    MISMATCHES,
    PG_TYPES,
    Column,
    ParityHashError,
    ParityReport,
    TableDigest,
    TableSchema,
    check_table_parity,
    compare_parity,
    hash_table,
    parse_create_table,
)

ORDERS_DDL = """
CREATE TABLE IF NOT EXISTS public.orders (
    id bigserial PRIMARY KEY,
    customer_ref uuid NOT NULL,
    label varchar(8) DEFAULT 'n/a, none',
    amount numeric(12, 2),
    ratio double precision,
    paid boolean NOT NULL,
    placed_on date,
    placed_at timestamp(3) with time zone,
    payload bytea, -- raw export, kept verbatim
    CONSTRAINT orders_label_check CHECK (label <> '')
);
"""

CUSTOMER = uuid.UUID("12345678-1234-5678-1234-567812345678")
UTC = datetime.timezone.utc
PLUS_TWO = datetime.timezone(datetime.timedelta(hours=2))


def order(order_id: int, **overrides: object) -> dict:
    row = {
        "id": order_id,
        "customer_ref": CUSTOMER,
        "label": "graded",
        "amount": Decimal("19.90"),
        "ratio": 0.25,
        "paid": True,
        "placed_on": datetime.date(2026, 1, 31),
        "placed_at": datetime.datetime(2026, 1, 31, 12, 0, tzinfo=UTC),
        "payload": b"\x00\xff",
    }
    row.update(overrides)
    return row


def single(pg_type: str) -> TableSchema:
    return parse_create_table(f"CREATE TABLE t (v {pg_type})")


def digest_of(pg_type: str, value: object) -> str:
    return hash_table(single(pg_type), [[value]]).content_digest


class TestParseCreateTable(unittest.TestCase):
    def test_parses_columns_types_and_nullability(self) -> None:
        schema = parse_create_table(ORDERS_DDL)
        self.assertEqual(schema.name, "public.orders")
        self.assertEqual(
            schema.columns,
            (
                Column("id", "bigint", nullable=False),
                Column("customer_ref", "uuid", nullable=False),
                Column("label", "varchar", nullable=True, length=8),
                Column("amount", "numeric"),
                Column("ratio", "double precision"),
                Column("paid", "boolean", nullable=False),
                Column("placed_on", "date"),
                Column("placed_at", "timestamptz"),
                Column("payload", "bytea"),
            ),
        )

    def test_aliases_map_to_canonical_types(self) -> None:
        schema = parse_create_table(
            "create table t (a int2, b int, c int8, d bool, e decimal, f float4, g float8,"
            " h character varying, i timestamp without time zone, j timestamptz, k text)"
        )
        self.assertEqual(
            [c.pg_type for c in schema.columns],
            ["smallint", "integer", "bigint", "boolean", "numeric", "real", "double precision",
             "varchar", "timestamp", "timestamptz", "text"],
        )
        self.assertTrue(set(c.pg_type for c in schema.columns) <= set(PG_TYPES))

    def test_identifiers_fold_unless_quoted(self) -> None:
        schema = parse_create_table('CREATE TABLE "Repo"."Mixed""Case" (Upper INT, "Keep Me" TEXT)')
        self.assertEqual(schema.name, 'Repo.Mixed"Case')
        self.assertEqual([c.name for c in schema.columns], ["upper", "Keep Me"])

    def test_table_level_primary_key_makes_columns_not_null(self) -> None:
        schema = parse_create_table("CREATE TABLE t (a int, b text, c text, PRIMARY KEY (a, b))")
        self.assertEqual([c.nullable for c in schema.columns], [False, False, True])

    def test_not_null_inside_default_literal_is_ignored(self) -> None:
        schema = parse_create_table("CREATE TABLE t (a text DEFAULT 'not null')")
        self.assertTrue(schema.columns[0].nullable)

    def test_schema_digest_ignores_table_name_but_not_layout(self) -> None:
        first = parse_create_table("CREATE TABLE a (x int NOT NULL, y text)")
        renamed = parse_create_table("CREATE TABLE b (x integer NOT NULL, y text)")
        nullable = parse_create_table("CREATE TABLE a (x int, y text)")
        self.assertEqual(first.digest, renamed.digest)
        self.assertNotEqual(first.digest, nullable.digest)
        self.assertEqual(len(first.digest), 64)

    def test_to_dict(self) -> None:
        schema = parse_create_table("CREATE TABLE t (v varchar(3))")
        self.assertEqual(
            schema.to_dict(),
            {"name": "t", "columns": [{"name": "v", "pg_type": "varchar", "nullable": True, "length": 3}]},
        )

    def test_invalid_ddl_is_rejected(self) -> None:
        cases = {
            "not a string": 42,
            "not create table": "SELECT 1",
            "no columns": "CREATE TABLE t (PRIMARY KEY (a))",
            "empty element": "CREATE TABLE t (a int,)",
            "duplicate columns": "CREATE TABLE t (a int, A text)",
            "unsupported type": "CREATE TABLE t (a money)",
            "array type": "CREATE TABLE t (a int[])",
            "missing type": "CREATE TABLE t (a)",
            "bad varchar length": "CREATE TABLE t (a varchar(0))",
            "modifier on int": "CREATE TABLE t (a integer(4))",
            "time zone on text": "CREATE TABLE t (a text with time zone)",
            "unknown primary key column": "CREATE TABLE t (a int, PRIMARY KEY (b))",
            "unterminated quote": "CREATE TABLE t (a text DEFAULT 'x)",
            "unbalanced parentheses": "CREATE TABLE t (a numeric(1,2)), b int)",
        }
        for label, ddl in cases.items():
            with self.subTest(label), self.assertRaises(ParityHashError):
                parse_create_table(ddl)  # type: ignore[arg-type]


class TestHashTable(unittest.TestCase):
    def test_empty_table(self) -> None:
        result = hash_table("CREATE TABLE t (a int)", [])
        expected = hashlib.sha256(b"pg-ddl-table-parity/content/v1\nunordered\n").hexdigest()
        self.assertEqual(result.row_count, 0)
        self.assertEqual(result.content_digest, expected)
        self.assertEqual(result.table, "t")

    def test_digest_is_stable_and_known(self) -> None:
        result = hash_table("CREATE TABLE t (a int, b text)", [(1, "x"), (2, None)])
        again = hash_table("CREATE TABLE t (a int, b text)", iter([(1, "x"), (2, None)]))
        self.assertEqual(result, again)
        self.assertEqual(result.row_count, 2)

        def row(*fields: bytes | None) -> bytes:
            encoded = b"".join(
                b"\x00" if f is None else b"\x01" + len(f).to_bytes(8, "big") + f for f in fields
            )
            return hashlib.sha256(encoded).digest()

        rows = sorted([row(b"1", b"x"), row(b"2", None)])
        expected = hashlib.sha256(b"pg-ddl-table-parity/content/v1\nunordered\n" + b"".join(rows))
        self.assertEqual(result.content_digest, expected.hexdigest())

    def test_full_typed_row_hashes(self) -> None:
        result = hash_table(ORDERS_DDL, [order(1), order(2, label=None, amount=None, payload=bytearray(b"x"))])
        self.assertEqual(result.row_count, 2)
        self.assertEqual(
            result.to_dict(),
            {
                "table": "public.orders",
                "row_count": 2,
                "schema_digest": parse_create_table(ORDERS_DDL).digest,
                "content_digest": result.content_digest,
                "ordered": False,
            },
        )

    def test_row_order_matters_only_when_ordered(self) -> None:
        rows = [(1,), (2,), (3,)]
        ddl = "CREATE TABLE t (a int)"
        self.assertEqual(hash_table(ddl, rows), hash_table(ddl, rows[::-1]))
        self.assertNotEqual(
            hash_table(ddl, rows, ordered=True).content_digest,
            hash_table(ddl, rows[::-1], ordered=True).content_digest,
        )
        self.assertNotEqual(
            hash_table(ddl, rows).content_digest, hash_table(ddl, rows, ordered=True).content_digest
        )

    def test_duplicate_rows_are_counted(self) -> None:
        ddl = "CREATE TABLE t (a int)"
        self.assertNotEqual(hash_table(ddl, [(1,)]).content_digest, hash_table(ddl, [(1,), (1,)]).content_digest)

    def test_mapping_and_sequence_rows_hash_equally(self) -> None:
        ddl = "CREATE TABLE t (a int, b text)"
        self.assertEqual(hash_table(ddl, [{"b": "x", "a": 1}]), hash_table(ddl, [[1, "x"]]))

    def test_null_and_empty_values_differ(self) -> None:
        self.assertNotEqual(digest_of("text", None), digest_of("text", ""))
        self.assertNotEqual(digest_of("bytea", None), digest_of("bytea", b""))

    def test_column_boundaries_are_unambiguous(self) -> None:
        ddl = "CREATE TABLE t (a text, b text)"
        self.assertNotEqual(hash_table(ddl, [("ab", "c")]).content_digest, hash_table(ddl, [("a", "bc")]).content_digest)

    def test_equal_values_hash_equally(self) -> None:
        equal = [
            ("numeric", Decimal("1.10"), Decimal("1.1")),
            ("numeric", Decimal("100"), Decimal("1E+2")),
            ("numeric", 5, Decimal("5.000")),
            ("numeric", Decimal("-0.00"), Decimal("0")),
            ("numeric", Decimal("NaN"), Decimal("-NaN")),
            ("double precision", 2, 2.0),
            ("double precision", math.nan, -math.nan),
            ("real", math.nan, float("nan")),
            ("timestamptz", datetime.datetime(2026, 1, 1, 14, tzinfo=PLUS_TWO), datetime.datetime(2026, 1, 1, 12, tzinfo=UTC)),
            ("uuid", CUSTOMER, str(CUSTOMER).upper()),
            ("uuid", CUSTOMER, "{" + CUSTOMER.hex + "}"),
            ("bytea", b"ab", memoryview(b"ab")),
        ]
        for pg_type, left, right in equal:
            with self.subTest(pg_type=pg_type, left=left):
                self.assertEqual(digest_of(pg_type, left), digest_of(pg_type, right))

    def test_distinct_values_hash_differently(self) -> None:
        distinct = [
            ("numeric", Decimal("1.1"), Decimal("1.10000000000000000000000000001")),
            ("numeric", Decimal("Infinity"), Decimal("-Infinity")),
            ("double precision", 0.1, 0.1 + 2**-56),
            ("double precision", 0.0, -0.0),
            ("real", 1.0, 1.5),
            ("boolean", True, False),
            ("integer", 1, -1),
            ("text", "é", "é"),
            ("timestamp", datetime.datetime(2026, 1, 1), datetime.datetime(2026, 1, 1, microsecond=1)),
            ("date", datetime.date(2026, 1, 1), datetime.date(2026, 1, 2)),
        ]
        for pg_type, left, right in distinct:
            with self.subTest(pg_type=pg_type, left=left):
                self.assertNotEqual(digest_of(pg_type, left), digest_of(pg_type, right))

    def test_integer_range_limits(self) -> None:
        for pg_type, high in (("smallint", 2**15 - 1), ("integer", 2**31 - 1), ("bigint", 2**63 - 1)):
            with self.subTest(pg_type):
                digest_of(pg_type, high)
                digest_of(pg_type, -high - 1)
                with self.assertRaises(ParityHashError):
                    digest_of(pg_type, high + 1)
                with self.assertRaises(ParityHashError):
                    digest_of(pg_type, -high - 2)

    def test_invalid_values_are_rejected(self) -> None:
        cases = [
            ("integer", True),
            ("integer", 1.0),
            ("boolean", 1),
            ("numeric", 1.5),
            ("numeric", False),
            ("double precision", "1.0"),
            ("double precision", 2**53 + 1),
            ("double precision", 10**400),
            ("real", 1e300),
            ("text", b"bytes"),
            ("text", "nul\x00byte"),
            ("text", "\ud800"),
            ("varchar(3)", "four"),
            ("bytea", "text"),
            ("date", datetime.datetime(2026, 1, 1)),
            ("date", "2026-01-01"),
            ("timestamp", datetime.datetime(2026, 1, 1, tzinfo=UTC)),
            ("timestamp", datetime.date(2026, 1, 1)),
            ("timestamptz", datetime.datetime(2026, 1, 1)),
            ("uuid", "not-a-uuid"),
            ("uuid", 7),
        ]
        for pg_type, value in cases:
            with self.subTest(pg_type=pg_type, value=value), self.assertRaises(ParityHashError):
                digest_of(pg_type, value)

    def test_varchar_length_counts_characters(self) -> None:
        digest_of("varchar(3)", "äöü")

    def test_error_names_row_and_column(self) -> None:
        with self.assertRaisesRegex(ParityHashError, r"row 1, column 'paid'"):
            hash_table(ORDERS_DDL, [order(1), order(2, paid="yes")])
        with self.assertRaisesRegex(ParityHashError, r"row 0, column 'id': NULL in NOT NULL column"):
            hash_table(ORDERS_DDL, [order(1, id=None)])

    def test_invalid_rows_are_rejected(self) -> None:
        ddl = "CREATE TABLE t (a int, b text)"
        cases = {
            "too few values": [(1,)],
            "too many values": [(1, "x", 2)],
            "string row": ["ab"],
            "scalar row": [5],
            "missing key": [{"a": 1}],
            "extra key": [{"a": 1, "b": "x", "c": 2}],
        }
        for label, rows in cases.items():
            with self.subTest(label), self.assertRaisesRegex(ParityHashError, r"^row 0: "):
                hash_table(ddl, rows)

    def test_invalid_arguments_are_rejected(self) -> None:
        with self.assertRaises(ParityHashError):
            hash_table(42, [])  # type: ignore[arg-type]
        for rows in ("rows", b"rows", {"a": 1}, 5):
            with self.subTest(rows=rows), self.assertRaises(ParityHashError):
                hash_table("CREATE TABLE t (a int)", rows)  # type: ignore[arg-type]


class TestParity(unittest.TestCase):
    def test_matching_copies(self) -> None:
        public_rows = [order(1), order(2)]
        private_rows = [order(2, amount=Decimal("19.9")), order(1)]
        report = check_table_parity(ORDERS_DDL, public_rows, private_rows)
        self.assertIsInstance(report, ParityReport)
        self.assertTrue(report.match)
        self.assertEqual(report.mismatches, ())
        self.assertEqual(report.to_dict()["public_repo"], report.public_repo.to_dict())
        self.assertTrue(report.to_dict()["match"])

    def test_content_and_row_count_mismatches(self) -> None:
        changed = check_table_parity(ORDERS_DDL, [order(1)], [order(1, label="private")])
        self.assertEqual(changed.mismatches, ("content",))
        self.assertFalse(changed.match)
        missing = check_table_parity(ORDERS_DDL, [order(1), order(2)], [order(1)])
        self.assertEqual(missing.mismatches, ("row_count", "content"))

    def test_schema_table_and_ordering_mismatches(self) -> None:
        public_repo = hash_table("CREATE TABLE a (x int)", [(1,)])
        private_repo = hash_table("CREATE TABLE b (x bigint)", [(1,)], ordered=True)
        report = compare_parity(public_repo, private_repo)
        self.assertEqual(report.mismatches, ("table", "ordering", "schema"))
        self.assertEqual(list(report.mismatches), [m for m in MISMATCHES if m in report.mismatches])

    def test_compare_rejects_non_digests(self) -> None:
        digest = hash_table("CREATE TABLE t (a int)", [])
        self.assertIsInstance(digest, TableDigest)
        with self.assertRaisesRegex(ParityHashError, "private repo"):
            compare_parity(digest, {"row_count": 0})  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
