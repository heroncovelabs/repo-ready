import hashlib
import json
import unittest

from repo_ready.pg_ddl_toast_compression_estimator import (
    MAX_SAMPLE_BYTES,
    PayloadColumn,
    ToastReport,
    estimate_toast_savings,
    lz4_compressed_size,
    parse_payload_columns,
    pglz_compressed_size,
    render_markdown,
)

DDL = "CREATE TABLE docs (id bigint PRIMARY KEY, body text);"
REPEATED = "Graded public repo " * 500


def noise(length: int) -> str:
    """Deterministic text with no useful repetition for an LZ compressor."""
    blocks = (hashlib.sha256(str(i).encode()).digest() for i in range(length // 32 + 1))
    return "".join(chr(33 + byte % 90) for block in blocks for byte in block)[:length]


def only(report: ToastReport):
    assert len(report.columns) == 1
    return report.columns[0]


class TestCompressors(unittest.TestCase):
    def test_lz4_sizes_of_hand_checked_inputs(self) -> None:
        self.assertEqual(lz4_compressed_size(b""), 1)
        self.assertEqual(lz4_compressed_size(b"abc"), 4)
        # One literal plus a match, then the five mandatory trailing literals.
        self.assertEqual(lz4_compressed_size(b"a" * 100), 11)

    def test_pglz_size_of_a_run(self) -> None:
        # Control byte, one literal and a three-byte match tag.
        self.assertEqual(pglz_compressed_size(b"a" * 100), 5)

    def test_pglz_gives_up_on_short_or_incompressible_input(self) -> None:
        self.assertIsNone(pglz_compressed_size(b"a" * 31))
        self.assertIsNone(pglz_compressed_size(noise(5000).encode()))

    def test_lz4_does_not_shrink_noise(self) -> None:
        self.assertGreater(lz4_compressed_size(noise(5000).encode()), 4900)


class TestParsePayloadColumns(unittest.TestCase):
    def test_types_settings_and_ordering(self) -> None:
        ddl = """
        CREATE TABLE IF NOT EXISTS events (
            id bigint,
            payload JSONB COMPRESSION lz4 NOT NULL,
            raw json STORAGE external,
            note character varying(200) DEFAULT 'STORAGE plain',
            tags text[],
            flags text ARRAY,
            CONSTRAINT events_pk PRIMARY KEY (id)
        );
        """
        self.assertEqual(
            parse_payload_columns(ddl),
            [
                PayloadColumn("events", "note", "varchar"),
                PayloadColumn("events", "payload", "jsonb", "extended", "lz4"),
                PayloadColumn("events", "raw", "json", "external"),
            ],
        )

    def test_alter_table_actions_are_applied_in_order(self) -> None:
        ddl = """
        CREATE TABLE t (a text, b text, c text, d text);
        ALTER TABLE t ALTER COLUMN a SET STORAGE MAIN, ALTER a SET COMPRESSION lz4;
        ALTER TABLE t ALTER COLUMN a TYPE jsonb USING a::jsonb;
        ALTER TABLE t DROP COLUMN b, ALTER c TYPE integer;
        ALTER TABLE t ALTER COLUMN d SET COMPRESSION pglz;
        ALTER TABLE t ALTER COLUMN d SET COMPRESSION default;
        ALTER TABLE t ADD COLUMN e xml, ADD CONSTRAINT u UNIQUE (d);
        ALTER TABLE t ADD COLUMN IF NOT EXISTS e text;
        """
        self.assertEqual(
            parse_payload_columns(ddl),
            [
                PayloadColumn("t", "a", "jsonb", "main", "lz4"),
                PayloadColumn("t", "d", "text"),
                PayloadColumn("t", "e", "xml"),
            ],
        )

    def test_drop_table_and_quoted_identifiers(self) -> None:
        ddl = 'CREATE TABLE old (a text); DROP TABLE IF EXISTS old; CREATE TABLE "App".Docs ("Body" text);'
        self.assertEqual([c.key for c in parse_payload_columns(ddl)], ['"App".docs."Body"'])

    def test_comments_and_non_payload_ddl_are_ignored(self) -> None:
        self.assertEqual(parse_payload_columns("-- CREATE TABLE x (a text);\nCREATE TABLE y (a int);"), [])

    def test_invalid_input(self) -> None:
        with self.assertRaises(TypeError):
            parse_payload_columns(None)
        with self.assertRaisesRegex(ValueError, "COMPRESSION zstd"):
            parse_payload_columns("CREATE TABLE t (a text COMPRESSION zstd);")
        with self.assertRaisesRegex(ValueError, "STORAGE tiny"):
            parse_payload_columns("CREATE TABLE t (a text STORAGE tiny);")


class TestEstimate(unittest.TestCase):
    def test_compressible_text_saves_and_recommends_lz4(self) -> None:
        estimate = only(
            estimate_toast_savings(DDL, {"docs.body": [REPEATED, None]}, row_counts={"docs": 1000})
        )
        self.assertEqual((estimate.sample_count, estimate.null_count, estimate.large_count), (2, 1, 1))
        self.assertEqual(estimate.raw_bytes, len(REPEATED))
        # 9500 bytes in five chunks of 40 bytes overhead, plus an 18-byte pointer.
        self.assertEqual(estimate.uncompressed_bytes, 9500 + 5 * 40 + 18)
        self.assertLess(estimate.lz4_bytes, 200)
        self.assertEqual(estimate.best_method, "lz4")
        self.assertGreater(estimate.savings_ratio, 0.9)

    def test_existing_compression_that_is_no_worse_is_kept(self) -> None:
        ddl = "CREATE TABLE docs (body text COMPRESSION lz4);"
        estimate = only(estimate_toast_savings(ddl, {"docs.body": [REPEATED]}, row_counts={"docs": 10}))
        self.assertTrue(estimate.recommendation.startswith("keep"))
        self.assertEqual(estimate.statements, ())
        self.assertEqual(estimate.projected_savings_bytes, 0)

    def test_external_column_gets_statements_and_projection(self) -> None:
        ddl = "CREATE TABLE docs (body text STORAGE EXTERNAL);"
        estimate = only(estimate_toast_savings(ddl, {"docs.body": [REPEATED]}, row_counts={"docs": 100}))
        self.assertEqual(estimate.current_bytes, estimate.uncompressed_bytes)
        self.assertEqual(
            estimate.statements,
            (
                "ALTER TABLE docs ALTER COLUMN body SET STORAGE EXTENDED;",
                "ALTER TABLE docs ALTER COLUMN body SET COMPRESSION lz4;",
            ),
        )
        self.assertEqual(
            estimate.projected_savings_bytes, (estimate.current_bytes - estimate.lz4_bytes) * 100
        )

    def test_incompressible_data_recommends_external(self) -> None:
        estimate = only(estimate_toast_savings(DDL, {"docs.body": [noise(6000)]}))
        self.assertEqual(estimate.statements, ("ALTER TABLE docs ALTER COLUMN body SET STORAGE EXTERNAL;",))
        self.assertEqual(estimate.current_bytes, estimate.uncompressed_bytes)
        self.assertIsNone(estimate.projected_savings_bytes)

    def test_small_values_are_stored_as_is(self) -> None:
        estimate = only(estimate_toast_savings(DDL, {"docs.body": ["a" * 100]}))
        self.assertEqual(estimate.large_count, 0)
        self.assertEqual((estimate.current_bytes, estimate.lz4_bytes, estimate.pglz_bytes), (104, 104, 104))
        self.assertEqual(estimate.statements, ())

    def test_threshold_boundary(self) -> None:
        at = only(estimate_toast_savings(DDL, {"docs.body": ["a" * 2028]}))
        above = only(estimate_toast_savings(DDL, {"docs.body": ["a" * 2029]}))
        self.assertEqual((at.large_count, at.current_bytes), (0, 2032))
        self.assertEqual(above.large_count, 1)
        self.assertLess(above.current_bytes, 100)

    def test_main_storage_stays_inline_up_to_a_page(self) -> None:
        value = noise(4000)
        ddl = "CREATE TABLE docs (body text STORAGE MAIN);"
        estimate = only(estimate_toast_savings(ddl, {"docs.body": [value]}))
        self.assertEqual(estimate.current_bytes, 4004)

    def test_plain_storage_rejects_values_larger_than_a_page(self) -> None:
        ddl = "CREATE TABLE docs (body text STORAGE PLAIN);"
        with self.assertRaisesRegex(ValueError, "PLAIN"):
            estimate_toast_savings(ddl, {"docs.body": ["a" * 9000]})

    def test_jsonb_is_compacted_and_json_is_not(self) -> None:
        value = json.dumps({"repo": "private repo", "tier": "Graded"}, indent=4)
        ddl = "CREATE TABLE t (a json, b jsonb);"
        report = estimate_toast_savings(ddl, {"t.a": [value], "t.b": [value]})
        plain, binary = report.columns
        self.assertEqual(plain.raw_bytes, len(value))
        self.assertLess(binary.raw_bytes, plain.raw_bytes)

    def test_unsampled_columns_are_listed(self) -> None:
        report = estimate_toast_savings("CREATE TABLE t (b text, a text);", {"t.a": []})
        self.assertEqual(report, ToastReport((), ("t.a", "t.b")))

    def test_output_is_deterministic_and_serialisable(self) -> None:
        samples = {"docs.body": [REPEATED, noise(3000)]}
        first = estimate_toast_savings(DDL, samples)
        self.assertEqual(first, estimate_toast_savings(DDL, samples))
        self.assertEqual(json.loads(json.dumps(first.to_dict()))["columns"][0]["column"], "body")


class TestInvalidInput(unittest.TestCase):
    def test_bad_options(self) -> None:
        for options in (
            {"default_compression": "zstd"},
            {"threshold": 10},
            {"threshold": 2000.0},
            {"min_savings": 1.5},
            {"min_savings": float("nan")},
            {"row_counts": {"docs": -1}},
            {"row_counts": {"missing": 1}},
        ):
            with self.subTest(options=options), self.assertRaises(ValueError):
                estimate_toast_savings(DDL, {}, **options)

    def test_unknown_column(self) -> None:
        with self.assertRaisesRegex(ValueError, "docs.title"):
            estimate_toast_savings(DDL, {"docs.title": ["x"]})

    def test_wrong_sample_types(self) -> None:
        for values in ("abc", [b"abc"], [1]):
            with self.subTest(values=values), self.assertRaises(TypeError):
                estimate_toast_savings(DDL, {"docs.body": values})

    def test_invalid_json_message_omits_the_sample(self) -> None:
        for value in ("{secret", '{"a": NaN}'):
            with self.subTest(value=value), self.assertRaises(ValueError) as caught:
                estimate_toast_savings("CREATE TABLE t (a jsonb);", {"t.a": [value]})
            self.assertEqual(str(caught.exception), "t.a: sample is not a valid jsonb value")

    def test_unencodable_and_oversized_samples(self) -> None:
        for value in ("\ud800", "a" * (MAX_SAMPLE_BYTES + 1)):
            with self.subTest(length=len(value)), self.assertRaises(ValueError):
                estimate_toast_savings(DDL, {"docs.body": [value]})


class TestRenderMarkdown(unittest.TestCase):
    def test_report_with_statements_and_unsampled_columns(self) -> None:
        ddl = "CREATE TABLE docs (body text STORAGE EXTERNAL, note text);"
        text = render_markdown(estimate_toast_savings(ddl, {"docs.body": [REPEATED]}))
        self.assertIn("| docs.body | text |", text)
        self.assertIn("SET COMPRESSION lz4;", text)
        self.assertIn("- docs.note", text)
        self.assertTrue(text.endswith("Prepared by The Ormas team.\n"))

    def test_empty_report(self) -> None:
        text = render_markdown(ToastReport((), ()))
        self.assertIn("No sampled payload columns.", text)
        self.assertNotIn("```", text)


if __name__ == "__main__":
    unittest.main()
