import json
import unittest

from repo_ready.harness_eval_jsonl_stream_compactor import (
    CompactionError,
    CompactionResult,
    compact_jsonl,
    compact_lines,
)


def _jsonl(*records: dict) -> str:
    return "".join(json.dumps(record) + "\n" for record in records)


class TestCompactJsonl(unittest.TestCase):
    def test_keeps_latest_record_per_key_in_log_order(self) -> None:
        text = _jsonl(
            {"key": "public repo", "status": "queued"},
            {"key": "private repo", "status": "queued"},
            {"key": "public repo", "status": "Graded"},
            {"key": "release", "status": "queued"},
        )
        result = compact_jsonl(text)
        self.assertEqual(
            [record["key"] for record in result.records],
            ["private repo", "public repo", "release"],
        )
        self.assertEqual(result.records[1]["status"], "Graded")
        self.assertEqual(result.superseded, 1)
        self.assertEqual(result.kept, 3)
        self.assertEqual(result.lines_read, 4)

    def test_lines_are_emitted_verbatim(self) -> None:
        text = '  {"z": 1, "key": "public repo",   "a": 2}  \n'
        result = compact_jsonl(text)
        self.assertEqual(result.lines, ('{"z": 1, "key": "public repo",   "a": 2}',))
        self.assertEqual(result.to_jsonl(), '{"z": 1, "key": "public repo",   "a": 2}\n')

    def test_empty_input(self) -> None:
        result = compact_jsonl("")
        self.assertEqual(result, CompactionResult((), (), 0, 0, 0, 0))
        self.assertEqual(result.to_jsonl(), "")

    def test_blank_lines_are_skipped_and_counted(self) -> None:
        text = '\n{"key": 1}\n   \n{"key": 1, "v": 2}\n'
        result = compact_jsonl(text)
        self.assertEqual(result.records, ({"key": 1, "v": 2},))
        self.assertEqual(result.blank_lines, 2)
        self.assertEqual(result.lines_read, 4)

    def test_composite_key(self) -> None:
        text = _jsonl(
            {"repo": "public repo", "task": 1, "state": "open"},
            {"repo": "private repo", "task": 1, "state": "open"},
            {"repo": "public repo", "task": 1, "state": "Graded"},
        )
        result = compact_jsonl(text, ("repo", "task"))
        self.assertEqual(
            [(r["repo"], r["state"]) for r in result.records],
            [("private repo", "open"), ("public repo", "Graded")],
        )

    def test_string_and_integer_keys_are_distinct(self) -> None:
        result = compact_jsonl(_jsonl({"key": 1}, {"key": "1"}))
        self.assertEqual(result.kept, 2)
        self.assertEqual(result.superseded, 0)

    def test_tombstone_deletes_key(self) -> None:
        text = _jsonl(
            {"key": "public repo", "v": 1},
            {"key": "private repo", "v": 1},
            {"key": "public repo", "deleted": True},
        )
        result = compact_jsonl(text, tombstone_field="deleted")
        self.assertEqual(result.records, ({"key": "private repo", "v": 1},))
        self.assertEqual(result.deleted, 2)
        self.assertEqual(result.superseded, 0)

    def test_record_after_tombstone_revives_key(self) -> None:
        text = _jsonl(
            {"key": "a", "v": 1},
            {"key": "a", "deleted": True},
            {"key": "b", "v": 1},
            {"key": "a", "v": 2},
        )
        result = compact_jsonl(text, tombstone_field="deleted")
        self.assertEqual(result.records, ({"key": "b", "v": 1}, {"key": "a", "v": 2}))

    def test_false_tombstone_is_an_ordinary_record(self) -> None:
        text = _jsonl({"key": "a", "deleted": False})
        result = compact_jsonl(text, tombstone_field="deleted")
        self.assertEqual(result.kept, 1)
        self.assertEqual(result.deleted, 0)

    def test_tombstone_for_unknown_key_is_dropped(self) -> None:
        result = compact_jsonl(_jsonl({"key": "a", "deleted": True}), tombstone_field="deleted")
        self.assertEqual(result.kept, 0)
        self.assertEqual(result.deleted, 1)

    def test_tombstone_field_is_ignored_when_not_configured(self) -> None:
        result = compact_jsonl(_jsonl({"key": "a", "deleted": True}))
        self.assertEqual(result.kept, 1)

    def test_counts_account_for_every_line(self) -> None:
        text = _jsonl(
            {"key": "a"}, {"key": "a"}, {"key": "b"}, {"key": "b", "gone": True}, {"key": "c"}
        ) + "\n"
        result = compact_jsonl(text, tombstone_field="gone")
        total = result.kept + result.superseded + result.deleted + result.blank_lines
        self.assertEqual(total, result.lines_read)

    def test_is_deterministic_and_idempotent(self) -> None:
        text = _jsonl(*({"key": i % 3, "n": i} for i in range(10)))
        first = compact_jsonl(text)
        self.assertEqual(first, compact_jsonl(text))
        again = compact_jsonl(first.to_jsonl())
        self.assertEqual(again.lines, first.lines)
        self.assertEqual(again.superseded, 0)

    def test_compact_lines_accepts_any_iterable(self) -> None:
        lines = iter(['{"key": "x", "v": 1}', '{"key": "x", "v": 2}'])
        result = compact_lines(lines)
        self.assertEqual(result.records, ({"key": "x", "v": 2},))

    def test_crlf_line_endings(self) -> None:
        result = compact_jsonl('{"key": 1}\r\n{"key": 2}\r\n')
        self.assertEqual(result.lines, ('{"key": 1}', '{"key": 2}'))


class TestInvalidInput(unittest.TestCase):
    def assert_line_error(self, text: str, line_number: int, fragment: str, **kwargs) -> None:
        with self.assertRaises(CompactionError) as ctx:
            compact_jsonl(text, **kwargs)
        self.assertEqual(ctx.exception.line_number, line_number)
        self.assertIn(fragment, str(ctx.exception))
        self.assertTrue(str(ctx.exception).startswith(f"line {line_number}: "))

    def test_invalid_json(self) -> None:
        self.assert_line_error('{"key": 1}\n{"key": \n', 2, "invalid JSON")

    def test_non_finite_numbers_rejected(self) -> None:
        self.assert_line_error('{"key": 1, "v": NaN}\n', 1, "invalid JSON")
        self.assert_line_error('{"key": 1, "v": -Infinity}\n', 1, "invalid JSON")

    def test_non_object_line(self) -> None:
        self.assert_line_error("[1, 2]\n", 1, "expected a JSON object, got list")
        self.assert_line_error('"public repo"\n', 1, "got str")

    def test_missing_key_field(self) -> None:
        self.assert_line_error('{"key": 1}\n{"id": 2}\n', 2, "missing key field 'key'")

    def test_invalid_key_value_types(self) -> None:
        for value in ("true", "null", "1.5", "[1]", '{"a": 1}'):
            with self.subTest(value=value):
                self.assert_line_error(f'{{"key": {value}}}\n', 1, "string or integer")

    def test_non_boolean_tombstone(self) -> None:
        self.assert_line_error(
            '{"key": 1, "deleted": 1}\n', 1, "must be a boolean", tombstone_field="deleted"
        )

    def test_non_string_line(self) -> None:
        with self.assertRaises(CompactionError) as ctx:
            compact_lines(['{"key": 1}', b'{"key": 2}'])  # type: ignore[list-item]
        self.assertEqual(ctx.exception.line_number, 2)

    def test_non_string_text(self) -> None:
        with self.assertRaises(CompactionError):
            compact_jsonl(b'{"key": 1}')  # type: ignore[arg-type]

    def test_invalid_key_fields(self) -> None:
        for key_fields in ((), ("",), ("key", "key"), (1,)):
            with self.subTest(key_fields=key_fields):
                with self.assertRaises(CompactionError) as ctx:
                    compact_jsonl("", key_fields)  # type: ignore[arg-type]
                self.assertIsNone(ctx.exception.line_number)

    def test_invalid_tombstone_field(self) -> None:
        with self.assertRaises(CompactionError):
            compact_jsonl("", tombstone_field="")
        with self.assertRaises(CompactionError):
            compact_jsonl("", "key", tombstone_field="key")

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(CompactionError, ValueError))


if __name__ == "__main__":
    unittest.main()
