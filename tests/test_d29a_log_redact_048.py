import json
import unittest

from repo_ready.d29a_log_redact_048 import (
    MAX_DEPTH,
    REDACTED,
    RecordRedaction,
    TextRedaction,
    redact_json_line,
    redact_record,
    redact_text,
)

AWS = "AKIA" + "A" * 16
GHP = "ghp_" + "b" * 36
SLACK = "xoxb-" + "1" * 12
SK = "sk-" + "c" * 24


class TestRedactText(unittest.TestCase):
    def test_bearer_token_is_replaced(self) -> None:
        result = redact_text("auth Bearer abc.def-123== done")
        self.assertEqual(result, TextRedaction(text=f"auth Bearer {REDACTED} done", count=1))

    def test_bearer_is_case_insensitive(self) -> None:
        self.assertEqual(redact_text("bearer xyz").text, f"Bearer {REDACTED}")

    def test_url_credentials_are_replaced(self) -> None:
        result = redact_text("connect https://user:hunter2@example.com/db")
        self.assertEqual(result.text, f"connect https://{REDACTED}@example.com/db")
        self.assertEqual(result.count, 1)

    def test_url_without_credentials_is_untouched(self) -> None:
        self.assertEqual(redact_text("see https://example.com/a"), TextRedaction("see https://example.com/a", 0))

    def test_token_shapes_are_replaced(self) -> None:
        for token in (AWS, GHP, SLACK, SK):
            with self.subTest(token=token[:6]):
                result = redact_text(f"value={token} end")
                self.assertNotIn(token, result.text)
                self.assertIn(REDACTED, result.text)

    def test_token_shape_needs_word_boundary(self) -> None:
        text = "task-" + "d" * 30
        self.assertEqual(redact_text(text), TextRedaction(text, 0))

    def test_key_value_pairs_are_replaced(self) -> None:
        cases = {
            "api_key=abc123": f"api_key={REDACTED}",
            "apikey: xyz": f"apikey: {REDACTED}",
            "password='p4ss'": f"password='{REDACTED}'",
            'token": "tk-9"': f'token": "{REDACTED}"',
            "client-secret=s3cr3t;": f"client-secret={REDACTED};",
        }
        for raw, expected in cases.items():
            with self.subTest(raw=raw):
                self.assertEqual(redact_text(raw).text, expected)

    def test_email_is_replaced(self) -> None:
        result = redact_text("user jane.doe+ops@example.org logged in")
        self.assertEqual(result, TextRedaction(f"user {REDACTED} logged in", 1))

    def test_empty_string(self) -> None:
        self.assertEqual(redact_text(""), TextRedaction("", 0))

    def test_plain_text_unchanged(self) -> None:
        self.assertEqual(redact_text("hello world"), TextRedaction("hello world", 0))

    def test_redaction_is_idempotent(self) -> None:
        once = redact_text(f"Bearer abc password=x {AWS} a@b.co")
        twice = redact_text(once.text)
        self.assertEqual(twice.text, once.text)
        self.assertEqual(twice.count, 0)

    def test_deterministic(self) -> None:
        text = f"Bearer t1 {GHP} x@y.io"
        self.assertEqual(redact_text(text), redact_text(text))

    def test_non_str_text_raises_type_error(self) -> None:
        for bad in (None, b"Bearer x", 5, ["Bearer x"]):
            with self.subTest(bad=type(bad).__name__):
                with self.assertRaises(TypeError):
                    redact_text(bad)  # type: ignore[arg-type]

    def test_str_subclass_is_rejected(self) -> None:
        class MyStr(str):
            pass

        with self.assertRaises(TypeError):
            redact_text(MyStr("x"))


class TestRedactRecord(unittest.TestCase):
    def test_empty_record(self) -> None:
        self.assertEqual(redact_record({}), RecordRedaction(record={}, count=0))

    def test_sensitive_key_value_is_replaced_entirely(self) -> None:
        result = redact_record({"password": "hunter2", "msg": "ok"})
        self.assertEqual(result.record, {"password": REDACTED, "msg": "ok"})
        self.assertEqual(result.count, 1)

    def test_sensitive_key_matches_hyphen_and_case(self) -> None:
        result = redact_record({"X-API-Key": "k", "Authorization": "Basic zz"})
        self.assertEqual(result.record, {"X-API-Key": REDACTED, "Authorization": REDACTED})

    def test_sensitive_key_with_none_stays_none(self) -> None:
        self.assertEqual(redact_record({"token": None}).record, {"token": None})

    def test_sensitive_key_with_non_string_scalar_is_redacted(self) -> None:
        self.assertEqual(redact_record({"secret": 12345}).record, {"secret": REDACTED})

    def test_sensitive_key_with_nested_mapping_recurses(self) -> None:
        result = redact_record({"credentials": {"user": "a", "pass": "b"}})
        self.assertEqual(result.record, {"credentials": {"user": "a", "pass": "b"}})

    def test_nested_strings_in_lists_and_maps_are_scanned(self) -> None:
        record = {
            "event": {"headers": [f"Bearer {GHP}", "ok"], "to": "ops@example.com"},
            "n": 3,
        }
        result = redact_record(record)
        self.assertEqual(
            result.record,
            {"event": {"headers": [f"Bearer {REDACTED}", "ok"], "to": REDACTED}, "n": 3},
        )
        self.assertEqual(result.count, 2)

    def test_tuples_are_accepted_and_returned_as_lists(self) -> None:
        self.assertEqual(redact_record({"a": ("x", 1)}).record, {"a": ["x", 1]})

    def test_scalars_pass_through(self) -> None:
        record = {"b": True, "z": None, "i": 10**30, "f": 1.5, "s": ""}
        self.assertEqual(redact_record(record).record, record)

    def test_key_order_is_preserved(self) -> None:
        record = {"zeta": 1, "alpha": 2, "mid": "x"}
        self.assertEqual(list(redact_record(record).record), ["zeta", "alpha", "mid"])

    def test_input_is_not_modified(self) -> None:
        record = {"password": "p", "nested": {"msg": "a@b.co"}}
        redact_record(record)
        self.assertEqual(record, {"password": "p", "nested": {"msg": "a@b.co"}})

    def test_non_mapping_record_raises_type_error(self) -> None:
        for bad in (None, [], "x", 3, ("a", 1)):
            with self.subTest(bad=type(bad).__name__):
                with self.assertRaises(TypeError):
                    redact_record(bad)  # type: ignore[arg-type]

    def test_non_str_key_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            redact_record({1: "x"})  # type: ignore[dict-item]
        with self.assertRaises(TypeError):
            redact_record({"outer": {("a",): "x"}})  # type: ignore[dict-item]

    def test_unsupported_value_types_raise_type_error(self) -> None:
        bad_values = [{1, 2}, b"bytes", object(), frozenset(), 1 + 2j]
        for bad in bad_values:
            with self.subTest(bad=type(bad).__name__):
                with self.assertRaises(TypeError):
                    redact_record({"v": bad})
        with self.assertRaises(TypeError):
            redact_record({"v": [["ok", {"x"}]]})

    def test_non_finite_float_raises_value_error(self) -> None:
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    redact_record({"v": bad})

    def test_huge_int_is_accepted_without_overflow(self) -> None:
        self.assertEqual(redact_record({"v": 10**400}).record, {"v": 10**400})

    def test_cycle_raises_value_error(self) -> None:
        record: dict = {}
        record["self"] = record
        with self.assertRaises(ValueError):
            redact_record(record)
        items: list = []
        items.append(items)
        with self.assertRaises(ValueError):
            redact_record({"l": items})

    def test_shared_non_cyclic_reference_is_allowed(self) -> None:
        shared = {"msg": "ok"}
        self.assertEqual(redact_record({"a": shared, "b": shared}).record, {"a": {"msg": "ok"}, "b": {"msg": "ok"}})

    def test_depth_limit(self) -> None:
        ok: dict = {}
        cur = ok
        for _ in range(MAX_DEPTH - 1):
            nxt: dict = {}
            cur["n"] = nxt
            cur = nxt
        redact_record(ok)
        deep: dict = {}
        cur = deep
        for _ in range(MAX_DEPTH + 1):
            nxt = {}
            cur["n"] = nxt
            cur = nxt
        with self.assertRaises(ValueError):
            redact_record(deep)


class TestRedactJsonLine(unittest.TestCase):
    def test_redacts_and_keeps_key_order(self) -> None:
        line = json.dumps({"level": "info", "auth": "Bearer abc", "msg": "mail a@b.co"})
        self.assertEqual(
            redact_json_line(line),
            json.dumps({"level": "info", "auth": f"Bearer {REDACTED}", "msg": f"mail {REDACTED}"}, separators=(",", ":")),
        )

    def test_output_is_compact_and_unicode_preserved(self) -> None:
        self.assertEqual(redact_json_line('{"m": "héllo"}'), '{"m":"héllo"}')

    def test_empty_object(self) -> None:
        self.assertEqual(redact_json_line("{}"), "{}")

    def test_invalid_json_raises_value_error(self) -> None:
        for bad in ("", "{", "not json", '{"a": 1} trailing'):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    redact_json_line(bad)

    def test_non_object_json_raises_value_error(self) -> None:
        for bad in ("[]", "1", '"s"', "null", "true"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    redact_json_line(bad)

    def test_nan_literal_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            redact_json_line('{"v": NaN}')
        with self.assertRaises(ValueError):
            redact_json_line('{"v": Infinity}')

    def test_deep_json_raises_value_error(self) -> None:
        line = "{" + '"a":[' * 5000 + "]" * 5000 + "}"
        with self.assertRaises(ValueError):
            redact_json_line(line)

    def test_non_str_line_raises_type_error(self) -> None:
        for bad in (None, b"{}", {}, 3):
            with self.subTest(bad=type(bad).__name__):
                with self.assertRaises(TypeError):
                    redact_json_line(bad)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
