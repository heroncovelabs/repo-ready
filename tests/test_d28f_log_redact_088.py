import json
import unittest

from repo_ready.d28f_log_redact_088 import (
    MAX_DEPTH,
    REDACTED,
    RedactedRecord,
    RedactedText,
    redact_json_line,
    redact_record,
    redact_text,
)

# Credential-shaped literals are assembled at run time so no file contains a real-looking secret.
SK_TOKEN = "sk" + "-" + "a1B2c3D4e5F6g7H8i9J0"
GHP_TOKEN = "gh" + "p_" + "A1b2C3d4E5f6G7h8I9j0K1l2"
AWS_KEY = "AK" + "IA" + "0123456789ABCDEF"
SLACK_TOKEN = "xox" + "b-" + "1" * 12
BEARER = "Bearer " + "abc.DEF_123-xyz~+/=="


class TestRedactTextHappyPath(unittest.TestCase):
    def test_bearer_token_is_redacted_and_keeps_scheme(self) -> None:
        result = redact_text("Authorization: " + BEARER)
        self.assertEqual(result.text, "Authorization: Bearer " + REDACTED)
        self.assertEqual(result.counts, (("bearer_token", 1),))

    def test_bearer_scheme_is_case_insensitive(self) -> None:
        result = redact_text("bearer abc123")
        self.assertEqual(result.text, "bearer " + REDACTED)

    def test_vendor_tokens_are_redacted(self) -> None:
        for token in (SK_TOKEN, GHP_TOKEN, AWS_KEY, SLACK_TOKEN):
            with self.subTest(token=token[:4]):
                result = redact_text(f"value={token} end")
                self.assertNotIn(token, result.text)
                self.assertIn(REDACTED, result.text)

    def test_credential_pair_keeps_key_and_quote(self) -> None:
        self.assertEqual(redact_text("api_key=hunter2").text, "api_key=" + REDACTED)
        self.assertEqual(redact_text("x-api-key: hunter2").text, "x-api-key: " + REDACTED)
        self.assertEqual(redact_text('{"password": "hunter 2"}').text, '{"password": "' + REDACTED + '"}')
        self.assertEqual(redact_text("token='abc'").text, "token='" + REDACTED + "'")

    def test_credential_pair_value_stops_at_delimiter(self) -> None:
        self.assertEqual(redact_text("secret=abc, next=1").text, "secret=" + REDACTED + ", next=1")

    def test_url_credentials_are_redacted(self) -> None:
        result = redact_text("connect https://alice:s3cr3t@db.example.com/x")
        self.assertEqual(result.text, "connect https://" + REDACTED + "@db.example.com/x")
        self.assertEqual(result.counts, (("url_credentials", 1),))

    def test_email_is_redacted(self) -> None:
        result = redact_text("user jane.doe+ops@example.co.uk logged in")
        self.assertEqual(result.text, "user " + REDACTED + " logged in")
        self.assertEqual(result.counts, (("email", 1),))

    def test_multiple_kinds_are_counted_in_sorted_order(self) -> None:
        text = f"{BEARER} a@b.io {SK_TOKEN} password=pw"
        result = redact_text(text)
        self.assertEqual(
            result.counts,
            (("bearer_token", 1), ("credential_pair", 1), ("email", 1), ("vendor_token", 1)),
        )
        self.assertEqual(result.total, 4)

    def test_redaction_is_idempotent(self) -> None:
        once = redact_text(f"{BEARER} x@y.org token=abc {SK_TOKEN}")
        twice = redact_text(once.text)
        self.assertEqual(twice.text, once.text)
        self.assertEqual(twice.total, 0)

    def test_result_is_frozen_dataclass(self) -> None:
        result = redact_text("plain")
        self.assertIsInstance(result, RedactedText)
        with self.assertRaises(AttributeError):
            result.text = "other"  # type: ignore[misc]


class TestRedactTextEdgeCases(unittest.TestCase):
    def test_empty_string_is_unchanged(self) -> None:
        result = redact_text("")
        self.assertEqual(result.text, "")
        self.assertEqual(result.counts, ())
        self.assertEqual(result.total, 0)

    def test_plain_text_is_unchanged(self) -> None:
        result = redact_text("GET /health 200 in 3ms")
        self.assertEqual(result.text, "GET /health 200 in 3ms")
        self.assertEqual(result.total, 0)

    def test_vendor_prefix_inside_longer_word_is_not_redacted(self) -> None:
        text = "task-" + "a" * 20
        self.assertEqual(redact_text(text).text, text)

    def test_short_vendor_candidate_is_not_redacted(self) -> None:
        text = "sk-short"
        self.assertEqual(redact_text(text).text, text)

    def test_bearer_without_token_is_not_redacted(self) -> None:
        self.assertEqual(redact_text("bearer").text, "bearer")

    def test_already_redacted_credential_pair_is_not_counted(self) -> None:
        result = redact_text("password=" + REDACTED)
        self.assertEqual(result.text, "password=" + REDACTED)
        self.assertEqual(result.total, 0)

    def test_deterministic_repeated_calls(self) -> None:
        text = f"{BEARER} {SK_TOKEN} u@v.com"
        self.assertEqual(redact_text(text), redact_text(text))

    def test_non_str_text_raises_type_error(self) -> None:
        for bad in (None, b"bytes", 12, ["list"], {"k": "v"}):
            with self.subTest(bad=type(bad).__name__):
                with self.assertRaises(TypeError):
                    redact_text(bad)  # type: ignore[arg-type]

    def test_str_subclass_is_rejected(self) -> None:
        class Sneaky(str):
            pass

        with self.assertRaises(TypeError):
            redact_text(Sneaky("password=x"))  # type: ignore[arg-type]


class TestRedactRecordHappyPath(unittest.TestCase):
    def test_sensitive_keys_are_replaced_entirely(self) -> None:
        record = {"password": "pw", "api-key": "k", "Authorization": BEARER, "msg": "ok"}
        result = redact_record(record)
        self.assertIsInstance(result, RedactedRecord)
        self.assertEqual(
            result.record,
            {"password": REDACTED, "api-key": REDACTED, "Authorization": REDACTED, "msg": "ok"},
        )
        self.assertEqual(result.counts, (("sensitive_key", 3),))

    def test_nested_objects_and_lists_are_redacted(self) -> None:
        record = {
            "req": {"headers": [f"Bearer {'x' * 8}", {"token": "t"}], "user": "bob@example.com"},
            "n": 1,
        }
        result = redact_record(record)
        self.assertEqual(
            result.record,
            {
                "req": {
                    "headers": ["Bearer " + REDACTED, {"token": REDACTED}],
                    "user": REDACTED,
                },
                "n": 1,
            },
        )
        self.assertEqual(result.counts, (("bearer_token", 1), ("email", 1), ("sensitive_key", 1)))

    def test_scalars_pass_through_unchanged(self) -> None:
        record = {"a": None, "b": True, "c": False, "d": 0, "e": -(10**30), "f": 1.5, "g": []}
        result = redact_record(record)
        self.assertEqual(result.record, record)
        self.assertEqual(result.counts, ())

    def test_tuple_becomes_list_and_key_order_is_preserved(self) -> None:
        result = redact_record({"z": (1, 2), "a": "x"})
        self.assertEqual(result.record, {"z": [1, 2], "a": "x"})
        self.assertEqual(list(result.record), ["z", "a"])

    def test_input_is_not_mutated(self) -> None:
        inner = {"password": "pw"}
        record = {"inner": inner}
        redact_record(record)
        self.assertEqual(record, {"inner": {"password": "pw"}})
        self.assertEqual(inner, {"password": "pw"})

    def test_output_is_deterministic(self) -> None:
        record = {"m": f"{SK_TOKEN} a@b.io", "k": {"secret": "s"}}
        first = redact_record(record)
        self.assertEqual(first, redact_record(record))
        self.assertEqual(json.dumps(first.record, sort_keys=True), json.dumps(redact_record(record).record, sort_keys=True))

    def test_empty_record_is_valid(self) -> None:
        result = redact_record({})
        self.assertEqual(result.record, {})
        self.assertEqual(result.counts, ())

    def test_none_under_sensitive_key_is_kept(self) -> None:
        result = redact_record({"password": None})
        self.assertEqual(result.record, {"password": None})
        self.assertEqual(result.total, 0)

    def test_empty_string_under_sensitive_key_is_redacted(self) -> None:
        result = redact_record({"token": ""})
        self.assertEqual(result.record, {"token": REDACTED})

    def test_nesting_at_max_depth_is_allowed(self) -> None:
        record: dict = {}
        cursor = record
        for _ in range(MAX_DEPTH - 1):
            cursor["n"] = {}
            cursor = cursor["n"]
        cursor["leaf"] = "ok"
        self.assertEqual(redact_record(record).total, 0)


class TestRedactRecordInvalidInput(unittest.TestCase):
    def test_non_mapping_record_raises_type_error(self) -> None:
        for bad in (None, [], "x", 3, ("a", 1)):
            with self.subTest(bad=type(bad).__name__):
                with self.assertRaises(TypeError):
                    redact_record(bad)  # type: ignore[arg-type]

    def test_non_str_key_raises_type_error(self) -> None:
        for bad_key in (1, None, ("a",), b"k"):
            with self.subTest(key=type(bad_key).__name__):
                with self.assertRaises(TypeError):
                    redact_record({bad_key: "v"})  # type: ignore[dict-item]

    def test_non_str_key_in_nested_mapping_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            redact_record({"outer": {1: "v"}})

    def test_unsupported_value_types_raise_type_error(self) -> None:
        for bad in (set(), {1}, b"bytes", object(), frozenset(), lambda: None):
            with self.subTest(bad=type(bad).__name__):
                with self.assertRaises(TypeError):
                    redact_record({"v": bad})  # type: ignore[dict-item]

    def test_list_containing_list_does_not_break_hashing(self) -> None:
        # Must fail with the documented error rather than a hashing TypeError from set().
        with self.assertRaises(TypeError):
            redact_record({"v": [[1, 2], {3}]})  # type: ignore[list-item]

    def test_nan_and_infinity_raise_value_error(self) -> None:
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    redact_record({"v": bad})

    def test_huge_int_is_accepted_without_overflow(self) -> None:
        big = 10**400
        result = redact_record({"v": big})
        self.assertEqual(result.record["v"], big)

    def test_excessive_nesting_raises_value_error(self) -> None:
        record: dict = {}
        cursor = record
        for _ in range(MAX_DEPTH + 5):
            cursor["n"] = {}
            cursor = cursor["n"]
        with self.assertRaises(ValueError):
            redact_record(record)

    def test_self_referencing_record_raises_value_error(self) -> None:
        cyc: list = []
        cyc.append(cyc)
        with self.assertRaises(ValueError):
            redact_record({"v": cyc})

    def test_self_referencing_mapping_raises_value_error(self) -> None:
        cyc: dict = {}
        cyc["me"] = cyc
        with self.assertRaises(ValueError):
            redact_record(cyc)


class TestRedactJsonLine(unittest.TestCase):
    def test_valid_line_is_parsed_and_redacted(self) -> None:
        line = json.dumps({"level": "info", "password": "pw", "msg": "mail a@b.io"})
        result = redact_json_line(line)
        self.assertEqual(result.record, {"level": "info", "password": REDACTED, "msg": "mail " + REDACTED})
        self.assertEqual(result.counts, (("email", 1), ("sensitive_key", 1)))

    def test_empty_object_line(self) -> None:
        self.assertEqual(redact_json_line("{}").record, {})

    def test_malformed_json_raises_value_error(self) -> None:
        for bad in ("", "{", "not json", '{"a": 1,}'):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    redact_json_line(bad)

    def test_non_object_json_raises_value_error(self) -> None:
        for bad in ("[]", '"text"', "1", "null", "true"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    redact_json_line(bad)

    def test_nan_constant_in_json_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            redact_json_line('{"v": NaN}')
        with self.assertRaises(ValueError):
            redact_json_line('{"v": Infinity}')

    def test_non_str_line_raises_type_error(self) -> None:
        for bad in (None, b"{}", 1, {}):
            with self.subTest(bad=type(bad).__name__):
                with self.assertRaises(TypeError):
                    redact_json_line(bad)  # type: ignore[arg-type]

    def test_deeply_nested_json_line_raises_value_error(self) -> None:
        line = "{" + '"a":[' * 5000 + "]" * 5000 + "}"
        with self.assertRaises(ValueError):
            redact_json_line(line)


if __name__ == "__main__":
    unittest.main()
