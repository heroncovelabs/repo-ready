import json
import unittest

from repo_ready.d30b_log_redact_238 import (
    MAX_DEPTH,
    REDACTED,
    LogRedactError,
    RedactedRecord,
    redact_json_line,
    redact_record,
    redact_text,
)


class RedactTextTests(unittest.TestCase):
    def test_bearer_token_is_masked_and_prefix_kept(self) -> None:
        self.assertEqual(redact_text("Authorization: Bearer abc.def-123+/=~"), f"Authorization: Bearer {REDACTED}")

    def test_bearer_is_case_insensitive(self) -> None:
        self.assertEqual(redact_text("auth BEARER tok123"), f"auth BEARER {REDACTED}")

    def test_key_value_credentials_are_masked(self) -> None:
        self.assertEqual(redact_text("api_key=abc123"), f"api_key={REDACTED}")
        self.assertEqual(redact_text("password: hunter2"), f"password: {REDACTED}")
        self.assertEqual(redact_text('"token": "xyz"'), f'"token": "{REDACTED}"')
        self.assertEqual(redact_text("access-token=zzz&x=1"), f"access-token={REDACTED}&x=1")

    def test_api_key_shapes_are_masked(self) -> None:
        self.assertEqual(redact_text("key sk-abcdefghijklmnop1234 used"), f"key {REDACTED} used")
        self.assertEqual(redact_text("pk_live_0123456789abcdef"), REDACTED)

    def test_url_credentials_are_masked(self) -> None:
        self.assertEqual(
            redact_text("connect https://bob:s3cret@example.com/db"),
            f"connect https://{REDACTED}@example.com/db",
        )

    def test_email_is_masked(self) -> None:
        self.assertEqual(redact_text("user jane.doe+x@example.co.uk logged in"), f"user {REDACTED} logged in")

    def test_plain_text_is_unchanged(self) -> None:
        text = "request finished in 12ms with status 200"
        self.assertEqual(redact_text(text), text)

    def test_empty_string_is_unchanged(self) -> None:
        self.assertEqual(redact_text(""), "")

    def test_rejects_non_str(self) -> None:
        for bad in (None, b"bytes", 3, ["x"]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                redact_text(bad)  # type: ignore[arg-type]

    def test_is_deterministic(self) -> None:
        text = "Bearer aaa token=bbb bob@example.com"
        self.assertEqual(redact_text(text), redact_text(text))


class RedactRecordTests(unittest.TestCase):
    def test_secret_keys_are_replaced(self) -> None:
        result = redact_record({"password": "p", "api_key": "k", "Authorization": "Bearer x", "msg": "ok"})
        self.assertIsInstance(result, RedactedRecord)
        self.assertEqual(
            result.data,
            {"password": REDACTED, "api_key": REDACTED, "Authorization": REDACTED, "msg": "ok"},
        )
        self.assertEqual(result.redactions, 3)

    def test_none_secret_value_stays_none(self) -> None:
        self.assertEqual(redact_record({"token": None}).data, {"token": None})

    def test_nested_mappings_and_lists_are_walked(self) -> None:
        record = {
            "req": {"headers": {"x-api-key": "k1"}, "users": ["a@example.com", "plain"]},
            "items": [{"secret": "s"}, 5, True, None, 1.5],
        }
        result = redact_record(record)
        self.assertEqual(
            result.data,
            {
                "req": {"headers": {"x-api-key": REDACTED}, "users": [REDACTED, "plain"]},
                "items": [{"secret": REDACTED}, 5, True, None, 1.5],
            },
        )

    def test_tuples_become_lists(self) -> None:
        self.assertEqual(redact_record({"a": ("x@example.com",)}).data, {"a": [REDACTED]})

    def test_input_is_not_mutated(self) -> None:
        record = {"password": "p", "nested": {"msg": "mail bob@example.com"}}
        redact_record(record)
        self.assertEqual(record, {"password": "p", "nested": {"msg": "mail bob@example.com"}})

    def test_empty_record(self) -> None:
        result = redact_record({})
        self.assertEqual(result, RedactedRecord(data={}, redactions=0))

    def test_no_redactions_counted_for_clean_record(self) -> None:
        self.assertEqual(redact_record({"msg": "hello", "n": 1}).redactions, 0)

    def test_text_redactions_are_counted_per_value(self) -> None:
        result = redact_record({"a": "bob@example.com", "b": "bob@example.com and eve@example.com"})
        self.assertEqual(result.redactions, 2)

    def test_rejects_non_mapping(self) -> None:
        for bad in (None, [], "x", 1):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                redact_record(bad)  # type: ignore[arg-type]

    def test_rejects_non_string_keys(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_record({1: "x"})  # type: ignore[dict-item]

    def test_rejects_unsupported_value_type(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_record({"obj": object()})

    def test_rejects_nan(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_record({"x": float("nan")})

    def test_depth_limit_boundary(self) -> None:
        ok: object = "leaf"
        for _ in range(MAX_DEPTH - 1):
            ok = {"n": ok}
        redact_record({"root": ok})  # must not raise

        too_deep: object = "leaf"
        for _ in range(MAX_DEPTH + 5):
            too_deep = [too_deep]
        with self.assertRaises(LogRedactError):
            redact_record({"root": too_deep})


class RedactJsonLineTests(unittest.TestCase):
    def test_output_is_canonical_and_redacted(self) -> None:
        line = '{"token":"t","msg":"Bearer zzz for bob@example.com","level":"info"}'
        out = redact_json_line(line)
        self.assertEqual(out, json.dumps(json.loads(out), sort_keys=True, separators=(",", ":")))
        self.assertEqual(
            json.loads(out),
            {"level": "info", "msg": f"Bearer {REDACTED} for {REDACTED}", "token": REDACTED},
        )

    def test_same_input_gives_same_output_regardless_of_key_order(self) -> None:
        a = redact_json_line('{"b":1,"a":2}')
        b = redact_json_line('{"a":2,"b":1}')
        self.assertEqual(a, b)
        self.assertEqual(a, '{"a":2,"b":1}')

    def test_empty_object(self) -> None:
        self.assertEqual(redact_json_line("{}"), "{}")

    def test_non_ascii_text_is_kept(self) -> None:
        self.assertEqual(json.loads(redact_json_line('{"m":"héllo"}')), {"m": "héllo"})

    def test_rejects_non_str(self) -> None:
        with self.assertRaises(TypeError):
            redact_json_line(b"{}")  # type: ignore[arg-type]

    def test_rejects_empty_or_blank_line(self) -> None:
        for bad in ("", "   \n"):
            with self.subTest(bad=bad), self.assertRaises(LogRedactError):
                redact_json_line(bad)

    def test_rejects_malformed_json(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_json_line('{"a": ')

    def test_rejects_non_object_json(self) -> None:
        for bad in ("[1,2]", '"text"', "42", "null", "true"):
            with self.subTest(bad=bad), self.assertRaises(LogRedactError):
                redact_json_line(bad)

    def test_rejects_non_finite_constants(self) -> None:
        for bad in ('{"x": NaN}', '{"x": Infinity}', '{"x": -Infinity}'):
            with self.subTest(bad=bad), self.assertRaises(LogRedactError):
                redact_json_line(bad)

    def test_error_is_value_error_subclass(self) -> None:
        self.assertTrue(issubclass(LogRedactError, ValueError))


if __name__ == "__main__":
    unittest.main()
