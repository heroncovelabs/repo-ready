import json
import unittest

from repo_ready.d29a_log_redact_148 import (
    MAX_DEPTH,
    REDACTED,
    LogRedactError,
    redact_json_line,
    redact_record,
    redact_text,
)

# Credential-shaped literals are assembled from parts so no full token sits in the source.
BEARER = "eyJ" + "hbGciOi.payload_part-1/x=="
API_KEY = "sk" + "-" + "a1B2c3D4e5F6g7H8i9J0"
GH_TOKEN = "ghp" + "_" + "a1B2c3D4e5F6g7H8i9J0k1L2"


class RedactTextTests(unittest.TestCase):
    def test_empty_string_is_unchanged(self):
        self.assertEqual(redact_text(""), "")

    def test_plain_text_is_unchanged(self):
        self.assertEqual(redact_text("request finished in 12ms"), "request finished in 12ms")

    def test_bearer_token_is_masked_and_scheme_kept(self):
        self.assertEqual(redact_text("Authorization: Bearer " + BEARER), "Authorization: Bearer " + REDACTED)

    def test_bearer_scheme_is_case_insensitive(self):
        self.assertEqual(redact_text("bearer " + BEARER), "bearer " + REDACTED)

    def test_api_key_shapes_are_masked(self):
        self.assertEqual(redact_text("key " + API_KEY + " end"), "key " + REDACTED + " end")
        self.assertEqual(redact_text(GH_TOKEN), REDACTED)

    def test_short_sk_prefix_is_not_masked(self):
        self.assertEqual(redact_text("sk-short"), "sk-short")

    def test_assignment_values_are_masked_and_keys_kept(self):
        self.assertEqual(redact_text("api_key=abc123"), "api_key=" + REDACTED)
        self.assertEqual(redact_text("password: hunter2"), "password: " + REDACTED)
        self.assertEqual(redact_text('access_token="xyz"'), 'access_token="' + REDACTED + '"')
        self.assertEqual(redact_text("SECRET=s3cr3t;next=1"), "SECRET=" + REDACTED + ";next=1")

    def test_assignment_key_must_start_a_word(self):
        self.assertEqual(redact_text("mytoken=abc"), "mytoken=abc")

    def test_assignment_without_value_is_unchanged(self):
        self.assertEqual(redact_text("password="), "password=")

    def test_url_userinfo_is_masked(self):
        self.assertEqual(
            redact_text("https://bob:hunter2@example.com/x"),
            "https://" + REDACTED + "@example.com/x",
        )

    def test_url_without_password_is_not_treated_as_credentials(self):
        self.assertEqual(redact_text("https://example.com/x"), "https://example.com/x")

    def test_email_is_masked(self):
        self.assertEqual(redact_text("user jane.doe+ops@corp.io logged in"), "user " + REDACTED + " logged in")

    def test_email_inside_url_is_masked_once(self):
        self.assertEqual(redact_text("https://a@b.com"), "https://" + REDACTED)

    def test_multiple_secrets_in_one_string(self):
        text = "Bearer " + BEARER + " for jane@corp.io pwd=abc"
        self.assertEqual(redact_text(text), "Bearer " + REDACTED + " for " + REDACTED + " pwd=" + REDACTED)

    def test_redaction_is_idempotent(self):
        once = redact_text("Bearer " + BEARER + " jane@corp.io")
        self.assertEqual(redact_text(once), once)

    def test_non_string_is_rejected(self):
        for bad in (None, 1, b"Bearer x", ["Bearer x"]):
            with self.subTest(value=bad), self.assertRaises(TypeError):
                redact_text(bad)


class RedactRecordTests(unittest.TestCase):
    def test_empty_record_returns_empty_dict(self):
        self.assertEqual(redact_record({}), {})

    def test_keys_are_sorted_in_result(self):
        result = redact_record({"b": 1, "a": 2, "c": {"z": 1, "y": 2}})
        self.assertEqual(list(result), ["a", "b", "c"])
        self.assertEqual(list(result["c"]), ["y", "z"])

    def test_secret_named_keys_are_fully_masked(self):
        record = {
            "apiKey": "value-one",
            "api_key": "value-two",
            "Authorization": "anything at all",
            "db_password": "hunter2",
            "clientSecret": "s",
            "access_token": "t",
        }
        result = redact_record(record)
        self.assertEqual({key: result[key] for key in record}, {key: REDACTED for key in record})

    def test_empty_secret_value_is_kept(self):
        self.assertEqual(redact_record({"password": ""}), {"password": ""})

    def test_non_string_values_under_secret_keys_are_kept(self):
        self.assertEqual(redact_record({"token_count": 3, "password": None}), {"password": None, "token_count": 3})

    def test_nested_mappings_and_lists_are_redacted(self):
        record = {
            "event": {"headers": [{"value": "Bearer " + BEARER}, "mail jane@corp.io"]},
            "tokens": ["ok", API_KEY],
        }
        result = redact_record(record)
        self.assertEqual(result["event"]["headers"][0], {"value": "Bearer " + REDACTED})
        self.assertEqual(result["event"]["headers"][1], "mail " + REDACTED)
        self.assertEqual(result["tokens"], ["ok", REDACTED])

    def test_tuples_are_returned_as_lists(self):
        self.assertEqual(redact_record({"items": ("a", "b")}), {"items": ["a", "b"]})

    def test_scalars_pass_through(self):
        record = {"n": 0, "f": 1.5, "t": True, "z": None, "neg": -3}
        self.assertEqual(redact_record(record), record)

    def test_input_is_not_mutated(self):
        record = {"msg": "Bearer " + BEARER, "nested": {"password": "x"}}
        redact_record(record)
        self.assertEqual(record, {"msg": "Bearer " + BEARER, "nested": {"password": "x"}})

    def test_non_mapping_is_rejected(self):
        for bad in (None, [], "text", 3):
            with self.subTest(value=bad), self.assertRaises(TypeError):
                redact_record(bad)

    def test_non_string_key_is_rejected(self):
        with self.assertRaises(LogRedactError):
            redact_record({1: "x"})

    def test_nested_non_string_key_is_rejected(self):
        with self.assertRaises(LogRedactError):
            redact_record({"outer": {None: "x"}})

    def test_unsupported_value_type_is_rejected(self):
        with self.assertRaises(LogRedactError):
            redact_record({"obj": object()})

    def test_non_finite_float_is_rejected(self):
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=bad), self.assertRaises(LogRedactError):
                redact_record({"x": bad})

    def test_depth_limit_is_enforced(self):
        deep: dict[str, object] = {}
        node = deep
        for _ in range(MAX_DEPTH + 5):
            child: dict[str, object] = {}
            node["c"] = child
            node = child
        with self.assertRaises(LogRedactError):
            redact_record(deep)

    def test_depth_at_limit_is_allowed(self):
        record: object = "ok"
        for _ in range(MAX_DEPTH - 2):
            record = {"c": record}
        self.assertIsInstance(redact_record(record), dict)  # type: ignore[arg-type]


class RedactJsonLineTests(unittest.TestCase):
    def test_line_is_redacted_with_sorted_compact_keys(self):
        line = json.dumps({"msg": "Bearer " + BEARER, "level": "info", "email": "a@b.co"})
        self.assertEqual(
            redact_json_line(line),
            '{"email":"[REDACTED]","level":"info","msg":"Bearer [REDACTED]"}',
        )

    def test_output_is_valid_json_object(self):
        out = redact_json_line('{"x": {"password": "p"}}')
        self.assertEqual(json.loads(out), {"x": {"password": REDACTED}})

    def test_non_ascii_text_is_kept(self):
        self.assertEqual(redact_json_line('{"msg": "héllo"}'), '{"msg":"héllo"}')

    def test_same_input_gives_same_output(self):
        line = '{"b": "Bearer ' + BEARER + '", "a": 1}'
        self.assertEqual(redact_json_line(line), redact_json_line(line))

    def test_empty_object_line(self):
        self.assertEqual(redact_json_line("{}"), "{}")

    def test_invalid_json_is_rejected(self):
        for bad in ("", "   ", "{not json}", '{"a": 1', "null"):
            with self.subTest(line=bad), self.assertRaises(LogRedactError):
                redact_json_line(bad)

    def test_json_non_object_is_rejected(self):
        for bad in ("[]", '"text"', "3", "true"):
            with self.subTest(line=bad), self.assertRaises(LogRedactError):
                redact_json_line(bad)

    def test_nan_literal_is_rejected(self):
        with self.assertRaises(LogRedactError):
            redact_json_line('{"x": NaN}')

    def test_deeply_nested_line_is_rejected(self):
        line = "{" * 5000 + "}" * 5000
        with self.assertRaises(LogRedactError):
            redact_json_line(line)

    def test_non_string_is_rejected(self):
        for bad in (None, b"{}", {}):
            with self.subTest(value=bad), self.assertRaises(TypeError):
                redact_json_line(bad)

    def test_error_type_is_value_error(self):
        self.assertTrue(issubclass(LogRedactError, ValueError))


if __name__ == "__main__":
    unittest.main()
