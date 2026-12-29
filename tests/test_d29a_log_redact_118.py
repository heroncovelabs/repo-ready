import json
import unittest

from repo_ready.d29a_log_redact_118 import (
    MAX_DEPTH,
    REDACTED,
    RedactionResult,
    redact_json_line,
    redact_record,
    redact_text,
)

# Credential-shaped literals are assembled from parts so no full token sits in the source.
AWS_KEY = "AKIA" + "ABCD" * 4
GITHUB_TOKEN = "gh" + "p_" + "a1B2" * 9
SK_KEY = "sk-" + "a1B2c3D4" * 3


class RedactTextTests(unittest.TestCase):
    def test_bearer_token_is_redacted_and_keeps_scheme(self):
        self.assertEqual(redact_text("Authorization: Bearer abc.DEF-123=="), f"Authorization: Bearer {REDACTED}")

    def test_bearer_is_case_insensitive(self):
        self.assertEqual(redact_text("bearer tok123"), f"bearer {REDACTED}")

    def test_key_value_assignments_are_redacted(self):
        self.assertEqual(redact_text("api_key=sekret123"), f"api_key={REDACTED}")
        self.assertEqual(redact_text("token: xyz"), f"token: {REDACTED}")
        self.assertEqual(redact_text('password="hunter2"'), f'password="{REDACTED}"')
        self.assertEqual(redact_text("X-API-Key: abc"), f"X-API-Key: {REDACTED}")
        self.assertEqual(redact_text("client_secret=s3cr3t"), f"client_secret={REDACTED}")

    def test_already_redacted_values_are_not_counted_twice(self):
        once = redact_text("token=abc")
        self.assertEqual(redact_text(once), once)

    def test_token_shapes_are_redacted(self):
        self.assertEqual(redact_text("key " + AWS_KEY), f"key {REDACTED}")
        self.assertEqual(redact_text("gh " + GITHUB_TOKEN), f"gh {REDACTED}")
        self.assertEqual(redact_text("sk " + SK_KEY), f"sk {REDACTED}")

    def test_short_look_alikes_are_kept(self):
        self.assertEqual(redact_text("AKIA123"), "AKIA123")
        self.assertEqual(redact_text("sk-short"), "sk-short")

    def test_url_password_is_redacted_and_user_kept(self):
        self.assertEqual(
            redact_text("https://user:hunter2@host.io/x"),
            f"https://user:{REDACTED}@host.io/x",
        )

    def test_email_is_redacted(self):
        self.assertEqual(redact_text("mail bob@example.com now"), f"mail {REDACTED} now")

    def test_plain_text_and_empty_string_are_unchanged(self):
        self.assertEqual(redact_text(""), "")
        self.assertEqual(redact_text("GET /health 200 in 3ms"), "GET /health 200 in 3ms")

    def test_non_string_is_rejected(self):
        for bad in (None, 1, b"token=x", ["token=x"]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                redact_text(bad)


class RedactRecordTests(unittest.TestCase):
    def test_empty_record_returns_empty_result(self):
        result = redact_record({})
        self.assertIsInstance(result, RedactionResult)
        self.assertEqual(result.record, {})
        self.assertEqual(result.redactions, 0)

    def test_secret_named_keys_are_replaced_wholesale(self):
        result = redact_record({"password": "p", "API_KEY": "k", "authorization": "Basic x", "n": 1})
        self.assertEqual(result.record, {"API_KEY": REDACTED, "authorization": REDACTED, "n": 1, "password": REDACTED})
        self.assertEqual(result.redactions, 3)

    def test_secret_key_with_none_value_is_kept(self):
        self.assertEqual(redact_record({"token": None}).record, {"token": None})
        self.assertEqual(redact_record({"token": None}).redactions, 0)

    def test_secret_key_with_container_value_is_replaced(self):
        result = redact_record({"credentials": {"user": "a"}, "tokens": ["x", "y"]})
        self.assertEqual(result.record, {"credentials": REDACTED, "tokens": REDACTED})
        self.assertEqual(result.redactions, 2)

    def test_nested_strings_and_lists_are_scrubbed(self):
        result = redact_record({"outer": {"msg": "Bearer abc", "items": ["bob@example.com", 2, None, True]}})
        self.assertEqual(
            result.record,
            {"outer": {"items": [REDACTED, 2, None, True], "msg": f"Bearer {REDACTED}"}},
        )
        self.assertEqual(result.redactions, 2)

    def test_tuples_become_lists(self):
        self.assertEqual(redact_record({"t": ("a", "b")}).record, {"t": ["a", "b"]})

    def test_keys_are_sorted_in_output(self):
        result = redact_record({"zeta": 1, "alpha": {"yak": 1, "bee": 2}})
        self.assertEqual(list(result.record), ["alpha", "zeta"])
        self.assertEqual(list(result.record["alpha"]), ["bee", "yak"])

    def test_input_is_not_mutated(self):
        source = {"password": "p", "msg": "Bearer abc"}
        redact_record(source)
        self.assertEqual(source, {"password": "p", "msg": "Bearer abc"})

    def test_is_deterministic(self):
        record = {"b": "bob@example.com", "a": {"token": "x"}}
        self.assertEqual(redact_record(record), redact_record(record))

    def test_boundary_depth_is_accepted(self):
        record: dict = {}
        node = record
        for _ in range(MAX_DEPTH - 1):
            node["n"] = {}
            node = node["n"]
        node["leaf"] = "ok"
        self.assertEqual(redact_record(record).redactions, 0)

    def test_excessive_depth_is_rejected(self):
        record: dict = {}
        node = record
        for _ in range(MAX_DEPTH + 5):
            node["n"] = {}
            node = node["n"]
        with self.assertRaises(ValueError):
            redact_record(record)

    def test_circular_reference_is_rejected(self):
        record: dict = {}
        record["self"] = record
        with self.assertRaises(ValueError):
            redact_record(record)

    def test_non_mapping_is_rejected(self):
        for bad in (None, "token=x", [("a", 1)], 3):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                redact_record(bad)

    def test_non_string_key_is_rejected(self):
        with self.assertRaises(TypeError):
            redact_record({1: "x"})
        with self.assertRaises(TypeError):
            redact_record({"outer": {None: "x"}})

    def test_unsupported_value_type_is_rejected(self):
        with self.assertRaises(TypeError):
            redact_record({"when": object()})
        with self.assertRaises(TypeError):
            redact_record({"s": {1, 2}})

    def test_non_finite_float_is_rejected(self):
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                redact_record({"x": bad})

    def test_finite_float_and_int_are_kept(self):
        self.assertEqual(redact_record({"x": 1.5, "y": 0, "z": False}).record, {"x": 1.5, "y": 0, "z": False})


class RedactJsonLineTests(unittest.TestCase):
    def test_line_is_redacted_with_canonical_output(self):
        line = '{"z":"bob@x.org","a":[1,"' + SK_KEY + '"]}'
        self.assertEqual(
            redact_json_line(line),
            '{"a":[1,"' + REDACTED + '"],"z":"' + REDACTED + '"}',
        )

    def test_output_is_valid_json_with_sorted_keys(self):
        out = redact_json_line('{"msg":"Bearer abc","level":"info","password":"p"}')
        self.assertEqual(
            json.loads(out),
            {"level": "info", "msg": f"Bearer {REDACTED}", "password": REDACTED},
        )
        self.assertEqual(out, '{"level":"info","msg":"Bearer [REDACTED]","password":"[REDACTED]"}')

    def test_non_ascii_is_preserved(self):
        self.assertEqual(redact_json_line('{"msg":"héllo"}'), '{"msg":"héllo"}')

    def test_empty_object_line(self):
        self.assertEqual(redact_json_line("{}"), "{}")

    def test_surrounding_whitespace_is_accepted(self):
        self.assertEqual(redact_json_line('  {"a":1}\n'), '{"a":1}')

    def test_non_string_is_rejected(self):
        for bad in (None, b"{}", {"a": 1}):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                redact_json_line(bad)

    def test_empty_or_blank_line_is_rejected(self):
        for bad in ("", "   ", "\n"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                redact_json_line(bad)

    def test_malformed_json_is_rejected(self):
        for bad in ("{", '{"a":}', "not json"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                redact_json_line(bad)

    def test_non_object_json_is_rejected(self):
        for bad in ("[1,2]", '"text"', "42", "null", "true"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                redact_json_line(bad)

    def test_non_finite_constants_are_rejected(self):
        for bad in ('{"x":NaN}', '{"x":Infinity}', '{"x":-Infinity}'):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                redact_json_line(bad)

    def test_overflowing_number_is_rejected(self):
        with self.assertRaises(ValueError):
            redact_json_line('{"x": 1e999999, "y": NaN}')


if __name__ == "__main__":
    unittest.main()
