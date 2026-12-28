import dataclasses
import json
import unittest

from repo_ready.d28f_log_redact_018 import (
    DEFAULT_MAX_DEPTH,
    REDACTED,
    LogRedactError,
    Redaction,
    RedactionPolicy,
    RedactionResult,
    redact_json_line,
    redact_record,
)

# Token-shaped values are assembled from parts so no full credential literal appears in the source.
AWS_KEY = "AKIA" + "ABCD" * 4
GITHUB_TOKEN = "ghp" + "_" + "a1B2" * 9
SLACK_TOKEN = "xox" + "b-" + "1234567890-abcdef"
OPENAI_KEY = "sk" + "-" + "x9Y8" * 6


class TestSensitiveKeys(unittest.TestCase):
    def test_secret_named_keys_are_replaced_wholesale(self) -> None:
        record = {
            "password": "hunter2",
            "api_key": 12345,
            "Authorization": ["Basic", "abc"],
            "client-secret": {"nested": "value"},
            "access_token": None,
            "user": "alice",
        }
        result = redact_record(record)
        self.assertEqual(
            result.record,
            {
                "Authorization": REDACTED,
                "access_token": REDACTED,
                "api_key": REDACTED,
                "client-secret": REDACTED,
                "password": REDACTED,
                "user": "alice",
            },
        )
        self.assertEqual(
            [r.path for r in result.redactions],
            [("Authorization",), ("access_token",), ("api_key",), ("client-secret",), ("password",)],
        )
        self.assertTrue(all(r.rule == "sensitive-key" and r.count == 1 for r in result.redactions))

    def test_similar_but_harmless_keys_are_kept(self) -> None:
        record = {"prompt_tokens": 12, "secret_name": "db", "token_count": 3}
        result = redact_record(record)
        self.assertEqual(result.record, record)
        self.assertFalse(result.changed)

    def test_nested_sensitive_key_path(self) -> None:
        result = redact_record({"req": {"headers": [{"x-api-key": "hunter2"}]}})
        self.assertEqual(result.record, {"req": {"headers": [{"x-api-key": REDACTED}]}})
        self.assertEqual(result.redactions, (Redaction(("req", "headers", 0, "x-api-key"), "sensitive-key", 1),))

    def test_extra_keys(self) -> None:
        policy = RedactionPolicy(extra_keys=frozenset({"session_id"}))
        result = redact_record({"Session-ID": "abc", "session_ids": "keep"}, policy)
        self.assertEqual(result.record, {"Session-ID": REDACTED, "session_ids": "keep"})


class TestStringRules(unittest.TestCase):
    def redact_message(self, message: str) -> RedactionResult:
        return redact_record({"msg": message})

    def test_bearer_token(self) -> None:
        result = self.redact_message("header Bearer abc.def-ghi_123= sent")
        self.assertEqual(result.record["msg"], f"header Bearer {REDACTED} sent")
        self.assertEqual(result.redactions, (Redaction(("msg",), "bearer-token", 1),))

    def test_api_key_shapes(self) -> None:
        for key in (AWS_KEY, GITHUB_TOKEN, SLACK_TOKEN, OPENAI_KEY):
            with self.subTest(key=key[:4]):
                result = self.redact_message(f"using {key} now")
                self.assertEqual(result.record["msg"], f"using {REDACTED} now")
                self.assertEqual(result.redactions, (Redaction(("msg",), "api-key", 1),))

    def test_email(self) -> None:
        result = self.redact_message("from alice.smith+logs@mail.example.com and bob@example.org")
        self.assertEqual(result.record["msg"], f"from {REDACTED} and {REDACTED}")
        self.assertEqual(result.redactions, (Redaction(("msg",), "email", 2),))

    def test_credential_pairs(self) -> None:
        result = self.redact_message("login password=hunter2&user=bob; API-KEY: hunter3")
        self.assertEqual(result.record["msg"], f"login password={REDACTED}&user=bob; API-KEY: {REDACTED}")
        self.assertEqual(result.redactions, (Redaction(("msg",), "credential-pair", 2),))

    def test_url_credentials_are_not_reported_as_email(self) -> None:
        result = self.redact_message("db at postgres://admin:hunter2@db.example.com/app")
        self.assertEqual(result.record["msg"], f"db at postgres://admin:{REDACTED}@db.example.com/app")
        self.assertEqual(result.redactions, (Redaction(("msg",), "url-credentials", 1),))

    def test_rules_reported_in_fixed_order(self) -> None:
        result = self.redact_message(f"bob@example.org token=hunter2 Bearer abc {AWS_KEY}")
        self.assertEqual(
            [r.rule for r in result.redactions], ["bearer-token", "api-key", "credential-pair", "email"]
        )

    def test_strings_in_lists(self) -> None:
        result = redact_record({"to": ["a@example.com", "plain"]})
        self.assertEqual(result.record, {"to": [REDACTED, "plain"]})
        self.assertEqual(result.redactions, (Redaction(("to", 0), "email", 1),))

    def test_custom_placeholder(self) -> None:
        policy = RedactionPolicy(placeholder="***")
        result = redact_record({"msg": "a@example.com", "pwd": "x"}, policy)
        self.assertEqual(result.record, {"msg": "***", "pwd": "x"})

    def test_plain_text_untouched(self) -> None:
        result = self.redact_message("user @alice logged in at 10:00, bearer of bad news")
        self.assertFalse(result.changed)


class TestDeterminismAndEdges(unittest.TestCase):
    def test_empty_record(self) -> None:
        result = redact_record({})
        self.assertEqual(result, RedactionResult({}, ()))
        self.assertFalse(result.changed)

    def test_empty_string_and_scalars(self) -> None:
        record = {"a": "", "b": 0, "c": -1.5, "d": True, "e": None, "f": []}
        self.assertEqual(redact_record(record).record, record)

    def test_keys_sorted_and_input_not_mutated(self) -> None:
        record = {"z": "a@example.com", "a": {"y": 1, "b": 2}}
        snapshot = json.loads(json.dumps(record))
        result = redact_record(record)
        self.assertEqual(list(result.record), ["a", "z"])
        self.assertEqual(list(result.record["a"]), ["b", "y"])  # type: ignore[arg-type]
        self.assertEqual(record, snapshot)

    def test_repeatable_and_idempotent(self) -> None:
        record = {"password": "hunter2", "msg": "Bearer abc to bob@example.org"}
        first = redact_record(record)
        self.assertEqual(first, redact_record(record))
        again = redact_record(first.record)
        self.assertEqual(again.record, first.record)
        self.assertEqual(again.redactions, ())

    def test_tuples_become_lists(self) -> None:
        self.assertEqual(redact_record({"a": (1, "x")}).record, {"a": [1, "x"]})

    def test_max_depth_boundary(self) -> None:
        policy = RedactionPolicy(max_depth=2)
        self.assertEqual(redact_record({"a": {"b": 1}}, policy).record, {"a": {"b": 1}})
        with self.assertRaises(LogRedactError) as ctx:
            redact_record({"a": {"b": []}}, policy)
        self.assertEqual(str(ctx.exception), "$.a.b exceeds max_depth 2")

    def test_default_max_depth(self) -> None:
        nested: dict[str, object] = {}
        for _ in range(DEFAULT_MAX_DEPTH - 1):
            nested = {"n": nested}
        redact_record(nested)
        with self.assertRaises(LogRedactError):
            redact_record({"n": nested})

    def test_result_is_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            redact_record({}).redactions = ()  # type: ignore[misc]


class TestJsonLine(unittest.TestCase):
    def test_round_trip(self) -> None:
        line = '{"msg": "Bearer abc", "level": "info", "user": {"name": "José", "email": "jose@example.com"}}'
        self.assertEqual(
            redact_json_line(line),
            f'{{"level":"info","msg":"Bearer {REDACTED}","user":{{"email":"{REDACTED}","name":"José"}}}}',
        )

    def test_empty_object(self) -> None:
        self.assertEqual(redact_json_line(" {} \n"), "{}")

    def test_malformed_lines(self) -> None:
        cases = {
            "": "line is empty",
            "   \n": "line is empty",
            '{"password": "hunter2"': "line is not valid JSON",
            '["a"]': "line must hold a JSON object",
            "null": "line must hold a JSON object",
            '{"a": 1, "a": 2}': "line has duplicate keys",
            '{"a": NaN}': "line contains a non-finite number",
            '{"a": Infinity}': "line contains a non-finite number",
        }
        for line, message in cases.items():
            with self.subTest(line=line):
                with self.assertRaises(LogRedactError) as ctx:
                    redact_json_line(line)
                self.assertEqual(str(ctx.exception), message)
                self.assertNotIn("hunter2", str(ctx.exception))

    def test_non_string_line(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_json_line(b"{}")  # type: ignore[arg-type]


class TestInvalidInput(unittest.TestCase):
    def assert_error(self, record: object, message: str) -> None:
        with self.assertRaises(LogRedactError) as ctx:
            redact_record(record)  # type: ignore[arg-type]
        self.assertEqual(str(ctx.exception), message)
        self.assertIsInstance(ctx.exception, ValueError)

    def test_record_must_be_mapping(self) -> None:
        for record in (None, [], "text", 3):
            with self.subTest(record=record):
                self.assert_error(record, "record must be a JSON object")

    def test_non_string_key(self) -> None:
        self.assert_error({"a": {1: "x"}}, "$.a has a non-string key")

    def test_unsupported_value_type(self) -> None:
        self.assert_error({"a": [1, {"b": b"hunter2"}]}, "$.a[1].b has unsupported type bytes")
        self.assert_error({"a": {1, 2}}, "$.a has unsupported type set")

    def test_non_finite_float(self) -> None:
        self.assert_error({"a": float("nan")}, "$.a is not a finite number")
        self.assert_error({"a": [float("inf")]}, "$.a[0] is not a finite number")

    def test_sensitive_values_are_still_validated(self) -> None:
        self.assert_error({"password": object()}, "$.password has unsupported type object")

    def test_invalid_policy(self) -> None:
        cases = [
            ({"extra_keys": {"a"}}, "extra_keys must be a frozenset of non-empty key names"),
            ({"extra_keys": frozenset({"--"})}, "extra_keys must be a frozenset of non-empty key names"),
            ({"placeholder": ""}, "placeholder must be a non-empty string"),
            ({"placeholder": None}, "placeholder must be a non-empty string"),
            ({"max_depth": True}, "max_depth must be an integer"),
            ({"max_depth": 0}, "max_depth must be between 1 and 256"),
            ({"max_depth": 257}, "max_depth must be between 1 and 256"),
        ]
        for kwargs, message in cases:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(LogRedactError) as ctx:
                    RedactionPolicy(**kwargs)  # type: ignore[arg-type]
                self.assertEqual(str(ctx.exception), message)

    def test_policy_type(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_record({}, policy={})  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
