import copy
import dataclasses
import json
import unittest

from repo_ready.d28f_log_redact_078 import (
    DEFAULT_SENSITIVE_KEYS,
    REDACTED,
    LogRedactError,
    Redaction,
    RedactionPolicy,
    RedactionResult,
    redact_json_line,
    redact_record,
)

# Credential-shaped values are assembled from parts so no realistic literal appears in source.
AWS_KEY = "AKIA" + "ABCD" * 4
GITHUB_TOKEN = "ghp_" + "a1B2" * 9
SLACK_TOKEN = "xoxb-" + "1234567890-abcdef"
SK_KEY = "sk-" + "Zx9" * 8


class TestHappyPath(unittest.TestCase):
    def test_clean_record_is_unchanged(self) -> None:
        record = {"level": "info", "msg": "started", "count": 3, "ok": True, "ratio": 0.5, "extra": None}
        result = redact_record(record)
        self.assertEqual(result, RedactionResult(record, ()))
        self.assertFalse(result.redacted)

    def test_empty_record(self) -> None:
        self.assertEqual(redact_record({}), RedactionResult({}, ()))
        self.assertEqual(redact_json_line("{}").to_json(), "{}")

    def test_sensitive_keys_replace_whole_value(self) -> None:
        record = {"password": "hunter2", "apiKey": 12345, "X-Auth-Token": ["a", "b"], "Cookie": {"sid": "abc"}}
        result = redact_record(record)
        self.assertEqual(result.record, {key: REDACTED for key in record})
        self.assertEqual(
            result.redactions,
            tuple(Redaction(f"/{key}", "sensitive-key") for key in sorted(record)),
        )

    def test_null_under_sensitive_key_is_kept(self) -> None:
        result = redact_record({"password": None})
        self.assertEqual(result.record, {"password": None})
        self.assertFalse(result.redacted)

    def test_bearer_token(self) -> None:
        result = redact_record({"msg": "sent header bearer abc.def-ghi_123== to upstream"})
        self.assertEqual(result.record["msg"], f"sent header bearer {REDACTED} to upstream")
        self.assertEqual(result.redactions, (Redaction("/msg", "bearer-token"),))

    def test_api_key_shapes(self) -> None:
        for token in (AWS_KEY, GITHUB_TOKEN, SLACK_TOKEN, SK_KEY):
            with self.subTest(token=token[:4]):
                result = redact_record({"msg": f"using {token} now"})
                self.assertEqual(result.record["msg"], f"using {REDACTED} now")
                self.assertEqual(result.redactions, (Redaction("/msg", "api-key"),))

    def test_credential_assignment(self) -> None:
        result = redact_record({"query": "user=bob&api_key=hunter2&PASSWORD: s3cret;page=2"})
        self.assertEqual(result.record["query"], f"user=bob&api_key={REDACTED}&PASSWORD: {REDACTED};page=2")
        self.assertEqual(result.redactions, (Redaction("/query", "credential-assignment"),))

    def test_url_credentials_keep_user_and_host(self) -> None:
        result = redact_record({"dsn": "postgres://app:hunter2@db.internal:5432/main"})
        self.assertEqual(result.record["dsn"], f"postgres://app:{REDACTED}@db.internal:5432/main")
        self.assertEqual(result.redactions, (Redaction("/dsn", "url-credentials"),))

    def test_email(self) -> None:
        result = redact_record({"msg": "login by alice.smith+ops@example.co.uk failed"})
        self.assertEqual(result.record["msg"], f"login by {REDACTED} failed")
        self.assertEqual(result.redactions, (Redaction("/msg", "email"),))

    def test_multiple_kinds_in_one_string_sorted(self) -> None:
        result = redact_record({"msg": f"bob@example.com used Bearer abcdef and {AWS_KEY}"})
        self.assertEqual(result.record["msg"], f"{REDACTED} used Bearer {REDACTED} and {REDACTED}")
        self.assertEqual(
            [r.kind for r in result.redactions],
            ["api-key", "bearer-token", "email"],
        )

    def test_nested_structures_and_pointer_paths(self) -> None:
        record = {
            "req": {"headers": {"authorization": "Basic xyz", "host": "api"}},
            "events": [{"note": "ok"}, {"note": "mail carol@example.org"}],
            "a/b~c": "token=abc",
        }
        result = redact_record(record)
        self.assertEqual(result.record["req"], {"headers": {"authorization": REDACTED, "host": "api"}})
        self.assertEqual(result.record["events"], [{"note": "ok"}, {"note": f"mail {REDACTED}"}])
        self.assertEqual(result.record["a/b~c"], f"token={REDACTED}")
        self.assertEqual(
            result.redactions,
            (
                Redaction("/a~1b~0c", "credential-assignment"),
                Redaction("/events/1/note", "email"),
                Redaction("/req/headers/authorization", "sensitive-key"),
            ),
        )

    def test_tuples_become_lists(self) -> None:
        result = redact_record({"items": ("x", 1)})
        self.assertEqual(result.record, {"items": ["x", 1]})

    def test_input_is_not_modified(self) -> None:
        record = {"password": "hunter2", "nested": {"msg": "a@b.io"}, "list": ["Bearer zzz"]}
        original = copy.deepcopy(record)
        redact_record(record)
        self.assertEqual(record, original)

    def test_already_redacted_text_is_not_reported(self) -> None:
        result = redact_record({"msg": f"Bearer {REDACTED} token={REDACTED}"})
        self.assertEqual(result.record["msg"], f"Bearer {REDACTED} token={REDACTED}")
        self.assertFalse(result.redacted)

    def test_keys_are_not_redacted_only_values(self) -> None:
        result = redact_record({"bob@example.com": "visited"})
        self.assertEqual(result.record, {"bob@example.com": "visited"})


class TestJsonLine(unittest.TestCase):
    def test_round_trip_sorted_compact(self) -> None:
        line = json.dumps({"z": 1, "msg": "hi dave@example.com", "a": {"secret": "x"}})
        result = redact_json_line(line)
        self.assertEqual(
            result.to_json(),
            '{"a":{"secret":"[REDACTED]"},"msg":"hi [REDACTED]","z":1}',
        )

    def test_unicode_is_preserved(self) -> None:
        result = redact_json_line('{"msg": "café"}')
        self.assertEqual(result.to_json(), '{"msg":"café"}')

    def test_surrounding_whitespace_allowed(self) -> None:
        self.assertEqual(redact_json_line('  {"a": 1}\n').record, {"a": 1})


class TestPolicy(unittest.TestCase):
    def test_defaults(self) -> None:
        policy = RedactionPolicy()
        self.assertEqual(policy.sensitive_keys, DEFAULT_SENSITIVE_KEYS)
        self.assertEqual(policy.placeholder, REDACTED)
        self.assertEqual(policy.max_depth, 32)

    def test_custom_placeholder_and_keys(self) -> None:
        policy = RedactionPolicy(sensitive_keys=("ssn",), placeholder="***")
        result = redact_record({"user_ssn": "123", "password": "kept", "msg": "Bearer abc"}, policy)
        self.assertEqual(result.record, {"msg": "Bearer ***", "password": "kept", "user_ssn": "***"})

    def test_empty_sensitive_keys_disables_key_rule(self) -> None:
        result = redact_record({"password": "hunter2"}, RedactionPolicy(sensitive_keys=()))
        self.assertEqual(result.record, {"password": "hunter2"})

    def test_key_matching_ignores_case_and_separators(self) -> None:
        policy = RedactionPolicy()
        for key in ("PASSWORD", "api-key", "Api_Key", "client.secret", "refreshToken"):
            with self.subTest(key=key):
                self.assertTrue(policy.is_sensitive_key(key))
        self.assertFalse(policy.is_sensitive_key("user"))

    def test_max_depth_boundary(self) -> None:
        policy = RedactionPolicy(max_depth=3)
        self.assertEqual(redact_record({"a": {"b": {"c": 1}}}, policy).record, {"a": {"b": {"c": 1}}})
        self.assertEqual(redact_record({"a": {"b": [1]}}, policy).record, {"a": {"b": [1]}})
        with self.assertRaisesRegex(LogRedactError, r"max_depth 3 at /a/b/c"):
            redact_record({"a": {"b": {"c": {}}}}, policy)
        with self.assertRaisesRegex(LogRedactError, r"max_depth 3 at /a/b/0"):
            redact_record({"a": {"b": [[]]}}, policy)

    def test_max_depth_one(self) -> None:
        policy = RedactionPolicy(max_depth=1)
        self.assertEqual(redact_record({"a": 1}, policy).record, {"a": 1})
        with self.assertRaises(LogRedactError):
            redact_record({"a": []}, policy)

    def test_invalid_policies(self) -> None:
        cases = [
            ({"sensitive_keys": ["password"]}, "sensitive_keys must be a tuple"),
            ({"sensitive_keys": ("",)}, "non-empty strings"),
            ({"sensitive_keys": (1,)}, "non-empty strings"),
            ({"sensitive_keys": ("Pass_Word",)}, "lower-case alphanumeric"),
            ({"placeholder": ""}, "placeholder"),
            ({"placeholder": None}, "placeholder"),
            ({"max_depth": 0}, "max_depth"),
            ({"max_depth": True}, "max_depth"),
            ({"max_depth": 2.0}, "max_depth"),
        ]
        for kwargs, message in cases:
            with self.subTest(kwargs=kwargs):
                with self.assertRaisesRegex(LogRedactError, message):
                    RedactionPolicy(**kwargs)

    def test_policy_and_result_are_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            RedactionPolicy().placeholder = "x"  # type: ignore[misc]
        with self.assertRaises(dataclasses.FrozenInstanceError):
            redact_record({}).redactions = ()  # type: ignore[misc]


class TestInvalidInput(unittest.TestCase):
    def test_record_must_be_mapping(self) -> None:
        for bad in (None, [], "{}", 1):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(LogRedactError, "record must be a mapping"):
                    redact_record(bad)  # type: ignore[arg-type]

    def test_policy_type_checked(self) -> None:
        with self.assertRaisesRegex(LogRedactError, "policy must be a RedactionPolicy"):
            redact_record({}, {"placeholder": "x"})  # type: ignore[arg-type]

    def test_non_string_keys(self) -> None:
        with self.assertRaisesRegex(LogRedactError, "keys must be strings at /meta"):
            redact_record({"meta": {1: "x"}})  # type: ignore[dict-item]

    def test_unsupported_values(self) -> None:
        for bad in (b"bytes", {1, 2}, object(), float("nan"), float("inf")):
            with self.subTest(bad=type(bad).__name__):
                with self.assertRaisesRegex(LogRedactError, "at /v"):
                    redact_record({"v": bad})

    def test_malformed_value_under_sensitive_key_still_rejected(self) -> None:
        with self.assertRaisesRegex(LogRedactError, "unsupported value type bytes at /password"):
            redact_record({"password": b"hunter2"})

    def test_line_errors(self) -> None:
        cases = [
            ("", "line is empty"),
            ("   \n", "line is empty"),
            ("{not json", "line is not valid JSON"),
            ('{"a": 1} trailing', "line is not valid JSON"),
            ("[1, 2]", "line must hold a JSON object"),
            ('"text"', "line must hold a JSON object"),
            ('{"a": 1, "a": 2}', "duplicate object key"),
            ('{"a": NaN}', "non-finite number NaN"),
            ('{"a": -Infinity}', "non-finite number -Infinity"),
        ]
        for line, message in cases:
            with self.subTest(line=line):
                with self.assertRaisesRegex(LogRedactError, message):
                    redact_json_line(line)

    def test_line_must_be_string(self) -> None:
        with self.assertRaisesRegex(LogRedactError, "line must be a string"):
            redact_json_line(b"{}")  # type: ignore[arg-type]

    def test_errors_do_not_leak_contents(self) -> None:
        with self.assertRaises(LogRedactError) as ctx:
            redact_json_line('{"password": "hunter2"')
        self.assertNotIn("hunter2", str(ctx.exception))

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(LogRedactError, ValueError))


class TestDeterminism(unittest.TestCase):
    def test_key_order_does_not_affect_output(self) -> None:
        a = {"b": "x@y.io", "a": {"token": "t", "z": 1}, "c": [SK_KEY]}
        b = {"c": [SK_KEY], "a": {"z": 1, "token": "t"}, "b": "x@y.io"}
        first, second = redact_record(a), redact_record(b)
        self.assertEqual(first, second)
        self.assertEqual(list(first.record), ["a", "b", "c"])
        self.assertEqual([r.path for r in first.redactions], ["/a/token", "/b", "/c/0"])

    def test_repeated_calls_identical(self) -> None:
        line = json.dumps({"msg": f"Bearer q1w2e3 {GITHUB_TOKEN} e@x.dev", "pwd": "token=1"})
        self.assertEqual(redact_json_line(line), redact_json_line(line))
        self.assertEqual(redact_json_line(line).to_json(), redact_json_line(line).to_json())


if __name__ == "__main__":
    unittest.main()
