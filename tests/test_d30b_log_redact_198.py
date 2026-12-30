import copy
import dataclasses
import json
import unittest
from collections import OrderedDict

from repo_ready.d30b_log_redact_198 import (
    REDACTED,
    LogRedactError,
    Redaction,
    RedactionConfig,
    RedactionResult,
    redact_log_line,
    redact_record,
)

# Credential-shaped values are assembled from parts so no full literal sits in the source.
AWS_KEY = "AKIA" + "ABCD" * 4
GITHUB_TOKEN = "ghp_" + "a1B2" * 9
SLACK_TOKEN = "xoxb-" + "1234-5678-abcd"


class TestHappyPath(unittest.TestCase):
    def test_clean_record_is_unchanged(self) -> None:
        record = {"level": "info", "msg": "started", "pid": 42, "ok": True, "ratio": 0.5, "extra": None}
        result = redact_record(record)
        self.assertEqual(result, RedactionResult(record, ()))
        self.assertFalse(result.redacted)

    def test_empty_record(self) -> None:
        self.assertEqual(redact_record({}), RedactionResult({}, ()))

    def test_secret_keys_replace_whole_value(self) -> None:
        record = {
            "password": "hunter2",
            "API_KEY": 12345,
            "clientSecret": {"nested": "x"},
            "Authorization": ["Basic abc"],
            "refresh-token": "t",
            "user": "alice",
        }
        result = redact_record(record)
        self.assertEqual(
            result.record,
            {
                "API_KEY": REDACTED,
                "Authorization": REDACTED,
                "clientSecret": REDACTED,
                "password": REDACTED,
                "refresh-token": REDACTED,
                "user": "alice",
            },
        )
        self.assertEqual(
            result.redactions,
            tuple(
                Redaction((key,), "secret-key")
                for key in ("API_KEY", "Authorization", "clientSecret", "password", "refresh-token")
            ),
        )

    def test_null_secret_value_is_kept(self) -> None:
        self.assertEqual(redact_record({"password": None}), RedactionResult({"password": None}, ()))

    def test_bearer_token(self) -> None:
        result = redact_record({"header": "Authorization header: bearer abc.def-ghi_jkl=="})
        self.assertEqual(result.record, {"header": f"Authorization header: bearer {REDACTED}"})
        self.assertEqual(result.redactions, (Redaction(("header",), "bearer-token"),))

    def test_api_key_shapes(self) -> None:
        for token in (AWS_KEY, GITHUB_TOKEN, SLACK_TOKEN):
            with self.subTest(token=token[:4]):
                result = redact_record({"msg": f"using {token} now"})
                self.assertEqual(result.record, {"msg": f"using {REDACTED} now"})
                self.assertEqual(result.redactions, (Redaction(("msg",), "api-key"),))

    def test_email(self) -> None:
        result = redact_record({"msg": "mail alice.smith+logs@mail.example.org, bob@example.com"})
        self.assertEqual(result.record, {"msg": f"mail {REDACTED}, {REDACTED}"})
        self.assertEqual(result.redactions, (Redaction(("msg",), "email"),))

    def test_url_credentials_keep_user_and_host(self) -> None:
        result = redact_record({"dsn": "postgres://app:hunter2@db.example.com:5432/app"})
        self.assertEqual(result.record, {"dsn": f"postgres://app:{REDACTED}@db.example.com:5432/app"})
        self.assertEqual(result.redactions, (Redaction(("dsn",), "url-credentials"),))

    def test_credential_assignment(self) -> None:
        result = redact_record({"msg": "login password=hunter2&next=/ api_key: abc123; token=xyz"})
        self.assertEqual(
            result.record,
            {"msg": f"login password={REDACTED}&next=/ api_key: {REDACTED}; token={REDACTED}"},
        )
        self.assertEqual(result.redactions, (Redaction(("msg",), "credential-assignment"),))

    def test_assignment_of_bearer_is_redacted_once(self) -> None:
        result = redact_record({"msg": "token: Bearer abc"})
        self.assertEqual(result.record, {"msg": f"token: Bearer {REDACTED}"})
        self.assertEqual(result.redactions, (Redaction(("msg",), "bearer-token"),))

    def test_multiple_rules_on_one_string_in_rule_order(self) -> None:
        result = redact_record({"msg": f"bob@example.com sent Bearer abc and {AWS_KEY}"})
        self.assertEqual(result.record, {"msg": f"{REDACTED} sent Bearer {REDACTED} and {REDACTED}"})
        self.assertEqual(
            [r.rule for r in result.redactions],
            ["bearer-token", "api-key", "email"],
        )

    def test_nested_paths(self) -> None:
        record = {"ctx": {"users": ["ok", "a@example.com"], "auth": {"password": "x"}}}
        result = redact_record(record)
        self.assertEqual(result.record, {"ctx": {"auth": {"password": REDACTED}, "users": ["ok", REDACTED]}})
        self.assertEqual(
            result.redactions,
            (
                Redaction(("ctx", "auth", "password"), "secret-key"),
                Redaction(("ctx", "users", 1), "email"),
            ),
        )

    def test_input_not_mutated(self) -> None:
        record = {"password": "x", "list": ["a@example.com"], "inner": {"msg": "Bearer abc"}}
        snapshot = copy.deepcopy(record)
        redact_record(record)
        self.assertEqual(record, snapshot)

    def test_accepts_non_dict_mapping_at_top_level(self) -> None:
        self.assertEqual(redact_record(OrderedDict(b=1, a=2)).record, {"a": 2, "b": 1})

    def test_already_redacted_value_not_reported(self) -> None:
        result = redact_record({"msg": f"password={REDACTED} Bearer {REDACTED}"})
        self.assertEqual(result.redactions, ())

    def test_result_is_frozen(self) -> None:
        result = redact_record({})
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.redactions = ()  # type: ignore[misc]


class TestConfig(unittest.TestCase):
    def test_custom_placeholder(self) -> None:
        config = RedactionConfig(placeholder="***")
        result = redact_record({"password": "x", "m": "Bearer abc"}, config)
        self.assertEqual(result.record, {"m": "Bearer ***", "password": "***"})

    def test_extra_secret_keys_case_and_separator_insensitive(self) -> None:
        config = RedactionConfig(extra_secret_keys=frozenset({"session_id"}))
        result = redact_record({"Session-ID": "abc", "session": "keep"}, config)
        self.assertEqual(result.record, {"Session-ID": REDACTED, "session": "keep"})

    def test_max_depth_boundary(self) -> None:
        config = RedactionConfig(max_depth=2)
        self.assertEqual(redact_record({"a": {"b": 1}}, config).record, {"a": {"b": 1}})
        self.assertEqual(redact_record({"a": [1]}, config).record, {"a": [1]})
        with self.assertRaisesRegex(LogRedactError, r"max_depth 2 at \$\.a\.b"):
            redact_record({"a": {"b": {}}}, config)
        with self.assertRaisesRegex(LogRedactError, r"max_depth 2 at \$\.a\[0\]"):
            redact_record({"a": [[1]]}, config)

    def test_max_depth_limits(self) -> None:
        RedactionConfig(max_depth=1)
        RedactionConfig(max_depth=256)
        for bad in (0, -1, 257):
            with self.subTest(bad=bad), self.assertRaisesRegex(LogRedactError, "between 1 and 256"):
                RedactionConfig(max_depth=bad)
        for bad in (True, 2.0, "3", None):
            with self.subTest(bad=bad), self.assertRaisesRegex(LogRedactError, "must be an integer"):
                RedactionConfig(max_depth=bad)  # type: ignore[arg-type]

    def test_invalid_placeholder(self) -> None:
        for bad in ("", None, 5, "a\nb", "tab\t"):
            with self.subTest(bad=bad), self.assertRaises(LogRedactError):
                RedactionConfig(placeholder=bad)  # type: ignore[arg-type]

    def test_invalid_extra_secret_keys(self) -> None:
        bad_values = ({"a"}, ["a"], frozenset({""}), frozenset({"a b"}), frozenset({"_-"}), frozenset({1}), frozenset({"x\n"}))
        for bad in bad_values:
            with self.subTest(bad=bad), self.assertRaises(LogRedactError):
                RedactionConfig(extra_secret_keys=bad)  # type: ignore[arg-type]

    def test_invalid_config_type(self) -> None:
        with self.assertRaisesRegex(LogRedactError, "RedactionConfig"):
            redact_record({}, {"placeholder": "x"})  # type: ignore[arg-type]


class TestMalformedRecords(unittest.TestCase):
    def test_non_mapping_record(self) -> None:
        for bad in (None, [], "{}", 3):
            with self.subTest(bad=bad), self.assertRaisesRegex(LogRedactError, "JSON object"):
                redact_record(bad)  # type: ignore[arg-type]

    def test_non_string_key(self) -> None:
        with self.assertRaisesRegex(LogRedactError, r"non-string key of type int at \$\.a"):
            redact_record({"a": {1: "x"}})  # type: ignore[dict-item]
        with self.assertRaisesRegex(LogRedactError, r"at \$$"):
            redact_record({None: "x"})  # type: ignore[dict-item]

    def test_unsupported_values(self) -> None:
        for bad in ((1, 2), {1, 2}, b"bytes", object()):
            with self.subTest(bad=type(bad).__name__):
                with self.assertRaisesRegex(LogRedactError, r"unsupported value type .* at \$\.v\[0\]"):
                    redact_record({"v": [bad]})

    def test_non_finite_numbers(self) -> None:
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(bad=bad), self.assertRaisesRegex(LogRedactError, "non-finite"):
                redact_record({"x": bad})

    def test_malformed_value_under_secret_key_is_rejected(self) -> None:
        with self.assertRaisesRegex(LogRedactError, r"at \$\.password\.inner"):
            redact_record({"password": {"inner": float("nan")}})

    def test_errors_do_not_leak_values(self) -> None:
        with self.assertRaises(LogRedactError) as ctx:
            redact_record({"password": [b"hunter2"]})
        self.assertEqual(str(ctx.exception), "unsupported value type bytes at $.password[0]")
        self.assertIsInstance(ctx.exception, ValueError)


class TestLogLine(unittest.TestCase):
    def test_canonical_output(self) -> None:
        line = '{"msg":"Bearer abc","a":1,"password":"x","n":"é"}'
        self.assertEqual(redact_log_line(line), f'{{"a":1,"msg":"Bearer {REDACTED}","n":"é","password":"{REDACTED}"}}')

    def test_empty_object(self) -> None:
        self.assertEqual(redact_log_line("{}"), "{}")

    def test_deterministic_regardless_of_key_order(self) -> None:
        a = redact_log_line('{"b":"x@example.com","a":{"z":1,"y":2}}')
        b = redact_log_line('{"a":{"y":2,"z":1},"b":"x@example.com"}')
        self.assertEqual(a, b)
        self.assertEqual(json.loads(a), {"a": {"y": 2, "z": 1}, "b": REDACTED})

    def test_rejects_malformed_lines(self) -> None:
        cases = {
            "": "empty",
            '{"a":1}\n': "line breaks",
            ' {"a":1}': "whitespace",
            '{"a":\n1}': "line breaks",
            '{"a":1': "not valid JSON",
            "[1]": "JSON object",
            '"text"': "JSON object",
            '{"a":1,"a":2}': "duplicate key",
            '{"a":NaN}': "non-finite",
            '{"a":-Infinity}': "non-finite",
            '{"a":1}{"b":2}': "not valid JSON",
        }
        for line, message in cases.items():
            with self.subTest(line=line), self.assertRaisesRegex(LogRedactError, message):
                redact_log_line(line)

    def test_rejects_non_string(self) -> None:
        with self.assertRaisesRegex(LogRedactError, "must be a string"):
            redact_log_line(b"{}")  # type: ignore[arg-type]

    def test_depth_limit_applies(self) -> None:
        with self.assertRaisesRegex(LogRedactError, "max_depth"):
            redact_log_line('{"a":{"b":1}}', RedactionConfig(max_depth=1))

    def test_pathologically_deep_line_is_rejected(self) -> None:
        line = '{"a":' + "[" * 100_000 + "]" * 100_000 + "}"
        with self.assertRaisesRegex(LogRedactError, "too deep"):
            redact_log_line(line)


if __name__ == "__main__":
    unittest.main()
