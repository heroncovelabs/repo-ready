import copy
import json
import unittest

from repo_ready.d30b_log_redact_168 import (
    DEFAULT_PLACEHOLDER,
    MAX_DEPTH_LIMIT,
    Finding,
    RedactionConfig,
    RedactionError,
    RedactionResult,
    redact_json_line,
    redact_record,
    redact_text,
)

# Credential-shaped values are assembled from parts so no literal secret is in the source.
AWS_KEY = "AKIA" + "ABCD" * 4
OPENAI_KEY = "sk-" + "abcd1234" * 3
GITHUB_TOKEN = "ghp_" + "a1B2" * 9
SLACK_TOKEN = "xoxb-" + "1234-5678-abcd"
JWT_LIKE = "eyJhbGciOi" + "." + "payload" + "." + "sig"


class TestRedactText(unittest.TestCase):
    def test_bearer_token(self) -> None:
        text, kinds = redact_text("Authorization: Bearer " + JWT_LIKE)
        self.assertEqual(text, "Authorization: Bearer [REDACTED]")
        self.assertEqual(kinds, ("bearer_token",))

    def test_bearer_keeps_original_case(self) -> None:
        text, _ = redact_text("bearer   abcdefgh1234==")
        self.assertEqual(text, "bearer   [REDACTED]")

    def test_bearer_requires_token_like_value(self) -> None:
        self.assertEqual(redact_text("the bearer of news"), ("the bearer of news", ()))

    def test_api_key_formats(self) -> None:
        for key in (AWS_KEY, OPENAI_KEY, GITHUB_TOKEN, SLACK_TOKEN):
            with self.subTest(key=key):
                self.assertEqual(redact_text(f"using {key} now"), ("using [REDACTED] now", ("api_key",)))

    def test_short_lookalikes_are_kept(self) -> None:
        for text in ("AKIA" + "ABC", "sk-short", "ghp_" + "abc", "risk-assessment"):
            with self.subTest(text=text):
                self.assertEqual(redact_text(text), (text, ()))

    def test_credential_assignments(self) -> None:
        cases = {
            "password=hunter2 user=bob": "password=[REDACTED] user=bob",
            "API_KEY: hunter2": "API_KEY: [REDACTED]",
            "url?token=hunter2&page=1": "url?token=[REDACTED]&page=1",
            '{"secret": "hunter2"}': '{"secret": "[REDACTED]"}',
            "client-secret='hunter2'": "client-secret='[REDACTED]'",
        }
        for raw, expected in cases.items():
            with self.subTest(raw=raw):
                self.assertEqual(redact_text(raw), (expected, ("credential_assignment",)))

    def test_email(self) -> None:
        text, kinds = redact_text("contact alice.smith+logs@mail.example.org today")
        self.assertEqual(text, "contact [REDACTED] today")
        self.assertEqual(kinds, ("email",))

    def test_url_credentials_keep_scheme_and_host(self) -> None:
        text, kinds = redact_text("db=postgres://admin:hunter2@db.example.com:5432/app")
        self.assertEqual(text, "db=postgres://[REDACTED]@db.example.com:5432/app")
        self.assertEqual(kinds, ("url_credentials",))

    def test_multiple_findings_in_order(self) -> None:
        text, kinds = redact_text(f"bob@example.com sent {AWS_KEY} with Bearer {JWT_LIKE}")
        self.assertEqual(text, "[REDACTED] sent [REDACTED] with Bearer [REDACTED]")
        self.assertEqual(kinds, ("email", "api_key", "bearer_token"))

    def test_empty_and_clean_text(self) -> None:
        self.assertEqual(redact_text(""), ("", ()))
        self.assertEqual(redact_text("GET /health 200"), ("GET /health 200", ()))

    def test_custom_placeholder(self) -> None:
        config = RedactionConfig(placeholder="***")
        self.assertEqual(redact_text("password=hunter2", config), ("password=***", ("credential_assignment",)))

    def test_rejects_non_string(self) -> None:
        for value in (None, b"password=x", 3, ["x"]):
            with self.subTest(value=value), self.assertRaises(RedactionError):
                redact_text(value)

    def test_is_deterministic_and_idempotent(self) -> None:
        raw = f"token={AWS_KEY} bob@example.com"
        once, _ = redact_text(raw)
        self.assertEqual(once, redact_text(raw)[0])
        self.assertEqual(redact_text(once), (once, ()))


class TestRedactRecord(unittest.TestCase):
    def test_happy_path(self) -> None:
        record = {
            "level": "info",
            "msg": "login by bob@example.com",
            "password": "hunter2",
            "status": 200,
            "latency": 1.5,
            "ok": True,
            "trace": None,
        }
        result = redact_record(record)
        self.assertIsInstance(result, RedactionResult)
        self.assertEqual(
            result.record,
            {
                "latency": 1.5,
                "level": "info",
                "msg": "login by [REDACTED]",
                "ok": True,
                "password": DEFAULT_PLACEHOLDER,
                "status": 200,
                "trace": None,
            },
        )
        self.assertEqual(result.findings, (Finding("$.msg", "email"), Finding("$.password", "sensitive_key")))
        self.assertTrue(result.redacted)

    def test_sensitive_keys_match_case_and_separator_insensitively(self) -> None:
        record = {"Authorization": "x", "API-KEY": 1, "Access.Token": ["a"], "sessionId": {"a": 1}}
        result = redact_record(record)
        self.assertTrue(all(value == DEFAULT_PLACEHOLDER for value in result.record.values()))
        self.assertEqual([f.kind for f in result.findings], ["sensitive_key"] * 4)

    def test_nested_values_and_paths(self) -> None:
        record = {"req": {"headers": {"authorization": "Bearer " + JWT_LIKE}, "args": ["ok", "pwd=hunter2"]}}
        record["req"]["user agent"] = "bob@example.com"
        result = redact_record(record)
        self.assertEqual(result.record["req"]["headers"]["authorization"], DEFAULT_PLACEHOLDER)
        self.assertEqual(result.record["req"]["args"], ["ok", "pwd=[REDACTED]"])
        self.assertEqual(
            result.findings,
            (
                Finding("$.req.args[1]", "credential_assignment"),
                Finding("$.req.headers.authorization", "sensitive_key"),
                Finding('$.req["user agent"]', "email"),
            ),
        )

    def test_output_keys_are_sorted_and_input_untouched(self) -> None:
        record = {"b": {"z": 1, "a": 2}, "a": "password=hunter2"}
        original = copy.deepcopy(record)
        result = redact_record(record)
        self.assertEqual(list(result.record), ["a", "b"])
        self.assertEqual(list(result.record["b"]), ["a", "z"])
        self.assertEqual(record, original)

    def test_insertion_order_does_not_change_output(self) -> None:
        first = redact_record({"x": "a@example.com", "y": "token=t1", "password": "p"})
        second = redact_record({"password": "p", "y": "token=t1", "x": "a@example.com"})
        self.assertEqual(first, second)
        self.assertEqual(json.dumps(first.record), json.dumps(second.record))

    def test_empty_record_and_containers(self) -> None:
        self.assertEqual(redact_record({}), RedactionResult(record={}, findings=()))
        result = redact_record({"a": [], "b": {}, "c": ""})
        self.assertEqual(result.record, {"a": [], "b": {}, "c": ""})
        self.assertFalse(result.redacted)

    def test_custom_sensitive_keys_replace_defaults(self) -> None:
        config = RedactionConfig(sensitive_keys=("ssn",))
        result = redact_record({"ssn": "123", "password": "plain"}, config)
        self.assertEqual(result.record, {"password": "plain", "ssn": DEFAULT_PLACEHOLDER})
        self.assertEqual(redact_record({"password": "x"}, RedactionConfig(sensitive_keys=())).findings, ())

    def test_max_depth_boundary(self) -> None:
        config = RedactionConfig(max_depth=3)
        self.assertEqual(redact_record({"a": {"b": ["x"]}}, config).record, {"a": {"b": ["x"]}})
        with self.assertRaises(RedactionError):
            redact_record({"a": {"b": [["x"]]}}, config)
        with self.assertRaises(RedactionError):
            redact_record({"a": {}}, RedactionConfig(max_depth=1))

    def test_cyclic_record_is_rejected(self) -> None:
        record: dict = {}
        record["self"] = record
        with self.assertRaises(RedactionError):
            redact_record(record)

    def test_rejects_malformed_records(self) -> None:
        bad = [
            None,
            [],
            "password=x",
            {1: "x"},
            {"a": {None: "x"}},
            {"a": (1, 2)},
            {"a": {1, 2}},
            {"a": b"bytes"},
            {"a": float("nan")},
            {"a": [float("inf")]},
            {"a": object()},
        ]
        for record in bad:
            with self.subTest(record=record), self.assertRaises(RedactionError):
                redact_record(record)

    def test_rejects_bad_config_argument(self) -> None:
        with self.assertRaises(RedactionError):
            redact_record({}, {"placeholder": "x"})


class TestRedactionConfig(unittest.TestCase):
    def test_defaults(self) -> None:
        config = RedactionConfig()
        self.assertEqual(config.placeholder, DEFAULT_PLACEHOLDER)
        self.assertTrue(config.is_sensitive_key("Client_Secret"))
        self.assertFalse(config.is_sensitive_key("username"))

    def test_boundary_values_accepted(self) -> None:
        RedactionConfig(max_depth=1)
        RedactionConfig(max_depth=MAX_DEPTH_LIMIT)
        RedactionConfig(placeholder="x")
        RedactionConfig(placeholder="<" + "x" * 62 + ">")
        RedactionConfig(sensitive_keys=("k" * 64,))

    def test_rejects_invalid_values(self) -> None:
        bad = [
            {"placeholder": ""},
            {"placeholder": " x"},
            {"placeholder": "x "},
            {"placeholder": "x\n"},
            {"placeholder": "x" * 65},
            {"placeholder": "é"},
            {"placeholder": None},
            {"placeholder": "a@example.com"},
            {"sensitive_keys": ["password"]},
            {"sensitive_keys": ("",)},
            {"sensitive_keys": ("pass word",)},
            {"sensitive_keys": ("password\n",)},
            {"sensitive_keys": ("k" * 65,)},
            {"sensitive_keys": (3,)},
            {"max_depth": 0},
            {"max_depth": -1},
            {"max_depth": MAX_DEPTH_LIMIT + 1},
            {"max_depth": True},
            {"max_depth": 2.0},
            {"max_depth": "3"},
        ]
        for kwargs in bad:
            with self.subTest(kwargs=kwargs), self.assertRaises(RedactionError):
                RedactionConfig(**kwargs)


class TestRedactJsonLine(unittest.TestCase):
    def test_happy_path_compact_sorted_output(self) -> None:
        line = json.dumps({"msg": "hi bob@example.com", "api_key": "hunter2", "n": 1})
        self.assertEqual(redact_json_line(line), '{"api_key":"[REDACTED]","msg":"hi [REDACTED]","n":1}')

    def test_unicode_is_preserved(self) -> None:
        self.assertEqual(redact_json_line('{"msg": "café"}'), '{"msg":"café"}')

    def test_whitespace_around_object_is_allowed(self) -> None:
        self.assertEqual(redact_json_line('  {"a": 1}  '), '{"a":1}')

    def test_rejects_malformed_lines(self) -> None:
        bad = [
            "",
            "   ",
            '{"a": 1}\n',
            '{"a":\n1}',
            '{"a": 1}\r',
            "{not json",
            '{"a": 1} {"b": 2}',
            "[1, 2]",
            '"text"',
            "null",
            '{"a": NaN}',
            '{"a": [Infinity]}',
            '{"a": 1, "a": 2}',
            '{"a": {"b": 1, "b": 1}}',
            "[" * 100000 + "]" * 100000,
        ]
        for line in bad:
            with self.subTest(line=line[:30]), self.assertRaises(RedactionError):
                redact_json_line(line)

    def test_rejects_non_string_line(self) -> None:
        for line in (None, b"{}", {}):
            with self.subTest(line=line), self.assertRaises(RedactionError):
                redact_json_line(line)

    def test_depth_limit_applies(self) -> None:
        with self.assertRaises(RedactionError):
            redact_json_line('{"a": {"b": 1}}', RedactionConfig(max_depth=1))


if __name__ == "__main__":
    unittest.main()
