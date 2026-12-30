import json
import unittest

from repo_ready.d30a_log_redact_148 import (
    DEFAULT_SENSITIVE_KEYS,
    REDACTED,
    LogRedactError,
    Redaction,
    RedactionPolicy,
    RedactionResult,
    redact_json_line,
    redact_record,
    redact_text,
)

# Token-shaped values are assembled from parts so no full credential literal appears in the source.
AWS_KEY = "AKIA" + "ABCD" * 4
GITHUB_TOKEN = "ghp" + "_" + "a1B2" * 9
SLACK_TOKEN = "xoxb" + "-" + "1234567890-abcdef"
BEARER_VALUE = "abc" + "DEF.123-xyz_" + "~+/="


class TestRedactText(unittest.TestCase):
    def test_bearer_token(self) -> None:
        text, rules = redact_text(f"Authorization: Bearer {BEARER_VALUE} sent")
        self.assertEqual(text, f"Authorization: Bearer {REDACTED} sent")
        self.assertEqual(rules, ("bearer-token",))

    def test_bearer_is_case_insensitive_and_keeps_scheme(self) -> None:
        self.assertEqual(redact_text("bearer hunter2")[0], f"bearer {REDACTED}")

    def test_api_key_shapes(self) -> None:
        cases = [
            (AWS_KEY, "aws-access-key"),
            (GITHUB_TOKEN, "github-token"),
            (SLACK_TOKEN, "slack-token"),
        ]
        for secret, rule in cases:
            with self.subTest(rule=rule):
                self.assertEqual(redact_text(f"key {secret} used"), (f"key {REDACTED} used", (rule,)))

    def test_url_credentials_keep_user_and_host(self) -> None:
        text, rules = redact_text("connect postgres://app:hunter2@db.internal/main")
        self.assertEqual(text, f"connect postgres://app:{REDACTED}@db.internal/main")
        self.assertEqual(rules, ("url-credentials",))

    def test_credential_assignment(self) -> None:
        text, rules = redact_text("login password=hunter2, api_key: s3cr3t; token=abc&x=1")
        self.assertEqual(text, f"login password={REDACTED}, api_key: {REDACTED}; token={REDACTED}&x=1")
        self.assertEqual(rules, ("credential-assignment",))

    def test_email(self) -> None:
        text, rules = redact_text("from alice.smith+logs@mail.example.org, cc bob@example.com.")
        self.assertEqual(text, f"from {REDACTED}, cc {REDACTED}.")
        self.assertEqual(rules, ("email",))

    def test_rules_reported_once_in_fixed_order(self) -> None:
        text, rules = redact_text(f"a@b.io password=x Bearer y c@d.io {AWS_KEY}")
        self.assertEqual(rules, ("bearer-token", "aws-access-key", "credential-assignment", "email"))
        self.assertEqual(text, f"{REDACTED} password={REDACTED} Bearer {REDACTED} {REDACTED} {REDACTED}")

    def test_assignment_of_bearer_does_not_leak_token(self) -> None:
        text, _ = redact_text("token=Bearer hunter2")
        self.assertNotIn("hunter2", text)
        self.assertNotIn("Bearer", text.replace(f"={REDACTED}", ""))

    def test_custom_placeholder(self) -> None:
        self.assertEqual(redact_text("password=hunter2", "***")[0], "password=***")

    def test_clean_and_empty_text_unchanged(self) -> None:
        for raw in ("", "request served in 12ms", "user@localhost", "Bearer", "@example.com"):
            with self.subTest(raw=raw):
                self.assertEqual(redact_text(raw), (raw, ()))

    def test_idempotent(self) -> None:
        once, _ = redact_text(f"Bearer x password=y z@e.io {AWS_KEY}")
        self.assertEqual(redact_text(once), (once, ()))

    def test_rejects_bad_arguments(self) -> None:
        for text, placeholder in ((None, REDACTED), (b"x", REDACTED), ("x", ""), ("x", " "), ("x", "a\nb"), ("x", 5)):
            with self.subTest(text=text, placeholder=placeholder), self.assertRaises(LogRedactError):
                redact_text(text, placeholder)  # type: ignore[arg-type]


class TestRedactionPolicy(unittest.TestCase):
    def test_defaults(self) -> None:
        policy = RedactionPolicy()
        self.assertEqual(policy.sensitive_keys, DEFAULT_SENSITIVE_KEYS)
        self.assertEqual(policy.placeholder, REDACTED)
        self.assertEqual(policy.max_depth, 32)

    def test_sensitive_key_matching_ignores_case_and_separators(self) -> None:
        policy = RedactionPolicy()
        for key in ("password", "DB_PASSWORD", "x-api-key", "apiKey", "Authorization", "refresh.token", "Set-Cookie"):
            with self.subTest(key=key):
                self.assertTrue(policy.is_sensitive_key(key))
        for key in ("user", "message", "level", "api", ""):
            with self.subTest(key=key):
                self.assertFalse(policy.is_sensitive_key(key))

    def test_boundary_depths_accepted(self) -> None:
        self.assertEqual(RedactionPolicy(max_depth=1).max_depth, 1)
        self.assertEqual(RedactionPolicy(max_depth=256).max_depth, 256)

    def test_rejects_invalid_policies(self) -> None:
        bad = [
            {"sensitive_keys": ["token"]},
            {"sensitive_keys": ("",)},
            {"sensitive_keys": ("Token",)},
            {"sensitive_keys": ("api_key",)},
            {"sensitive_keys": ("token\n",)},
            {"sensitive_keys": (3,)},
            {"placeholder": ""},
            {"placeholder": "   "},
            {"placeholder": "x\n"},
            {"placeholder": "\t[R]"},
            {"placeholder": None},
            {"placeholder": "a@b.io"},
            {"max_depth": 0},
            {"max_depth": -1},
            {"max_depth": 257},
            {"max_depth": True},
            {"max_depth": 2.0},
            {"max_depth": "3"},
        ]
        for kwargs in bad:
            with self.subTest(kwargs=kwargs), self.assertRaises(LogRedactError):
                RedactionPolicy(**kwargs)  # type: ignore[arg-type]


class TestRedactRecord(unittest.TestCase):
    def test_happy_path(self) -> None:
        record = {
            "msg": "login by alice@example.com",
            "level": "info",
            "headers": {"Authorization": "Bearer hunter2", "Accept": "json"},
            "attempts": 2,
            "ok": True,
            "latency": 1.5,
            "extra": None,
        }
        result = redact_record(record)
        self.assertIsInstance(result, RedactionResult)
        self.assertEqual(
            result.record,
            {
                "attempts": 2,
                "extra": None,
                "headers": {"Accept": "json", "Authorization": REDACTED},
                "latency": 1.5,
                "level": "info",
                "msg": f"login by {REDACTED}",
                "ok": True,
            },
        )
        self.assertEqual(
            result.redactions,
            (Redaction("/headers/Authorization", "sensitive-key"), Redaction("/msg", "email")),
        )
        self.assertTrue(result.changed)

    def test_sensitive_key_replaces_any_value_type(self) -> None:
        record = {"password": {"nested": [1, 2]}, "token_ids": [1], "secret": 42, "api_key": None}
        result = redact_record(record)
        self.assertEqual(set(result.record.values()), {REDACTED})
        self.assertEqual(
            [r.path for r in result.redactions], ["/api_key", "/password", "/secret", "/token_ids"]
        )

    def test_lists_and_pointer_escaping(self) -> None:
        record = {"a/b": ["ok", "mail x@y.io"], "c~d": [{"pwd": "hunter2"}]}
        result = redact_record(record)
        self.assertEqual(result.record, {"a/b": ["ok", f"mail {REDACTED}"], "c~d": [{"pwd": "hunter2"}]})
        self.assertEqual(result.redactions, (Redaction("/a~1b/1", "email"),))

    def test_multiple_rules_on_one_value(self) -> None:
        result = redact_record({"msg": f"Bearer x from a@b.io key {AWS_KEY}"})
        self.assertEqual(
            [r.rule for r in result.redactions], ["bearer-token", "aws-access-key", "email"]
        )
        self.assertEqual({r.path for r in result.redactions}, {"/msg"})

    def test_input_not_mutated(self) -> None:
        record = {"password": "hunter2", "nested": {"msg": "a@b.io"}}
        snapshot = json.dumps(record)
        redact_record(record)
        self.assertEqual(json.dumps(record), snapshot)

    def test_empty_record(self) -> None:
        result = redact_record({})
        self.assertEqual(result, RedactionResult(record={}, redactions=()))
        self.assertFalse(result.changed)

    def test_deterministic_regardless_of_key_order(self) -> None:
        first = redact_record({"b": "x@y.io", "a": {"z": 1, "token": "t"}})
        second = redact_record({"a": {"token": "t", "z": 1}, "b": "x@y.io"})
        self.assertEqual(first, second)
        self.assertEqual(list(first.record), ["a", "b"])
        self.assertEqual(list(first.record["a"]), ["token", "z"])  # type: ignore[arg-type]

    def test_custom_policy(self) -> None:
        policy = RedactionPolicy(sensitive_keys=("ssn",), placeholder="<hidden>")
        result = redact_record({"user_ssn": "123", "password": "kept-as-key", "note": "password=x"}, policy)
        self.assertEqual(
            result.record, {"note": "password=<hidden>", "password": "kept-as-key", "user_ssn": "<hidden>"}
        )

    def test_max_depth_boundary(self) -> None:
        policy = RedactionPolicy(max_depth=2)
        self.assertEqual(redact_record({"a": {"b": 1}}, policy).record, {"a": {"b": 1}})
        self.assertEqual(redact_record({"a": [1]}, policy).record, {"a": [1]})
        for record in ({"a": {"b": {"c": 1}}}, {"a": [[1]]}, {"a": [{}]}, {"secret": {"b": {}}}):
            with self.subTest(record=record), self.assertRaises(LogRedactError):
                redact_record(record, policy)

    def test_rejects_malformed_records(self) -> None:
        bad = [
            None,
            [],
            "{}",
            {1: "x"},
            {"a": {2: "x"}},
            {"a": (1, 2)},
            {"a": {1, 2}},
            {"a": float("nan")},
            {"a": [float("inf")]},
            {"a": b"bytes"},
            {"a": object()},
            {"password": float("-inf")},
            {"secret": [object()]},
            {"token": {3: "x"}},
        ]
        for record in bad:
            with self.subTest(record=record), self.assertRaises(LogRedactError):
                redact_record(record)  # type: ignore[arg-type]

    def test_rejects_bad_policy_argument(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_record({}, {"placeholder": "x"})  # type: ignore[arg-type]


class TestRedactJsonLine(unittest.TestCase):
    def test_canonical_output(self) -> None:
        line = '{"msg": "user bob@example.com", "auth": {"token": "hunter2"}, "n": 1}'
        self.assertEqual(
            redact_json_line(line),
            '{"auth":{"token":"[REDACTED]"},"msg":"user [REDACTED]","n":1}',
        )

    def test_non_ascii_preserved_and_stable(self) -> None:
        line = '{"msg": "caf\\u00e9 password=hunter2"}'
        out = redact_json_line(line)
        self.assertEqual(out, '{"msg":"café password=[REDACTED]"}')
        self.assertEqual(redact_json_line(out), out)

    def test_empty_object(self) -> None:
        self.assertEqual(redact_json_line("{}"), "{}")
        self.assertEqual(redact_json_line("  { }  "), "{}")

    def test_rejects_malformed_lines(self) -> None:
        bad = [
            "",
            "   ",
            "{}\n",
            '{"a": 1}\r\n',
            '{"a":\n1}',
            "{not json",
            "[]",
            '"text"',
            "null",
            "1",
            '{"a": NaN}',
            '{"a": Infinity}',
            '{"a": -Infinity}',
            '{"a": 1, "a": 2}',
            '{"a": {"b": 1, "b": 2}}',
            '{"a": 1} {"b": 2}',
            '{"a": ' + "[" * 100_000 + "]" * 100_000 + "}",
            None,
            b"{}",
        ]
        for line in bad:
            with self.subTest(line=line), self.assertRaises(LogRedactError):
                redact_json_line(line)  # type: ignore[arg-type]

    def test_depth_limit_applies(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_json_line('{"a": {"b": {}}}', RedactionPolicy(max_depth=2))


if __name__ == "__main__":
    unittest.main()
