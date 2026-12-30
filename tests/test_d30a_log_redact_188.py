import json
import unittest
from collections import OrderedDict

from repo_ready.d30a_log_redact_188 import (
    DEFAULT_PLACEHOLDER,
    LogRedactError,
    Redaction,
    RedactionConfig,
    RedactionResult,
    redact_json_line,
    redact_record,
)

R = DEFAULT_PLACEHOLDER
# Token-shaped values are assembled from parts so no full credential literal lives in source.
AWS_KEY = "AKIA" + "ABCD" * 4
GITHUB_TOKEN = "ghp" + "_" + "a1B2" * 9
OPENAI_KEY = "sk" + "-" + "x9Y8" * 6
STRIPE_KEY = "sk" + "_live_" + "Q" * 16
SLACK_TOKEN = "xox" + "b-" + "1234567890-abc"


class TestRedactRecordHappyPaths(unittest.TestCase):
    def test_clean_record_is_unchanged(self) -> None:
        record = {"level": "info", "msg": "started", "pid": 7, "ratio": 0.5, "ok": True, "extra": None}
        result = redact_record(record)
        self.assertEqual(result, RedactionResult(record=record, redactions=()))
        self.assertEqual(result.total, 0)

    def test_sensitive_keys_replaced_wholesale(self) -> None:
        record = {"Password": "hunter2", "api-key": 12345, "Authorization": {"scheme": "Basic"}, "user": "bob"}
        result = redact_record(record)
        self.assertEqual(result.record, {"Authorization": R, "Password": R, "api-key": R, "user": "bob"})
        self.assertEqual(
            result.redactions,
            (
                Redaction("/Authorization", "sensitive-key", 1),
                Redaction("/Password", "sensitive-key", 1),
                Redaction("/api-key", "sensitive-key", 1),
            ),
        )

    def test_bearer_token_in_message(self) -> None:
        result = redact_record({"msg": "header was bearer abc.DEF-123_x/y+z== ok"})
        self.assertEqual(result.record, {"msg": f"header was bearer {R} ok"})
        self.assertEqual(result.redactions, (Redaction("/msg", "bearer-token", 1),))

    def test_api_key_shapes(self) -> None:
        for key in (AWS_KEY, GITHUB_TOKEN, OPENAI_KEY, STRIPE_KEY, SLACK_TOKEN):
            with self.subTest(key=key):
                result = redact_record({"msg": f"using {key} now"})
                self.assertEqual(result.record, {"msg": f"using {R} now"})
                self.assertEqual(result.redactions, (Redaction("/msg", "api-key", 1),))

    def test_email_addresses(self) -> None:
        result = redact_record({"msg": "from alice.smith+logs@mail.example.co.uk to bob@example.com"})
        self.assertEqual(result.record, {"msg": f"from {R} to {R}"})
        self.assertEqual(result.redactions, (Redaction("/msg", "email", 2),))

    def test_credential_assignments(self) -> None:
        result = redact_record({"query": "user=bob&password=hunter2&api_key: s3cr3t, pwd=x"})
        self.assertEqual(result.record, {"query": f"user=bob&password={R}&api_key: {R}, pwd={R}"})
        self.assertEqual(result.redactions, (Redaction("/query", "credential-assignment", 3),))

    def test_url_credentials_keep_host(self) -> None:
        result = redact_record({"dsn": "postgres://admin:hunter2@db.internal:5432/app"})
        self.assertEqual(result.record, {"dsn": f"postgres://{R}@db.internal:5432/app"})
        self.assertEqual(result.redactions, (Redaction("/dsn", "url-credentials", 1),))

    def test_nested_paths_use_json_pointer(self) -> None:
        record = {"ctx": {"a/b": ["ok", "mail me@example.org"], "x~y": {"secret": "s"}}}
        result = redact_record(record)
        self.assertEqual(result.record, {"ctx": {"a/b": ["ok", f"mail {R}"], "x~y": {"secret": R}}})
        self.assertEqual(
            result.redactions,
            (
                Redaction("/ctx/a~1b/1", "email", 1),
                Redaction("/ctx/x~0y/secret", "sensitive-key", 1),
            ),
        )
        self.assertEqual(result.total, 2)

    def test_multiple_kinds_in_one_string_sorted_by_kind(self) -> None:
        result = redact_record({"msg": f"bob@example.com sent Bearer tok123 with {AWS_KEY}"})
        self.assertEqual(result.record, {"msg": f"{R} sent Bearer {R} with {R}"})
        self.assertEqual(
            [item.kind for item in result.redactions],
            ["api-key", "bearer-token", "email"],
        )

    def test_input_is_not_mutated(self) -> None:
        record = {"token": "abc", "items": [{"msg": "a@b.io"}]}
        snapshot = json.loads(json.dumps(record))
        redact_record(record)
        self.assertEqual(record, snapshot)

    def test_custom_config(self) -> None:
        config = RedactionConfig(placeholder="***", sensitive_keys=("session_id",))
        result = redact_record({"SessionID": "abc", "password": "kept-by-key-rules"}, config)
        self.assertEqual(result.record, {"SessionID": "***", "password": "kept-by-key-rules"})


class TestEdgeCases(unittest.TestCase):
    def test_empty_record_and_containers(self) -> None:
        self.assertEqual(redact_record({}), RedactionResult(record={}))
        self.assertEqual(redact_record({"a": [], "b": {}, "c": ""}).record, {"a": [], "b": {}, "c": ""})

    def test_output_keys_are_sorted_and_deterministic(self) -> None:
        record = OrderedDict([("z", 1), ("token", "t"), ("a", {"y": "u@example.com", "b": 2})])
        first = redact_record(record)
        self.assertEqual(list(first.record), ["a", "token", "z"])
        self.assertEqual(list(first.record["a"]), ["b", "y"])
        self.assertEqual(first, redact_record(dict(reversed(list(record.items())))))

    def test_max_depth_boundary(self) -> None:
        config = RedactionConfig(max_depth=3)
        self.assertEqual(redact_record({"a": {"b": ["x"]}}, config).record, {"a": {"b": ["x"]}})
        with self.assertRaises(LogRedactError):
            redact_record({"a": {"b": [["x"]]}}, config)
        self.assertEqual(redact_record({"a": 1}, RedactionConfig(max_depth=1)).record, {"a": 1})

    def test_depth_is_validated_under_sensitive_keys(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_record({"token": {"a": {"b": 1}}}, RedactionConfig(max_depth=2))

    def test_near_misses_are_kept(self) -> None:
        record = {"msg": "bearer", "short": "AKIA" + "ABC", "at": "user@localhost", "tokens": 5}
        result = redact_record(record)
        self.assertEqual(result.record, record)
        self.assertEqual(result.redactions, ())


class TestRedactJsonLine(unittest.TestCase):
    def test_canonical_output(self) -> None:
        line = json.dumps({"msg": "hi a@b.io", "password": "x", "n": 1, "u": "café"})
        self.assertEqual(redact_json_line(line), '{"msg":"hi [REDACTED]","n":1,"password":"[REDACTED]","u":"café"}')

    def test_surrounding_spaces_allowed(self) -> None:
        self.assertEqual(redact_json_line('  {"a": 1}  '), '{"a":1}')

    def test_rejects_malformed_lines(self) -> None:
        bad = [
            "",
            "   ",
            '{"a": 1}\n',
            '{"a":\n1}',
            '{"a": 1}\r',
            "{not json",
            "[1, 2]",
            '"text"',
            "null",
            '{"a": 1, "a": 2}',
            '{"a": NaN}',
            '{"a": Infinity}',
            '{"a": -Infinity}',
            '{"a": 1} {"b": 2}',
            "[" * 5000 + "]" * 5000,
        ]
        for line in bad:
            with self.subTest(line=line[:30]), self.assertRaises(LogRedactError):
                redact_json_line(line)

    def test_rejects_non_string_line(self) -> None:
        for line in (None, b"{}", {"a": 1}):
            with self.subTest(line=line), self.assertRaises(LogRedactError):
                redact_json_line(line)


class TestInvalidInputs(unittest.TestCase):
    def test_rejects_non_mapping_records(self) -> None:
        for record in (None, [], "{}", 3, [("a", 1)]):
            with self.subTest(record=record), self.assertRaises(LogRedactError):
                redact_record(record)

    def test_rejects_malformed_values(self) -> None:
        bad = [
            {1: "x"},
            {"a": {None: 1}},
            {"a": float("nan")},
            {"a": [float("inf")]},
            {"a": -float("inf")},
            {"a": (1, 2)},
            {"a": {1, 2}},
            {"a": b"bytes"},
            {"a": object()},
            {"password": object()},
        ]
        for record in bad:
            with self.subTest(record=record), self.assertRaises(LogRedactError):
                redact_record(record)

    def test_rejects_bad_config(self) -> None:
        bad = [
            {"placeholder": ""},
            {"placeholder": "x\n"},
            {"placeholder": "a\tb"},
            {"placeholder": 3},
            {"sensitive_keys": ["token"]},
            {"sensitive_keys": ("",)},
            {"sensitive_keys": ("-",)},
            {"sensitive_keys": ("_.",)},
            {"sensitive_keys": ("ok", "bad key")},
            {"sensitive_keys": ("token\n",)},
            {"sensitive_keys": (5,)},
            {"max_depth": 0},
            {"max_depth": -1},
            {"max_depth": 1001},
            {"max_depth": True},
            {"max_depth": 2.0},
            {"max_depth": "3"},
        ]
        for kwargs in bad:
            with self.subTest(kwargs=kwargs), self.assertRaises(LogRedactError):
                RedactionConfig(**kwargs)

    def test_config_limits_accepted(self) -> None:
        self.assertEqual(RedactionConfig(max_depth=1000).max_depth, 1000)
        self.assertEqual(RedactionConfig(sensitive_keys=()).sensitive_keys, ())

    def test_rejects_wrong_config_type(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_record({}, {"placeholder": "x"})
        with self.assertRaises(LogRedactError):
            redact_json_line("{}", "config")


if __name__ == "__main__":
    unittest.main()
