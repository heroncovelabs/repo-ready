import copy
import json
import unittest

from repo_ready.d30a_log_redact_248 import (
    DEFAULT_PLACEHOLDER,
    LogRedactError,
    RedactionConfig,
    RedactionResult,
    redact_json_line,
    redact_record,
    redact_text,
)

R = DEFAULT_PLACEHOLDER
# Credential-shaped values are assembled from parts so no full literal sits in the source.
AWS_KEY = "AKIA" + "ABCD" * 4
GITHUB_TOKEN = "ghp_" + "a1B2" * 9
SLACK_TOKEN = "xoxb-" + "1234-abcd" * 2
STRIPE_KEY = "sk_" + "live_" + "Zz9" * 6
BEARER_VALUE = "abc" + ".def-ghi_" + "jkl~mno+/=="


class TestRedactText(unittest.TestCase):
    def test_bearer_token_keeps_scheme(self) -> None:
        self.assertEqual(redact_text("Authorization: Bearer " + BEARER_VALUE), ("Authorization: Bearer " + R, 1))
        self.assertEqual(redact_text("auth=bearer " + BEARER_VALUE + " ok"), ("auth=bearer " + R + " ok", 1))

    def test_api_key_shapes(self) -> None:
        for key in (AWS_KEY, GITHUB_TOKEN, SLACK_TOKEN, STRIPE_KEY):
            with self.subTest(key=key):
                self.assertEqual(redact_text(f"using {key} now"), (f"using {R} now", 1))

    def test_email_addresses(self) -> None:
        self.assertEqual(
            redact_text("from alice@example.com to bob.smith+x@mail.example.org"),
            (f"from {R} to {R}", 2),
        )

    def test_key_value_credentials(self) -> None:
        self.assertEqual(
            redact_text("login password=hunter2 api_key: s3cr3t, db_password=pw&user=x"),
            (f"login password={R} api_key: {R}, db_password={R}&user=x", 3),
        )

    def test_key_value_before_bearer_does_not_leak(self) -> None:
        self.assertEqual(redact_text("token=Bearer " + BEARER_VALUE), ("token=Bearer " + R, 1))

    def test_url_credentials(self) -> None:
        self.assertEqual(
            redact_text("dsn postgres://admin:hunter2@db.internal:5432/app"),
            (f"dsn postgres://{R}@db.internal:5432/app", 1),
        )

    def test_clean_and_empty_text_unchanged(self) -> None:
        self.assertEqual(redact_text(""), ("", 0))
        self.assertEqual(redact_text("user logged in from 10.0.0.1"), ("user logged in from 10.0.0.1", 0))
        self.assertEqual(redact_text("password_hash computed; tokens=3"), ("password_hash computed; tokens=3", 0))

    def test_boundary_lengths_for_key_shapes(self) -> None:
        self.assertEqual(redact_text("AKIA" + "A" * 15)[1], 0)
        self.assertEqual(redact_text("AKIA" + "A" * 16)[1], 1)
        self.assertEqual(redact_text("AKIA" + "A" * 17)[1], 0)
        self.assertEqual(redact_text("ghp_" + "a" * 35)[1], 0)
        self.assertEqual(redact_text("ghp_" + "a" * 36)[1], 1)

    def test_is_idempotent(self) -> None:
        text = f"Bearer {BEARER_VALUE} password=hunter2 alice@example.com {AWS_KEY}"
        once, count = redact_text(text)
        self.assertEqual(count, 4)
        self.assertEqual(redact_text(once), (once, 0))

    def test_custom_placeholder(self) -> None:
        self.assertEqual(redact_text("password=hunter2", "***"), ("password=***", 1))

    def test_rejects_bad_arguments(self) -> None:
        for text in (None, 1, b"password=x", ["a"]):
            with self.subTest(text=text), self.assertRaises(LogRedactError):
                redact_text(text)  # type: ignore[arg-type]
        for placeholder in ("", "has space", "a@b.com", "x" * 65, "[R]\n", AWS_KEY, 5):
            with self.subTest(placeholder=placeholder), self.assertRaises(LogRedactError):
                redact_text("x", placeholder)  # type: ignore[arg-type]


class TestRedactRecord(unittest.TestCase):
    RECORD = {
        "msg": "request from alice@example.com",
        "level": "info",
        "headers": {"Authorization": "Bearer " + BEARER_VALUE, "Accept": "*/*"},
        "user": {"password": "hunter2", "id": 7, "API-Key": {"nested": [1, 2]}},
        "tags": ["ok", "key " + AWS_KEY, None, True, 1.5],
    }

    def test_happy_path(self) -> None:
        result = redact_record(self.RECORD)
        self.assertIsInstance(result, RedactionResult)
        self.assertEqual(
            result.record,
            {
                "headers": {"Accept": "*/*", "Authorization": R},
                "level": "info",
                "msg": "request from " + R,
                "tags": ["ok", "key " + R, None, True, 1.5],
                "user": {"API-Key": R, "id": 7, "password": R},
            },
        )
        self.assertEqual(result.redaction_count, 5)
        self.assertEqual(
            result.redacted_paths,
            ("/headers/Authorization", "/msg", "/tags/1", "/user/API-Key", "/user/password"),
        )

    def test_output_keys_are_sorted_and_deterministic(self) -> None:
        shuffled = dict(reversed(list(self.RECORD.items())))
        first, second = redact_record(self.RECORD), redact_record(shuffled)
        self.assertEqual(list(first.record), sorted(self.RECORD))
        self.assertEqual(list(first.record), list(second.record))
        self.assertEqual(first, second)

    def test_input_is_not_mutated(self) -> None:
        record = copy.deepcopy(self.RECORD)
        redact_record(record)
        self.assertEqual(record, self.RECORD)

    def test_empty_record_and_containers(self) -> None:
        self.assertEqual(redact_record({}), RedactionResult(record={}, redaction_count=0, redacted_paths=()))
        result = redact_record({"a": [], "b": {}, "c": ""})
        self.assertEqual(result.record, {"a": [], "b": {}, "c": ""})
        self.assertEqual(result.redaction_count, 0)

    def test_sensitive_key_matching_is_normalized_and_exact(self) -> None:
        record = {"ACCESS-TOKEN": 1, "client.secret": None, "token_count": 3, "secretive": "no"}
        result = redact_record(record)
        self.assertEqual(result.record, {"ACCESS-TOKEN": R, "client.secret": R, "secretive": "no", "token_count": 3})
        self.assertEqual(result.redacted_paths, ("/ACCESS-TOKEN", "/client.secret"))

    def test_pointer_escaping(self) -> None:
        result = redact_record({"a/b": {"c~d": "alice@example.com"}})
        self.assertEqual(result.redacted_paths, ("/a~1b/c~0d",))

    def test_redacting_twice_is_stable(self) -> None:
        once = redact_record(self.RECORD)
        twice = redact_record(once.record)
        self.assertEqual(twice.record, once.record)
        self.assertEqual((twice.redaction_count, twice.redacted_paths), (0, ()))

    def test_custom_config(self) -> None:
        config = RedactionConfig(placeholder="<hidden>", sensitive_keys=("ssn",))
        result = redact_record({"ssn": "123", "password": "hunter2", "note": "password=hunter2"}, config)
        self.assertEqual(result.record, {"note": "password=<hidden>", "password": "hunter2", "ssn": "<hidden>"})

    def test_max_depth_boundary(self) -> None:
        config = RedactionConfig(max_depth=2)
        self.assertEqual(redact_record({"a": {"b": 1}}, config).record, {"a": {"b": 1}})
        self.assertEqual(redact_record({"a": [1]}, config).record, {"a": [1]})
        for record in ({"a": {"b": {"c": 1}}}, {"a": [[1]]}, {"password": {"x": {"y": 1}}}):
            with self.subTest(record=record), self.assertRaises(LogRedactError):
                redact_record(record, config)

    def test_rejects_malformed_records(self) -> None:
        bad = [
            None,
            [],
            "{}",
            {1: "x"},
            {"a": {2: "x"}},
            {"a": (1, 2)},
            {"a": {1, 2}},
            {"a": b"bytes"},
            {"a": float("nan")},
            {"a": [float("inf")]},
            {"password": float("-inf")},
            {"secret": {3: "hidden"}},
            {"token": object()},
        ]
        for record in bad:
            with self.subTest(record=record), self.assertRaises(LogRedactError):
                redact_record(record)  # type: ignore[arg-type]

    def test_rejects_bad_config_argument(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_record({}, {"placeholder": "x"})  # type: ignore[arg-type]


class TestRedactionConfig(unittest.TestCase):
    def test_defaults(self) -> None:
        config = RedactionConfig()
        self.assertEqual(config.placeholder, R)
        self.assertIn("apikey", config.normalized_keys)
        self.assertEqual(config.max_depth, 32)

    def test_accepts_boundaries(self) -> None:
        RedactionConfig(max_depth=1)
        RedactionConfig(max_depth=256)
        RedactionConfig(placeholder="x" * 64, sensitive_keys=())

    def test_rejects_invalid_values(self) -> None:
        bad = [
            {"placeholder": ""},
            {"placeholder": "x" * 65},
            {"placeholder": "a b"},
            {"placeholder": "[R]\n"},
            {"placeholder": "x@example.com"},
            {"placeholder": None},
            {"sensitive_keys": ["password"]},
            {"sensitive_keys": "password"},
            {"sensitive_keys": ("",)},
            {"sensitive_keys": ("--",)},
            {"sensitive_keys": ("pass word",)},
            {"sensitive_keys": ("password\n",)},
            {"sensitive_keys": ("api_key", "API-KEY")},
            {"sensitive_keys": (1,)},
            {"max_depth": 0},
            {"max_depth": -1},
            {"max_depth": 257},
            {"max_depth": True},
            {"max_depth": 2.0},
            {"max_depth": "3"},
        ]
        for kwargs in bad:
            with self.subTest(kwargs=kwargs), self.assertRaises(LogRedactError):
                RedactionConfig(**kwargs)  # type: ignore[arg-type]


class TestRedactJsonLine(unittest.TestCase):
    def test_happy_path_is_canonical(self) -> None:
        line = json.dumps({"z": "contact alice@example.com", "a": {"password": "hunter2"}, "n": 1})
        self.assertEqual(redact_json_line(line), '{"a":{"password":"' + R + '"},"n":1,"z":"contact ' + R + '"}')

    def test_preserves_unicode(self) -> None:
        self.assertEqual(redact_json_line('{"msg": "caf\\u00e9"}'), '{"msg":"café"}')

    def test_empty_object(self) -> None:
        self.assertEqual(redact_json_line("{}"), "{}")
        self.assertEqual(redact_json_line("  {} "), "{}")

    def test_rejects_malformed_lines(self) -> None:
        bad = [
            "",
            "   ",
            "{}\n",
            '{"a": 1}\r',
            '{"a":\n1}',
            "{not json",
            "[]",
            '"text"',
            "null",
            "1",
            '{"a": 1} {"b": 2}',
            '{"a": 1, "a": 2}',
            '{"a": NaN}',
            '{"a": [Infinity]}',
            '{"a": -Infinity}',
            '{"a": "x\\ud800"}',
            '{"\\udc00": 1}',
            "[" * 5000 + "]" * 5000,
            None,
            b"{}",
        ]
        for line in bad:
            with self.subTest(line=line if not isinstance(line, str) else line[:20]), self.assertRaises(LogRedactError):
                redact_json_line(line)  # type: ignore[arg-type]

    def test_depth_limit_applies(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_json_line('{"a": {"b": 1}}', RedactionConfig(max_depth=1))


if __name__ == "__main__":
    unittest.main()
