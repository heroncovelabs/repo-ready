import json
import unittest

from repo_ready.d30b_log_redact_208 import (
    DEFAULT_PLACEHOLDER,
    MAX_DEPTH_LIMIT,
    LogRedactError,
    RedactionConfig,
    RedactionResult,
    redact_json_line,
    redact_record,
    redact_text,
)

R = DEFAULT_PLACEHOLDER
# Secret-shaped values are assembled from parts so no full literal is in source.
AWS_KEY = "AKIA" + "ABCD" * 4
GITHUB_TOKEN = "ghp_" + "a1B2" * 9
SK_KEY = "sk-" + "x9Y8" * 5
SLACK_TOKEN = "xoxb-" + "1234-abcd" * 2
BEARER = "abc.def" + "-ghi_" * 3


class TestRedactText(unittest.TestCase):
    def test_empty_and_clean_text(self) -> None:
        self.assertEqual(redact_text(""), ("", 0))
        self.assertEqual(redact_text("user logged in"), ("user logged in", 0))

    def test_bearer_token_keeps_keyword(self) -> None:
        self.assertEqual(redact_text(f"Authorization: Bearer {BEARER}"), (f"Authorization: Bearer {R}", 1))
        self.assertEqual(redact_text(f"bearer   {BEARER}=="), (f"bearer   {R}", 1))

    def test_api_key_formats(self) -> None:
        for secret in (AWS_KEY, GITHUB_TOKEN, SK_KEY, SLACK_TOKEN):
            with self.subTest(secret=secret[:4]):
                self.assertEqual(redact_text(f"key {secret} used"), (f"key {R} used", 1))

    def test_short_lookalikes_are_kept(self) -> None:
        for text in ("AKIA123", "ghp_short", "sk-tiny", "xoxb-1"):
            with self.subTest(text=text):
                self.assertEqual(redact_text(text), (text, 0))

    def test_key_value_credentials(self) -> None:
        text = "login password=hunter2&token: abc123; user=bob"
        self.assertEqual(redact_text(text), (f"login password={R}&token: {R}; user=bob", 2))

    def test_email(self) -> None:
        self.assertEqual(redact_text("mail alice.b+x@example.co.uk now"), (f"mail {R} now", 1))
        self.assertEqual(redact_text("not@an-email"), ("not@an-email", 0))

    def test_url_credentials_before_email(self) -> None:
        text = "connect postgres://admin:hunter2@db.example.com:5432/app"
        self.assertEqual(redact_text(text), (f"connect postgres://{R}@db.example.com:5432/app", 1))

    def test_multiple_matches_counted(self) -> None:
        text = f"a@example.com b@example.org {AWS_KEY}"
        self.assertEqual(redact_text(text), (f"{R} {R} {R}", 3))

    def test_idempotent(self) -> None:
        once, _ = redact_text(f"Bearer {BEARER} password=hunter2 x@example.com")
        self.assertEqual(redact_text(once), (once, 0))

    def test_custom_placeholder(self) -> None:
        self.assertEqual(redact_text("pwd=hunter2", "***"), ("pwd=***", 1))

    def test_invalid_arguments(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_text(b"bytes")  # type: ignore[arg-type]
        for placeholder in ("", " x", "x ", "a\nb", "é", "a@example.com"):
            with self.subTest(placeholder=placeholder), self.assertRaises(LogRedactError):
                redact_text("x", placeholder)


class TestRedactionConfig(unittest.TestCase):
    def test_defaults(self) -> None:
        config = RedactionConfig()
        self.assertEqual(config.placeholder, R)
        self.assertEqual(list(config.sensitive_keys), sorted(config.sensitive_keys))
        self.assertTrue(config.is_sensitive("Authorization"))
        self.assertTrue(config.is_sensitive("API-Key"))
        self.assertFalse(config.is_sensitive("message"))

    def test_keys_normalized_sorted_and_deduplicated(self) -> None:
        config = RedactionConfig(sensitive_keys=["X-Token", "x_token", "Alpha"])
        self.assertEqual(config.sensitive_keys, ("alpha", "x_token"))

    def test_empty_sensitive_keys_allowed(self) -> None:
        self.assertEqual(RedactionConfig(sensitive_keys=()).sensitive_keys, ())

    def test_max_depth_boundaries(self) -> None:
        self.assertEqual(RedactionConfig(max_depth=1).max_depth, 1)
        self.assertEqual(RedactionConfig(max_depth=MAX_DEPTH_LIMIT).max_depth, MAX_DEPTH_LIMIT)
        for depth in (0, -1, MAX_DEPTH_LIMIT + 1, True, 2.0, "3"):
            with self.subTest(depth=depth), self.assertRaises(LogRedactError):
                RedactionConfig(max_depth=depth)  # type: ignore[arg-type]

    def test_invalid_sensitive_keys(self) -> None:
        for keys in ("password", [""], ["a b"], ["pass\n"], [1], None):
            with self.subTest(keys=keys), self.assertRaises(LogRedactError):
                RedactionConfig(sensitive_keys=keys)  # type: ignore[arg-type]

    def test_invalid_placeholder(self) -> None:
        for placeholder in ("", "   ", "x\n", None, f"Bearer {BEARER}"):
            with self.subTest(placeholder=placeholder), self.assertRaises(LogRedactError):
                RedactionConfig(placeholder=placeholder)  # type: ignore[arg-type]


class TestRedactRecord(unittest.TestCase):
    def test_empty_record(self) -> None:
        self.assertEqual(redact_record({}), RedactionResult(record={}, count=0, paths=()))

    def test_happy_path(self) -> None:
        record = {
            "msg": "login by alice@example.com",
            "level": "info",
            "password": "hunter2",
            "headers": {"Authorization": f"Bearer {BEARER}", "accept": "json"},
            "events": [{"note": f"key {AWS_KEY}"}, 3, None, True, 1.5],
        }
        result = redact_record(record)
        self.assertEqual(
            result.record,
            {
                "events": [{"note": f"key {R}"}, 3, None, True, 1.5],
                "headers": {"Authorization": R, "accept": "json"},
                "level": "info",
                "msg": f"login by {R}",
                "password": R,
            },
        )
        self.assertEqual(result.count, 4)
        self.assertEqual(result.paths, ("/events/0/note", "/headers/Authorization", "/msg", "/password"))

    def test_input_not_mutated_and_output_keys_sorted(self) -> None:
        record = {"b": "x@example.com", "a": {"z": 1, "y": 2}}
        snapshot = json.dumps(record)
        result = redact_record(record)
        self.assertEqual(json.dumps(record), snapshot)
        self.assertEqual(list(result.record), ["a", "b"])
        self.assertEqual(list(result.record["a"]), ["y", "z"])

    def test_deterministic_regardless_of_insertion_order(self) -> None:
        first = redact_record({"token": "t", "msg": "pwd=1", "a": "b@example.com"})
        second = redact_record({"a": "b@example.com", "msg": "pwd=1", "token": "t"})
        self.assertEqual(first, second)

    def test_sensitive_key_redacts_any_type(self) -> None:
        result = redact_record({"secret": {"nested": [1, 2]}, "token": 0, "cookie": None})
        self.assertEqual(result.record, {"cookie": R, "secret": R, "token": R})
        self.assertEqual(result.paths, ("/cookie", "/secret", "/token"))

    def test_already_redacted_not_counted(self) -> None:
        result = redact_record({"password": R, "msg": f"password={R}"})
        self.assertEqual(result.count, 0)
        self.assertEqual(result.paths, ())

    def test_pointer_escaping(self) -> None:
        result = redact_record({"a/b": {"c~d": "x@example.com"}})
        self.assertEqual(result.paths, ("/a~1b/c~0d",))

    def test_custom_sensitive_keys(self) -> None:
        config = RedactionConfig(sensitive_keys=["session-id"])
        result = redact_record({"Session_ID": "abc", "password": "plain"}, config)
        self.assertEqual(result.record, {"Session_ID": R, "password": "plain"})

    def test_max_depth_boundary(self) -> None:
        config = RedactionConfig(max_depth=2)
        self.assertEqual(redact_record({"a": {"b": 1}}, config).record, {"a": {"b": 1}})
        self.assertEqual(redact_record({"a": [1]}, config).record, {"a": [1]})
        for record in ({"a": {"b": {}}}, {"a": [[]]}, {"secret": {"b": {}}}):
            with self.subTest(record=record), self.assertRaises(LogRedactError):
                redact_record(record, config)

    def test_malformed_records(self) -> None:
        bad = (
            [],
            "text",
            None,
            {1: "x"},
            {"a": {2: "x"}},
            {"a": float("nan")},
            {"a": [float("inf")]},
            {"a": (1, 2)},
            {"a": {1, 2}},
            {"a": b"x"},
            {"secret": float("nan")},
            {"secret": {3: "x"}},
            {"token": object()},
        )
        for record in bad:
            with self.subTest(record=record), self.assertRaises(LogRedactError):
                redact_record(record)  # type: ignore[arg-type]

    def test_invalid_config(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_record({}, {"placeholder": "x"})  # type: ignore[arg-type]


class TestRedactJsonLine(unittest.TestCase):
    def test_happy_path_is_sorted_and_compact(self) -> None:
        line = json.dumps({"msg": "pwd=hunter2", "user": "bob@example.com", "n": 1})
        self.assertEqual(redact_json_line(line), f'{{"msg":"pwd={R}","n":1,"user":"{R}"}}')

    def test_byte_identical_output(self) -> None:
        line = '{"b": 1, "a": "token=abc"}'
        self.assertEqual(redact_json_line(line), redact_json_line(line))

    def test_unicode_preserved(self) -> None:
        self.assertEqual(redact_json_line('{"m": "caf\\u00e9"}'), '{"m":"café"}')

    def test_empty_object(self) -> None:
        self.assertEqual(redact_json_line("{}"), "{}")

    def test_malformed_lines(self) -> None:
        bad = (
            "",
            "   ",
            "{}\n",
            '{"a":\n1}',
            "{}\r",
            "[1, 2]",
            '"text"',
            "null",
            "{",
            '{"a": 1} x',
            '{"a": 1, "a": 2}',
            '{"a": NaN}',
            '{"a": Infinity}',
            '{"a": -Infinity}',
            "[" * 100000 + "]" * 100000,
        )
        for line in bad:
            with self.subTest(line=line[:20]), self.assertRaises(LogRedactError):
                redact_json_line(line)

    def test_non_string_line(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_json_line(b"{}")  # type: ignore[arg-type]

    def test_depth_limit_applies(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_json_line('{"a": {"b": 1}}', RedactionConfig(max_depth=1))


if __name__ == "__main__":
    unittest.main()
