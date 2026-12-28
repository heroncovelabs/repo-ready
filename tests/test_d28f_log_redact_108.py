import copy
import json
import unittest

from repo_ready.d28f_log_redact_108 import (
    DEFAULT_PLACEHOLDER,
    LogRedactError,
    RedactionConfig,
    RedactionResult,
    redact_json_line,
    redact_record,
    redact_records,
    redact_text,
)

R = DEFAULT_PLACEHOLDER
# Credential-shaped values are assembled from parts so no full literal exists in source.
AWS_KEY = "AKIA" + "ABCD" * 4
STRIPE_KEY = "sk_" + "live_" + "a1B2" * 6
GITHUB_TOKEN = "ghp_" + "x9Y8" * 9
BEARER_VALUE = "abc" + ".def-" + "ghi~jkl=="


class TestRedactText(unittest.TestCase):
    def test_bearer_token(self) -> None:
        self.assertEqual(redact_text("auth Bearer " + BEARER_VALUE + " ok"), f"auth Bearer {R} ok")
        self.assertEqual(redact_text("bearer\t" + BEARER_VALUE), f"bearer {R}")

    def test_api_keys(self) -> None:
        for key in (AWS_KEY, STRIPE_KEY, GITHUB_TOKEN):
            with self.subTest(key=key[:4]):
                self.assertEqual(redact_text(f"key {key} used"), f"key {R} used")

    def test_email(self) -> None:
        self.assertEqual(redact_text("from alice.b+tag@mail.example.org."), f"from {R}.")

    def test_credential_assignments_keep_key_name(self) -> None:
        self.assertEqual(
            redact_text("user=bob password=hunter2&api-key: s3cr3t; token = t0k"),
            f"user=bob password={R}&api-key: {R}; token = {R}",
        )

    def test_url_credentials(self) -> None:
        self.assertEqual(
            redact_text("connect postgres://admin:hunter2@db.example.com/app"),
            f"connect postgres://{R}@db.example.com/app",
        )

    def test_clean_and_empty_text_unchanged(self) -> None:
        for text in ("", "plain message", "bearer", "AKIA123", "user@localhost"):
            with self.subTest(text=text):
                self.assertEqual(redact_text(text), text)

    def test_custom_placeholder_with_backslash(self) -> None:
        self.assertEqual(redact_text("a@b.io", placeholder="\\1***"), "\\1***")

    def test_rejects_invalid_arguments(self) -> None:
        for args in ((None,), (b"x",), ("x", ""), ("x", "  "), ("x", 3)):
            with self.subTest(args=args), self.assertRaises(LogRedactError):
                redact_text(*args)


class TestRedactRecord(unittest.TestCase):
    def test_happy_path(self) -> None:
        record = {
            "msg": "login by carol@example.com",
            "level": "info",
            "Authorization": "Bearer " + BEARER_VALUE,
            "ctx": {"password": {"nested": [1, 2]}, "retries": 3, "ok": True, "latency": 1.5, "x": None},
            "tags": ["safe", "key " + AWS_KEY],
        }
        result = redact_record(record)
        self.assertIsInstance(result, RedactionResult)
        self.assertEqual(
            result.record,
            {
                "Authorization": R,
                "ctx": {"latency": 1.5, "ok": True, "password": R, "retries": 3, "x": None},
                "level": "info",
                "msg": f"login by {R}",
                "tags": ["safe", f"key {R}"],
            },
        )
        self.assertEqual(result.redacted_paths, ("/Authorization", "/ctx/password", "/msg", "/tags/1"))
        self.assertEqual(result.count, 4)

    def test_input_not_mutated_and_output_deterministic(self) -> None:
        record = {"b": "x@y.com", "a": {"token": "t"}}
        snapshot = copy.deepcopy(record)
        first = redact_record(record)
        reordered = redact_record({"a": {"token": "t"}, "b": "x@y.com"})
        self.assertEqual(record, snapshot)
        self.assertEqual(list(first.record), ["a", "b"])
        self.assertEqual(first, reordered)
        self.assertEqual(first.to_json(), reordered.to_json())
        self.assertEqual(first.to_json(), json.dumps({"a": {"token": R}, "b": R}, separators=(",", ":")))

    def test_sensitive_key_matching_is_normalized(self) -> None:
        result = redact_record({"API-Key": 1, " Client_Secret ": "s", "keyring": "k"})
        self.assertEqual(result.record, {" Client_Secret ": R, "API-Key": R, "keyring": "k"})

    def test_empty_record(self) -> None:
        result = redact_record({})
        self.assertEqual((result.record, result.redacted_paths, result.count), ({}, (), 0))
        self.assertEqual(result.to_json(), "{}")

    def test_pointer_escaping(self) -> None:
        result = redact_record({"a/b": {"c~d": "e@f.io"}})
        self.assertEqual(result.redacted_paths, ("/a~1b/c~0d",))

    def test_custom_config(self) -> None:
        config = RedactionConfig(placeholder="***", sensitive_keys=frozenset({"User-Id"}))
        result = redact_record({"user_id": 7, "password": "pw", "note": "a@b.io"}, config)
        self.assertEqual(result.record, {"note": "***", "password": "pw", "user_id": "***"})

    def test_max_depth_boundary(self) -> None:
        config = RedactionConfig(max_depth=3)
        self.assertEqual(redact_record({"a": {"b": [1]}}, config).record, {"a": {"b": [1]}})
        for record in ({"a": {"b": [[1]]}}, {"a": {"b": {"c": {}}}}, {"token": {"b": [[1]]}}):
            with self.subTest(record=record), self.assertRaises(LogRedactError):
                redact_record(record, config)
        self.assertEqual(redact_record({}, RedactionConfig(max_depth=1)).record, {})
        with self.assertRaises(LogRedactError):
            redact_record({"a": []}, RedactionConfig(max_depth=1))

    def test_rejects_malformed_records(self) -> None:
        bad = [
            None,
            [],
            "{}",
            {1: "x"},
            {"a": {2: "x"}},
            {"a": float("nan")},
            {"a": [float("inf")]},
            {"a": (1, 2)},
            {"a": {1, 2}},
            {"a": b"bytes"},
            {"password": object()},
            {"token": {"k": float("-inf")}},
            {"secret": {3: "x"}},
        ]
        for record in bad:
            with self.subTest(record=record), self.assertRaises(LogRedactError):
                redact_record(record)

    def test_rejects_bad_config_argument(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_record({}, config={"placeholder": "x"})


class TestRedactionConfig(unittest.TestCase):
    def test_defaults(self) -> None:
        config = RedactionConfig()
        self.assertEqual(config.placeholder, R)
        self.assertTrue(config.is_sensitive("PASSWORD"))
        self.assertFalse(config.is_sensitive("message"))

    def test_rejects_invalid_values(self) -> None:
        bad = [
            {"placeholder": ""},
            {"placeholder": " "},
            {"placeholder": "a\nb"},
            {"placeholder": None},
            {"sensitive_keys": {"password"}},
            {"sensitive_keys": frozenset({""})},
            {"sensitive_keys": frozenset({1})},
            {"max_depth": 0},
            {"max_depth": -1},
            {"max_depth": True},
            {"max_depth": 2.0},
        ]
        for kwargs in bad:
            with self.subTest(kwargs=kwargs), self.assertRaises(LogRedactError):
                RedactionConfig(**kwargs)


class TestRedactRecords(unittest.TestCase):
    def test_preserves_order(self) -> None:
        results = redact_records([{"m": "a@b.io"}, {"m": "clean"}])
        self.assertEqual([r.record for r in results], [{"m": R}, {"m": "clean"}])
        self.assertEqual(redact_records(iter([{}])), (RedactionResult(record={}),))

    def test_empty_input(self) -> None:
        self.assertEqual(redact_records([]), ())

    def test_error_names_index(self) -> None:
        with self.assertRaisesRegex(LogRedactError, r"^record 1: "):
            redact_records([{}, {"a": float("nan")}])

    def test_rejects_non_iterables(self) -> None:
        for records in (None, 5, "abc", {"a": 1}):
            with self.subTest(records=records), self.assertRaises(LogRedactError):
                redact_records(records)


class TestRedactJsonLine(unittest.TestCase):
    def test_happy_path(self) -> None:
        line = json.dumps({"z": 1, "msg": "Bearer " + BEARER_VALUE, "pwd": "x"})
        self.assertEqual(redact_json_line(line), f'{{"msg":"Bearer {R}","pwd":"x","z":1}}')

    def test_unicode_preserved(self) -> None:
        self.assertEqual(redact_json_line('{"m": "caf\\u00e9"}'), '{"m":"café"}')

    def test_rejects_malformed_lines(self) -> None:
        bad = [None, 1, "", "   \n", "{not json", "[]", '"x"', "null", '{"a": NaN}', '{"a": Infinity}', "[" * 100000]
        for line in bad:
            with self.subTest(line=str(line)[:20]), self.assertRaises(LogRedactError):
                redact_json_line(line)


if __name__ == "__main__":
    unittest.main()
