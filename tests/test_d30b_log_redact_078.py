import dataclasses
import json
import unittest

from repo_ready.d30b_log_redact_078 import (
    DEFAULT_PLACEHOLDER,
    MAX_DEPTH_LIMIT,
    LogRedactError,
    RedactConfig,
    RedactionResult,
    redact_json_line,
    redact_record,
    redact_text,
)

R = DEFAULT_PLACEHOLDER
# Credential-shaped values are assembled from parts so no literal appears in source.
AWS_KEY = "AKIA" + "ABCD" * 4
GITHUB_TOKEN = "ghp" + "_" + "a1B2" * 9
STRIPE_KEY = "sk" + "_live_" + "x9Y8" * 5
SLACK_TOKEN = "xox" + "b-" + "1234-5678-abcd"


class TestRedactText(unittest.TestCase):
    def test_plain_text_unchanged(self) -> None:
        self.assertEqual(redact_text("user logged in"), ("user logged in", 0))

    def test_empty_text(self) -> None:
        self.assertEqual(redact_text(""), ("", 0))

    def test_bearer_token_keeps_scheme(self) -> None:
        self.assertEqual(
            redact_text("Authorization: Bearer abc.def-ghi_jkl=="),
            (f"Authorization: Bearer {R}", 1),
        )
        self.assertEqual(redact_text("bearer hunter2"), (f"bearer {R}", 1))

    def test_api_key_formats(self) -> None:
        for key in (AWS_KEY, GITHUB_TOKEN, STRIPE_KEY, SLACK_TOKEN):
            with self.subTest(key=key[:4]):
                self.assertEqual(redact_text(f"key {key} used"), (f"key {R} used", 1))

    def test_short_lookalikes_not_redacted(self) -> None:
        for text in ("AKIA1234", "sk_live_short", "ghp_abc", "kk_live_" + "a" * 20):
            with self.subTest(text=text):
                self.assertEqual(redact_text(text), (text, 0))

    def test_credential_assignment_keeps_name(self) -> None:
        self.assertEqual(
            redact_text("password=hunter2&user=bob"), (f"password={R}&user=bob", 1)
        )
        self.assertEqual(redact_text("API-KEY: hunter2, ok"), (f"API-KEY: {R}, ok", 1))

    def test_url_userinfo(self) -> None:
        self.assertEqual(
            redact_text("connect postgres://admin:hunter2@db:5432/app"),
            (f"connect postgres://{R}@db:5432/app", 1),
        )

    def test_email(self) -> None:
        self.assertEqual(
            redact_text("mail alice.smith+ops@mail.example.org now"), (f"mail {R} now", 1)
        )

    def test_multiple_matches_counted(self) -> None:
        text, count = redact_text("a@example.com b@example.com Bearer hunter2")
        self.assertEqual(text, f"{R} {R} Bearer {R}")
        self.assertEqual(count, 3)

    def test_custom_placeholder_inserted_literally(self) -> None:
        self.assertEqual(redact_text("bob@example.com", r"<\1>"), (r"<\1>", 1))

    def test_invalid_arguments(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_text(None)  # type: ignore[arg-type]
        with self.assertRaises(LogRedactError):
            redact_text("x", "")


class TestRedactRecord(unittest.TestCase):
    def test_happy_path(self) -> None:
        record = {
            "msg": "login by bob@example.com",
            "level": "info",
            "password": "hunter2",
            "headers": {"Authorization": "Bearer hunter2", "Accept": "*/*"},
            "attempts": 3,
        }
        result = redact_record(record)
        self.assertEqual(
            result.record,
            {
                "attempts": 3,
                "headers": {"Accept": "*/*", "Authorization": R},
                "level": "info",
                "msg": f"login by {R}",
                "password": R,
            },
        )
        self.assertEqual(
            result.redacted_paths, ("/headers/Authorization", "/msg", "/password")
        )
        self.assertEqual(result.count, 3)

    def test_input_not_mutated(self) -> None:
        record = {"token": "hunter2", "nested": {"x": ["a@example.com"]}}
        snapshot = json.loads(json.dumps(record))
        redact_record(record)
        self.assertEqual(record, snapshot)

    def test_empty_record(self) -> None:
        self.assertEqual(redact_record({}), RedactionResult({}, ()))

    def test_output_keys_sorted(self) -> None:
        result = redact_record({"b": 1, "a": {"z": 1, "y": 2}})
        self.assertEqual(list(result.record), ["a", "b"])
        self.assertEqual(list(result.record["a"]), ["y", "z"])  # type: ignore[arg-type]

    def test_sensitive_key_matching(self) -> None:
        record = {
            "DB-Password": "hunter2",
            "github_token": "x",
            "API_KEY": 12345,
            "tokens": "kept",
            "secretary": "kept",
            "session": {"refresh_token": None},
        }
        result = redact_record(record)
        self.assertEqual(result.record["DB-Password"], R)
        self.assertEqual(result.record["github_token"], R)
        self.assertEqual(result.record["API_KEY"], R)
        self.assertEqual(result.record["tokens"], "kept")
        self.assertEqual(result.record["secretary"], "kept")
        self.assertEqual(result.record["session"], {"refresh_token": R})

    def test_sensitive_key_replaces_container(self) -> None:
        result = redact_record({"credentials": {"user": "bob", "pass": "x"}})
        self.assertEqual(result.record, {"credentials": R})
        self.assertEqual(result.redacted_paths, ("/credentials",))

    def test_lists_and_pointer_escaping(self) -> None:
        record = {"a/b": ["ok", "c@example.com"], "m~n": [{"secret": 1}]}
        result = redact_record(record)
        self.assertEqual(result.record, {"a/b": ["ok", R], "m~n": [{"secret": R}]})
        self.assertEqual(result.redacted_paths, ("/a~1b/1", "/m~0n/0/secret"))

    def test_scalars_preserved(self) -> None:
        record = {"n": None, "t": True, "i": -1, "f": 0.5, "e": "", "l": []}
        self.assertEqual(redact_record(record).record, dict(sorted(record.items())))

    def test_custom_config(self) -> None:
        config = RedactConfig(placeholder="***", sensitive_keys=("user_id",))
        result = redact_record({"user_id": 7, "password": "hunter2"}, config)
        self.assertEqual(result.record, {"password": "hunter2", "user_id": "***"})

    def test_deterministic(self) -> None:
        a = {"z": "Bearer hunter2", "a": [{"token": 1}, "x@example.com"]}
        b = {"a": [{"token": 1}, "x@example.com"], "z": "Bearer hunter2"}
        self.assertEqual(redact_record(a), redact_record(b))
        self.assertEqual(redact_record(a).redacted_paths, ("/a/0/token", "/a/1", "/z"))

    def test_result_is_frozen(self) -> None:
        result = redact_record({})
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.redacted_paths = ()  # type: ignore[misc]

    def test_depth_boundary(self) -> None:
        config = RedactConfig(max_depth=3)
        redact_record({"a": {"b": {"c": 1}}}, config)
        redact_record({"a": [[1]]}, config)
        with self.assertRaises(LogRedactError):
            redact_record({"a": {"b": {"c": {}}}}, config)
        with self.assertRaises(LogRedactError):
            redact_record({"a": [[[1]]]}, config)

    def test_depth_checked_under_sensitive_key(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_record({"token": {"a": {}}}, RedactConfig(max_depth=2))

    def test_malformed_records(self) -> None:
        bad_records = [
            [],
            "text",
            None,
            {1: "x"},
            {"a": {2: "x"}},
            {"a": float("nan")},
            {"a": [float("inf")]},
            {"a": (1, 2)},
            {"a": {1, 2}},
            {"a": b"bytes"},
            {"password": object()},
            {"token": [float("-inf")]},
        ]
        for bad in bad_records:
            with self.subTest(bad=repr(bad)[:30]):
                with self.assertRaises(LogRedactError):
                    redact_record(bad)  # type: ignore[arg-type]

    def test_error_does_not_leak_value(self) -> None:
        with self.assertRaises(LogRedactError) as ctx:
            redact_record({"password": {"hunter2"}})
        self.assertNotIn("hunter2", str(ctx.exception))

    def test_invalid_config_type(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_record({}, {"placeholder": "x"})  # type: ignore[arg-type]


class TestRedactConfig(unittest.TestCase):
    def test_depth_limits(self) -> None:
        RedactConfig(max_depth=1)
        RedactConfig(max_depth=MAX_DEPTH_LIMIT)
        for bad in (0, -1, MAX_DEPTH_LIMIT + 1, True, 2.0, "3", None):
            with self.subTest(bad=bad):
                with self.assertRaises(LogRedactError):
                    RedactConfig(max_depth=bad)  # type: ignore[arg-type]

    def test_invalid_placeholder(self) -> None:
        for bad in ("", "a\nb", "tab\t", None, 1):
            with self.subTest(bad=bad):
                with self.assertRaises(LogRedactError):
                    RedactConfig(placeholder=bad)  # type: ignore[arg-type]

    def test_invalid_sensitive_keys(self) -> None:
        bad_values = [
            ["token"],
            ("Token",),
            ("",),
            ("api key",),
            ("token\n",),
            ("_token",),
            ("token_",),
            ("a__b",),
            ("token", "token"),
            (1,),
        ]
        for bad in bad_values:
            with self.subTest(bad=bad):
                with self.assertRaises(LogRedactError):
                    RedactConfig(sensitive_keys=bad)  # type: ignore[arg-type]

    def test_empty_sensitive_keys_allowed(self) -> None:
        result = redact_record({"password": "hunter2"}, RedactConfig(sensitive_keys=()))
        self.assertEqual(result.record, {"password": "hunter2"})


class TestRedactJsonLine(unittest.TestCase):
    def test_happy_path(self) -> None:
        line = '{"msg": "hi a@example.com", "token": "hunter2", "n": 1}'
        self.assertEqual(redact_json_line(line), f'{{"msg":"hi {R}","n":1,"token":"{R}"}}')

    def test_empty_object(self) -> None:
        self.assertEqual(redact_json_line("{}"), "{}")
        self.assertEqual(redact_json_line("  {}  "), "{}")

    def test_unicode_preserved(self) -> None:
        self.assertEqual(redact_json_line('{"msg": "caf\\u00e9"}'), '{"msg":"café"}')

    def test_deterministic_output(self) -> None:
        a = redact_json_line('{"b": 1, "a": "Bearer hunter2"}')
        b = redact_json_line('{"a": "Bearer hunter2", "b": 1}')
        self.assertEqual(a, b)

    def test_malformed_lines(self) -> None:
        bad_lines = [
            "",
            "   ",
            "{}\n",
            '{"a":\n1}',
            "{}\r",
            "not json",
            "{",
            "[]",
            '"text"',
            "1",
            "null",
            '{"a": NaN}',
            '{"a": Infinity}',
            '{"a": 1, "a": 2}',
            '{"a": {"b": 1, "b": 2}}',
            "{} {}",
        ]
        for bad in bad_lines:
            with self.subTest(bad=bad):
                with self.assertRaises(LogRedactError):
                    redact_json_line(bad)

    def test_excessive_nesting_rejected(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_json_line('{"a":' + "[" * 100_000 + "]" * 100_000 + "}")

    def test_non_string_line(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_json_line(b"{}")  # type: ignore[arg-type]

    def test_error_does_not_leak_line(self) -> None:
        with self.assertRaises(LogRedactError) as ctx:
            redact_json_line('{"password": hunter2}')
        self.assertNotIn("hunter2", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
