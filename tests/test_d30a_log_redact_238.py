import copy
import dataclasses
import json
import unittest

from repo_ready.d30a_log_redact_238 import (
    DEFAULT_PLACEHOLDER,
    MAX_DEPTH_LIMIT,
    PATTERN_NAMES,
    LogRedactError,
    RedactionPolicy,
    RedactionResult,
    redact_json_line,
    redact_record,
    redact_text,
)

R = DEFAULT_PLACEHOLDER
# Credential-shaped values are assembled from parts so no full literal exists in source.
AWS_KEY = "AKIA" + "ABCD" * 4
GITHUB_TOKEN = "ghp_" + "a1B2" * 9
SK_KEY = "sk-" + "x9Y8" * 6
JWT = "eyJ" + "hbGciOi" + "." + "eyJzdWIi" + "." + "c2lnbmF0dXJl"


class TestRedactText(unittest.TestCase):
    def test_bearer_token(self) -> None:
        self.assertEqual(redact_text("Authorization: Bearer abc.def-123=="), f"Authorization: Bearer {R}")
        self.assertEqual(redact_text("bearer hunter2 done"), f"bearer {R} done")

    def test_key_value_credentials(self) -> None:
        self.assertEqual(redact_text("login password=hunter2 ok"), f"login password={R} ok")
        self.assertEqual(redact_text("api_key: hunter2, user=bob"), f"api_key: {R}, user=bob")
        self.assertEqual(redact_text("API-KEY=hunter2&x=1"), f"API-KEY={R}&x=1")
        self.assertEqual(redact_text("secret='hunter2'"), f"secret='{R}'")

    def test_url_credentials(self) -> None:
        self.assertEqual(
            redact_text("dsn postgres://admin:hunter2@db.internal:5432/app"),
            f"dsn postgres://{R}@db.internal:5432/app",
        )

    def test_known_key_formats(self) -> None:
        for secret in (AWS_KEY, GITHUB_TOKEN, SK_KEY, JWT):
            with self.subTest(secret=secret[:4]):
                self.assertEqual(redact_text(f"key {secret} end"), f"key {R} end")

    def test_email(self) -> None:
        self.assertEqual(redact_text("from alice.b+tag@example.co.uk."), f"from {R}.")

    def test_clean_text_unchanged(self) -> None:
        for text in ("", "user logged in", "bearer", "AKIA123", "a@b", "password"):
            with self.subTest(text=text):
                self.assertEqual(redact_text(text), text)

    def test_idempotent(self) -> None:
        text = f"Bearer xyz password=hunter2 {AWS_KEY} bob@example.com"
        once = redact_text(text)
        self.assertEqual(redact_text(once), once)

    def test_custom_placeholder_is_literal(self) -> None:
        policy = RedactionPolicy(placeholder=r"<\1 gone>")
        self.assertEqual(redact_text("token=hunter2", policy), r"token=<\1 gone>")

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_text(b"token=hunter2")  # type: ignore[arg-type]

    def test_pattern_names(self) -> None:
        self.assertIn("bearer", PATTERN_NAMES)
        self.assertIn("email", PATTERN_NAMES)
        self.assertEqual(len(PATTERN_NAMES), len(set(PATTERN_NAMES)))


class TestRedactRecord(unittest.TestCase):
    def test_happy_path(self) -> None:
        record = {
            "msg": "auth with Bearer abc123",
            "level": "info",
            "user": {"email": "bob@example.com", "Password": "hunter2", "id": 7},
            "headers": [{"Api-Key": "hunter2", "X-Trace": "t1"}, "ok"],
            "count": 3,
            "ok": True,
            "ratio": 0.5,
            "none": None,
        }
        result = redact_record(record)
        self.assertEqual(
            result.record,
            {
                "count": 3,
                "headers": [{"Api-Key": R, "X-Trace": "t1"}, "ok"],
                "level": "info",
                "msg": f"auth with Bearer {R}",
                "none": None,
                "ok": True,
                "ratio": 0.5,
                "user": {"Password": R, "email": R, "id": 7},
            },
        )
        self.assertEqual(result.redacted_paths, ("/headers/0/Api-Key", "/msg", "/user/Password", "/user/email"))
        self.assertTrue(result.changed)

    def test_sensitive_key_variants_and_nested_values(self) -> None:
        record = {"API-KEY": "x", "Set-Cookie": ["a", "b"], "credentials": {"user": "u"}, "token": 5}
        result = redact_record(record)
        self.assertEqual(result.record, {"API-KEY": R, "Set-Cookie": R, "credentials": R, "token": R})

    def test_empty_record(self) -> None:
        result = redact_record({})
        self.assertEqual(result, RedactionResult({}, ()))
        self.assertFalse(result.changed)

    def test_input_not_mutated_and_keys_sorted(self) -> None:
        record = {"z": "token=hunter2", "a": {"password": "hunter2"}}
        before = copy.deepcopy(record)
        result = redact_record(record)
        self.assertEqual(record, before)
        self.assertEqual(list(result.record), ["a", "z"])

    def test_pointer_escaping_and_list_indices(self) -> None:
        record = {"a/b": "bob@example.com", "m~n": ["x", "token=hunter2"]}
        self.assertEqual(redact_record(record).redacted_paths, ("/a~1b", "/m~0n/1"))

    def test_deterministic(self) -> None:
        a = {"b": "bob@example.com", "a": "Bearer q"}
        b = {"a": "Bearer q", "b": "bob@example.com"}
        self.assertEqual(redact_record(a), redact_record(b))

    def test_custom_policy(self) -> None:
        policy = RedactionPolicy(sensitive_keys=("session_id",), placeholder="***")
        result = redact_record({"Session-Id": "abc", "password": "hunter2"}, policy)
        self.assertEqual(result.record, {"Session-Id": "***", "password": "hunter2"})

    def test_max_depth_boundary(self) -> None:
        policy = RedactionPolicy(max_depth=2)
        self.assertEqual(redact_record({"a": {"b": 1}}, policy).record, {"a": {"b": 1}})
        with self.assertRaises(LogRedactError):
            redact_record({"a": {"b": [1]}}, policy)
        with self.assertRaises(LogRedactError):
            redact_record({"a": [[1]]}, policy)

    def test_result_is_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            redact_record({}).record = {}  # type: ignore[misc]


class TestRedactRecordErrors(unittest.TestCase):
    def test_non_dict_record(self) -> None:
        for bad in (None, [], "{}", 1, (("a", 1),)):
            with self.subTest(bad=bad), self.assertRaises(LogRedactError):
                redact_record(bad)  # type: ignore[arg-type]

    def test_malformed_values(self) -> None:
        for bad in (
            {1: "x"},
            {"a": {2: "x"}},
            {"a": ("t",)},
            {"a": {"x"}},
            {"a": b"bytes"},
            {"a": float("nan")},
            {"a": [float("inf")]},
            {"a": object()},
        ):
            with self.subTest(bad=bad), self.assertRaises(LogRedactError):
                redact_record(bad)

    def test_malformed_value_under_sensitive_key_still_rejected(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_record({"password": float("nan")})

    def test_error_does_not_leak_value(self) -> None:
        with self.assertRaises(LogRedactError) as ctx:
            redact_record({"a": [b"hunter2"]})
        self.assertNotIn("hunter2", str(ctx.exception))
        self.assertIn("/a/0", str(ctx.exception))
        self.assertIsInstance(ctx.exception, ValueError)


class TestPolicyValidation(unittest.TestCase):
    def test_defaults(self) -> None:
        policy = RedactionPolicy()
        self.assertTrue(policy.is_sensitive("AUTHORIZATION"))
        self.assertTrue(policy.is_sensitive("refresh-token"))
        self.assertFalse(policy.is_sensitive("user"))

    def test_empty_sensitive_keys_allowed(self) -> None:
        self.assertEqual(redact_record({"password": "x"}, RedactionPolicy(sensitive_keys=())).record, {"password": "x"})

    def test_invalid_sensitive_keys(self) -> None:
        for bad in (["password"], ("",), (" token",), ("token\n",), ("a b",), ("a.b",), (1,), "token"):
            with self.subTest(bad=bad), self.assertRaises(LogRedactError):
                RedactionPolicy(sensitive_keys=bad)  # type: ignore[arg-type]

    def test_invalid_placeholder(self) -> None:
        for bad in ("", "x\n", "\t", None, 1):
            with self.subTest(bad=bad), self.assertRaises(LogRedactError):
                RedactionPolicy(placeholder=bad)  # type: ignore[arg-type]

    def test_max_depth_bounds(self) -> None:
        self.assertEqual(RedactionPolicy(max_depth=1).max_depth, 1)
        self.assertEqual(RedactionPolicy(max_depth=MAX_DEPTH_LIMIT).max_depth, MAX_DEPTH_LIMIT)
        for bad in (0, -1, MAX_DEPTH_LIMIT + 1, True, 2.0, "3", None):
            with self.subTest(bad=bad), self.assertRaises(LogRedactError):
                RedactionPolicy(max_depth=bad)  # type: ignore[arg-type]

    def test_invalid_policy_argument(self) -> None:
        for bad in ({}, {"placeholder": "x"}, 0, "policy"):
            with self.subTest(bad=bad):
                with self.assertRaises(LogRedactError):
                    redact_text("token=x", bad)  # type: ignore[arg-type]
                with self.assertRaises(LogRedactError):
                    redact_record({}, bad)  # type: ignore[arg-type]
                with self.assertRaises(LogRedactError):
                    redact_json_line("{}", bad)  # type: ignore[arg-type]


class TestRedactJsonLine(unittest.TestCase):
    def test_canonical_output(self) -> None:
        line = '{"msg": "login bob@example.com", "token": "hunter2", "n": 1, "u": "\\u00e9"}'
        self.assertEqual(redact_json_line(line), f'{{"msg":"login {R}","n":1,"token":"{R}","u":"é"}}')

    def test_surrounding_spaces_allowed(self) -> None:
        self.assertEqual(redact_json_line('  {"a": 1}  '), '{"a":1}')

    def test_round_trip_is_stable(self) -> None:
        out = redact_json_line('{"b": [1, {"password": "x"}], "a": "Bearer y"}')
        self.assertEqual(redact_json_line(out), out)
        self.assertEqual(json.loads(out), {"a": f"Bearer {R}", "b": [1, {"password": R}]})

    def test_invalid_lines(self) -> None:
        for bad in (
            "",
            "   ",
            '{"a": 1}\n',
            '{"a":\n1}',
            '{"a": 1}\r',
            "{",
            "[1, 2]",
            '"text"',
            "null",
            '{"a": 1} {"b": 2}',
            '{"a": 1, "a": 2}',
            '{"a": NaN}',
            '{"a": -Infinity}',
            "{'a': 1}",
        ):
            with self.subTest(bad=bad), self.assertRaises(LogRedactError):
                redact_json_line(bad)

    def test_rejects_non_string_and_deep_nesting(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_json_line(b'{"a": 1}')  # type: ignore[arg-type]
        with self.assertRaises(LogRedactError):
            redact_json_line('{"a":' + "[" * 100 + "]" * 100 + "}")

    def test_invalid_json_error_hides_content(self) -> None:
        with self.assertRaises(LogRedactError) as ctx:
            redact_json_line('{"password": hunter2}')
        self.assertNotIn("hunter2", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
