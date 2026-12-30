import dataclasses
import json
import unittest

from repo_ready.d30a_log_redact_138 import (
    DEFAULT_SENSITIVE_KEYS,
    REDACTED,
    LogRedactError,
    Redaction,
    RedactionConfig,
    RedactionResult,
    redact_json_line,
    redact_record,
)

# Credential-shaped values are assembled from parts so no full literal appears in source.
AWS_KEY = "AKIA" + "ABCD" * 4
GITHUB_TOKEN = "ghp_" + "a1B2" * 9
JWT = "eyJ" + "hbGciOi" + "." + "eyJ" + "zdWIiOi" + "." + "c2lnbmF0dXJl"
BEARER = "abc123" + "def456"


class TestKeyRedaction(unittest.TestCase):
    def test_sensitive_keys_replace_whole_value(self) -> None:
        record = {
            "msg": "login",
            "password": "hunter2",
            "Access-Token": {"nested": ["a", 1]},
            "client_secret": 42,
            "API_KEY": None,
        }
        result = redact_record(record)
        self.assertEqual(
            result.record,
            {"msg": "login", "password": REDACTED, "Access-Token": REDACTED, "client_secret": REDACTED, "API_KEY": REDACTED},
        )
        self.assertEqual(
            [(r.path, r.rule) for r in result.redactions],
            [("/API_KEY", "sensitive-key"), ("/Access-Token", "sensitive-key"), ("/client_secret", "sensitive-key"), ("/password", "sensitive-key")],
        )

    def test_nested_and_list_paths_use_json_pointer(self) -> None:
        record = {"req": {"headers": [{"authorization": "x"}]}, "a/b~c": {"token": "y"}}
        result = redact_record(record)
        self.assertEqual(result.record["req"]["headers"][0]["authorization"], REDACTED)
        self.assertEqual(
            [r.path for r in result.redactions],
            ["/a~1b~0c/token", "/req/headers/0/authorization"],
        )

    def test_custom_sensitive_keys_and_placeholder(self) -> None:
        config = RedactionConfig(sensitive_keys=("ssn",), placeholder="***")
        result = redact_record({"user_ssn": "123", "password": "hunter2"}, config)
        self.assertEqual(result.record, {"user_ssn": "***", "password": "hunter2"})

    def test_empty_sensitive_keys_disables_key_rule(self) -> None:
        result = redact_record({"password": "hunter2"}, RedactionConfig(sensitive_keys=()))
        self.assertEqual(result.record, {"password": "hunter2"})
        self.assertEqual(result.redactions, ())

    def test_keys_are_not_rewritten(self) -> None:
        result = redact_record({"alice@example.com": "ok"})
        self.assertEqual(result.record, {"alice@example.com": "ok"})


class TestStringRedaction(unittest.TestCase):
    def redact(self, text: str) -> tuple[str, list[tuple[str, int]]]:
        result = redact_record({"msg": text})
        return result.record["msg"], [(r.rule, r.count) for r in result.redactions]

    def test_bearer_token(self) -> None:
        self.assertEqual(
            self.redact(f"Authorization: Bearer {BEARER}"),
            (f"Authorization: Bearer {REDACTED}", [("bearer-token", 1)]),
        )

    def test_bearer_is_case_insensitive_and_short_words_are_kept(self) -> None:
        self.assertEqual(self.redact(f"bearer {BEARER}")[0], f"bearer {REDACTED}")
        self.assertEqual(self.redact("bearer of news"), ("bearer of news", []))

    def test_api_key_shapes(self) -> None:
        self.assertEqual(self.redact(f"key {AWS_KEY} used"), (f"key {REDACTED} used", [("aws-access-key", 1)]))
        self.assertEqual(self.redact(f"push {GITHUB_TOKEN}"), (f"push {REDACTED}", [("github-token", 1)]))
        self.assertEqual(self.redact(f"jwt {JWT}"), (f"jwt {REDACTED}", [("jwt", 1)]))

    def test_credential_assignments(self) -> None:
        self.assertEqual(
            self.redact("GET /x?access_token=hunter2&page=2"),
            (f"GET /x?access_token={REDACTED}&page=2", [("credential-assignment", 1)]),
        )
        self.assertEqual(self.redact("password: 'hunter2'")[0], f"password: '{REDACTED}'")
        self.assertEqual(self.redact('apiKey="hunter2", user=bob')[0], f'apiKey="{REDACTED}", user=bob')

    def test_url_credentials(self) -> None:
        self.assertEqual(
            self.redact("dsn postgres://app:hunter2@db.internal:5432/x"),
            (f"dsn postgres://app:{REDACTED}@db.internal:5432/x", [("url-credentials", 1)]),
        )

    def test_emails_are_counted(self) -> None:
        self.assertEqual(
            self.redact("from alice@example.com to bob.smith+tag@mail.example.org"),
            (f"from {REDACTED} to {REDACTED}", [("email", 2)]),
        )

    def test_non_email_at_signs_are_kept(self) -> None:
        self.assertEqual(self.redact("ping @channel at 5@6"), ("ping @channel at 5@6", []))

    def test_multiple_rules_sorted_by_rule(self) -> None:
        text, rules = self.redact(f"alice@example.com Bearer {BEARER} {AWS_KEY}")
        self.assertEqual(text, f"{REDACTED} Bearer {REDACTED} {REDACTED}")
        self.assertEqual(rules, [("aws-access-key", 1), ("bearer-token", 1), ("email", 1)])

    def test_already_redacted_text_is_stable(self) -> None:
        once = redact_record({"msg": f"token={REDACTED} Bearer {REDACTED}"})
        self.assertEqual(once.record["msg"], f"token={REDACTED} Bearer {REDACTED}")
        self.assertEqual(once.redactions, ())

    def test_redaction_is_idempotent(self) -> None:
        first = redact_record({"msg": f"user alice@example.com Bearer {BEARER} token=hunter2"})
        second = redact_record(first.record)
        self.assertEqual(second.record, first.record)
        self.assertEqual(second.redactions, ())

    def test_strings_inside_lists(self) -> None:
        result = redact_record({"to": ["alice@example.com", "plain", 3]})
        self.assertEqual(result.record, {"to": [REDACTED, "plain", 3]})
        self.assertEqual(result.redactions, (Redaction("/to/0", "email", 1),))


class TestResultShape(unittest.TestCase):
    def test_empty_record(self) -> None:
        self.assertEqual(redact_record({}), RedactionResult({}, ()))

    def test_clean_record_is_unchanged_copy(self) -> None:
        record = {"level": "info", "n": 1, "ok": True, "ratio": 0.5, "none": None, "tags": []}
        result = redact_record(record)
        self.assertEqual(result.record, record)
        self.assertIsNot(result.record, record)
        self.assertEqual(result.redactions, ())

    def test_input_is_not_mutated(self) -> None:
        record = {"password": "hunter2", "inner": {"msg": "alice@example.com"}}
        snapshot = json.loads(json.dumps(record))
        redact_record(record)
        self.assertEqual(record, snapshot)

    def test_redactions_independent_of_key_order(self) -> None:
        a = redact_record({"b": "x@example.com", "token": "1", "a": "y@example.com"})
        b = redact_record({"a": "y@example.com", "token": "1", "b": "x@example.com"})
        self.assertEqual(a.redactions, b.redactions)
        self.assertEqual([r.path for r in a.redactions], ["/a", "/b", "/token"])

    def test_dataclasses_are_frozen(self) -> None:
        result = redact_record({})
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.redactions = ()  # type: ignore[misc]
        with self.assertRaises(dataclasses.FrozenInstanceError):
            RedactionConfig().placeholder = "x"  # type: ignore[misc]

    def test_defaults(self) -> None:
        config = RedactionConfig()
        self.assertEqual(config.sensitive_keys, DEFAULT_SENSITIVE_KEYS)
        self.assertEqual(config.placeholder, REDACTED)


class TestDepth(unittest.TestCase):
    def test_max_depth_boundaries(self) -> None:
        flat = RedactionConfig(max_depth=1)
        self.assertEqual(redact_record({"a": 1}, flat).record, {"a": 1})
        with self.assertRaises(LogRedactError):
            redact_record({"a": {}}, flat)
        with self.assertRaises(LogRedactError):
            redact_record({"a": []}, flat)
        self.assertEqual(redact_record({"a": [{}]}, RedactionConfig(max_depth=3)).record, {"a": [{}]})
        with self.assertRaises(LogRedactError):
            redact_record({"a": [{"b": []}]}, RedactionConfig(max_depth=3))

    def test_depth_checked_under_sensitive_key(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_record({"token": {"a": {}}}, RedactionConfig(max_depth=2))


class TestInvalidRecords(unittest.TestCase):
    def test_record_must_be_mapping(self) -> None:
        for bad in (None, [], "{}", 1):
            with self.subTest(bad=bad), self.assertRaises(LogRedactError):
                redact_record(bad)  # type: ignore[arg-type]

    def test_non_string_keys(self) -> None:
        with self.assertRaisesRegex(LogRedactError, "keys must be strings at /"):
            redact_record({1: "x"})  # type: ignore[dict-item]
        with self.assertRaisesRegex(LogRedactError, "at /a"):
            redact_record({"a": {None: "x"}})

    def test_unsupported_values(self) -> None:
        for bad in ((1, 2), {1, 2}, b"x", object(), float("nan"), float("inf"), -float("inf")):
            with self.subTest(bad=bad), self.assertRaises(LogRedactError):
                redact_record({"v": [bad]})

    def test_malformed_values_under_sensitive_key_are_rejected(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_record({"password": b"hunter2"})
        with self.assertRaises(LogRedactError):
            redact_record({"token": [float("nan")]})

    def test_error_does_not_leak_value(self) -> None:
        with self.assertRaises(LogRedactError) as ctx:
            redact_record({"msg": b"hunter2"})
        self.assertNotIn("hunter2", str(ctx.exception))
        self.assertIn("/msg", str(ctx.exception))

    def test_config_must_be_config(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_record({}, {"placeholder": "x"})  # type: ignore[arg-type]


class TestInvalidConfig(unittest.TestCase):
    def test_sensitive_keys(self) -> None:
        for bad in (["token"], "token", ("",), ("Token",), ("api_key",), ("tok en",), (1,), ("token", "token"), ("token\n",)):
            with self.subTest(bad=bad), self.assertRaises(LogRedactError):
                RedactionConfig(sensitive_keys=bad)  # type: ignore[arg-type]

    def test_placeholder(self) -> None:
        for bad in ("", "x\n", "\t", None, 1):
            with self.subTest(bad=bad), self.assertRaises(LogRedactError):
                RedactionConfig(placeholder=bad)  # type: ignore[arg-type]

    def test_max_depth(self) -> None:
        for bad in (0, -1, 1001, True, 1.0, "3", None):
            with self.subTest(bad=bad), self.assertRaises(LogRedactError):
                RedactionConfig(max_depth=bad)  # type: ignore[arg-type]
        self.assertEqual(RedactionConfig(max_depth=1000).max_depth, 1000)
        self.assertEqual(RedactionConfig(max_depth=1).max_depth, 1)


class TestJsonLine(unittest.TestCase):
    def test_canonical_output(self) -> None:
        line = json.dumps({"z": "alice@example.com", "a": {"password": "hunter2"}, "msg": "é"})
        self.assertEqual(
            redact_json_line(line),
            '{"a":{"password":"[REDACTED]"},"msg":"é","z":"[REDACTED]"}',
        )

    def test_deterministic_regardless_of_key_order(self) -> None:
        self.assertEqual(redact_json_line('{"b":1,"a":2}'), redact_json_line('{"a":2,"b":1}'))

    def test_empty_object_and_surrounding_spaces(self) -> None:
        self.assertEqual(redact_json_line("{}"), "{}")
        self.assertEqual(redact_json_line('  {"a": 1}  '), '{"a":1}')

    def test_escaped_newline_inside_string_is_allowed(self) -> None:
        self.assertEqual(redact_json_line('{"msg":"a\\nb"}'), '{"msg":"a\\nb"}')

    def test_invalid_lines(self) -> None:
        bad_lines = (
            "",
            "   ",
            '{"a":1}\n',
            '{"a":1}\r',
            '{"a":\n1}',
            "{",
            "not json",
            "[]",
            '"text"',
            "null",
            "1",
            '{"a":1}{"b":2}',
            '{"a":1,"a":2}',
            '{"a":{"b":1,"b":1}}',
            '{"a":NaN}',
            '{"a":Infinity}',
            '{"a":-Infinity}',
            '{"a":1,}',
        )
        for line in bad_lines:
            with self.subTest(line=line), self.assertRaises(LogRedactError):
                redact_json_line(line)

    def test_line_must_be_string(self) -> None:
        for bad in (None, b"{}", {}):
            with self.subTest(bad=bad), self.assertRaises(LogRedactError):
                redact_json_line(bad)  # type: ignore[arg-type]

    def test_deep_nesting_is_rejected(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_json_line('{"a":' * 40 + "1" + "}" * 40)
        with self.assertRaises(LogRedactError):
            redact_json_line("[" * 100000 + "]" * 100000)

    def test_error_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            redact_json_line("{")


if __name__ == "__main__":
    unittest.main()
