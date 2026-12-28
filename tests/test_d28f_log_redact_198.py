import copy
import dataclasses
import json
import unittest

from repo_ready.d28f_log_redact_198 import (
    REDACTED,
    LogRedactError,
    RedactionFinding,
    RedactionResult,
    is_secret_key,
    redact_json_line,
    redact_record,
)

# Credential-shaped values are assembled from parts so no full literal appears in source.
AWS_KEY = "AKIA" + "ABCD" * 4
GITHUB_TOKEN = "ghp" + "_" + "a1B2" * 9
OPENAI_KEY = "sk" + "-" + "x9Y8" * 6
BEARER = "eyJ" + "hbGciOi" + ".payload" + ".sig-_~+/=="


def rules(result: RedactionResult) -> list[tuple[str, str, int]]:
    return [(f.pointer, f.rule, f.count) for f in result.findings]


class TestSecretKeys(unittest.TestCase):
    def test_secret_key_names(self) -> None:
        for key in ("password", "API_KEY", "apiKey", "Authorization", "x-auth-token", "session_id", "Set-Cookie"):
            self.assertTrue(is_secret_key(key), key)
        for key in ("user", "message", "level", "path", "passage"):
            self.assertFalse(is_secret_key(key), key)

    def test_secret_key_values_replaced(self) -> None:
        record = {"user": "bob", "password": "hunter2", "headers": {"Authorization": "Basic abc"}, "pin_token": 1234}
        result = redact_record(record)
        self.assertEqual(
            result.record,
            {"headers": {"Authorization": REDACTED}, "password": REDACTED, "pin_token": REDACTED, "user": "bob"},
        )
        self.assertEqual(
            rules(result),
            [("/headers/Authorization", "secret-key", 1), ("/password", "secret-key", 1), ("/pin_token", "secret-key", 1)],
        )
        self.assertTrue(result.redacted)

    def test_secret_key_container_replaced_wholesale(self) -> None:
        result = redact_record({"credentials": {"user": "bob", "pass": "hunter2"}})
        self.assertEqual(result.record, {"credentials": REDACTED})
        self.assertEqual(rules(result), [("/credentials", "secret-key", 1)])

    def test_null_and_empty_secret_values_kept(self) -> None:
        result = redact_record({"token": None, "secret": ""})
        self.assertEqual(result.record, {"secret": "", "token": None})
        self.assertFalse(result.redacted)


class TestTextRules(unittest.TestCase):
    def redact_message(self, message: str) -> tuple[str, list[tuple[str, str, int]]]:
        result = redact_record({"msg": message})
        return str(result.record["msg"]), rules(result)

    def test_bearer_token(self) -> None:
        text, found = self.redact_message(f"header Authorization: Bearer {BEARER} sent")
        self.assertEqual(text, f"header Authorization: Bearer {REDACTED} sent")
        self.assertEqual(found, [("/msg", "bearer-token", 1)])

    def test_bearer_case_insensitive(self) -> None:
        text, _ = self.redact_message("bearer abc123")
        self.assertEqual(text, f"bearer {REDACTED}")

    def test_api_keys(self) -> None:
        text, found = self.redact_message(f"keys {AWS_KEY} {GITHUB_TOKEN} {OPENAI_KEY}")
        self.assertEqual(text, f"keys {REDACTED} {REDACTED} {REDACTED}")
        self.assertEqual(found, [("/msg", "api-key", 3)])

    def test_api_key_boundaries(self) -> None:
        too_short = "AKIA" + "ABCD" * 3 + "ABC"
        text, found = self.redact_message(f"id {too_short}")
        self.assertEqual(text, f"id {too_short}")
        self.assertEqual(found, [])

    def test_credential_assignments(self) -> None:
        text, found = self.redact_message("login password=hunter2&user=bob api_key: s3cr3t, ok")
        self.assertEqual(text, f"login password={REDACTED}&user=bob api_key: {REDACTED}, ok")
        self.assertEqual(found, [("/msg", "credential", 2)])

    def test_url_credentials(self) -> None:
        text, found = self.redact_message("connect postgres://app:hunter2@db.example.com/main")
        self.assertEqual(text, f"connect postgres://app:{REDACTED}@db.example.com/main")
        self.assertEqual(found, [("/msg", "url-credential", 1)])

    def test_emails(self) -> None:
        text, found = self.redact_message("from alice.smith+logs@example.co.uk to bob@example.org")
        self.assertEqual(text, f"from {REDACTED} to {REDACTED}")
        self.assertEqual(found, [("/msg", "email", 2)])

    def test_multiple_rules_in_rule_order(self) -> None:
        text, found = self.redact_message(f"bob@example.org used token={OPENAI_KEY}")
        self.assertEqual(text, f"{REDACTED} used token={REDACTED}")
        self.assertEqual(found, [("/msg", "api-key", 1), ("/msg", "email", 1)])

    def test_already_redacted_is_stable(self) -> None:
        once = redact_record({"msg": f"Bearer {BEARER} password=hunter2 bob@example.org"})
        twice = redact_record(once.record)
        self.assertEqual(twice.record, once.record)
        self.assertEqual(twice.findings, ())

    def test_clean_text_untouched(self) -> None:
        text, found = self.redact_message("GET /health 200 in 3ms")
        self.assertEqual(text, "GET /health 200 in 3ms")
        self.assertEqual(found, [])


class TestStructure(unittest.TestCase):
    def test_empty_record(self) -> None:
        result = redact_record({})
        self.assertEqual(result, RedactionResult({}, ()))
        self.assertFalse(result.redacted)

    def test_nested_lists_and_pointers(self) -> None:
        record = {"events": [{"to": "a@example.org"}, "ok", {"a/b~c": "Bearer x"}], "n": 1.5, "ok": True}
        result = redact_record(record)
        self.assertEqual(result.record["events"], [{"to": REDACTED}, "ok", {"a/b~c": f"Bearer {REDACTED}"}])
        self.assertEqual(
            rules(result),
            [("/events/0/to", "email", 1), ("/events/2/a~1b~0c", "bearer-token", 1)],
        )

    def test_keys_sorted_and_deterministic(self) -> None:
        record = {"z": "bob@example.org", "a": "carol@example.org", "m": {"y": 1, "b": 2}}
        first = redact_record(record)
        self.assertEqual(list(first.record), ["a", "m", "z"])
        self.assertEqual(list(first.record["m"]), ["b", "y"])  # type: ignore[arg-type]
        self.assertEqual([f.pointer for f in first.findings], ["/a", "/z"])
        self.assertEqual(redact_record(dict(reversed(list(record.items())))), first)

    def test_input_not_mutated(self) -> None:
        record = {"password": "hunter2", "nested": {"msg": "bob@example.org"}}
        original = copy.deepcopy(record)
        redact_record(record)
        self.assertEqual(record, original)

    def test_results_are_frozen(self) -> None:
        result = redact_record({"password": "hunter2"})
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.findings = ()  # type: ignore[misc]
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.findings[0].rule = "x"  # type: ignore[misc]
        self.assertEqual(result.findings[0], RedactionFinding("/password", "secret-key", 1))

    def test_max_depth_boundary(self) -> None:
        self.assertEqual(redact_record({"a": {"b": "x"}}, max_depth=1).record, {"a": {"b": "x"}})
        self.assertEqual(redact_record({"a": "x"}, max_depth=0).record, {"a": "x"})
        with self.assertRaisesRegex(LogRedactError, r"max_depth=1 at /a/b"):
            redact_record({"a": {"b": []}}, max_depth=1)
        with self.assertRaisesRegex(LogRedactError, r"max_depth=0 at /a"):
            redact_record({"a": []}, max_depth=0)


class TestInvalidInput(unittest.TestCase):
    def test_record_must_be_mapping(self) -> None:
        for bad in (None, [], "text", 3):
            with self.assertRaisesRegex(LogRedactError, "record must be a mapping"):
                redact_record(bad)  # type: ignore[arg-type]

    def test_non_string_keys(self) -> None:
        with self.assertRaisesRegex(LogRedactError, r"non-string key 1 at /nested"):
            redact_record({"nested": {1: "x"}})  # type: ignore[dict-item]

    def test_unsupported_values(self) -> None:
        for bad in ((1, 2), {1}, b"bytes", object()):
            with self.assertRaisesRegex(LogRedactError, "unsupported value type .* at /v"):
                redact_record({"v": bad})

    def test_non_finite_floats(self) -> None:
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.assertRaisesRegex(LogRedactError, "non-finite number at /list/0"):
                redact_record({"list": [bad]})

    def test_hidden_secret_values_still_validated(self) -> None:
        with self.assertRaisesRegex(LogRedactError, "unsupported value type bytes at /password"):
            redact_record({"password": b"hunter2"})

    def test_invalid_max_depth(self) -> None:
        for bad in (-1, True, 1.0, "3", None):
            with self.assertRaisesRegex(LogRedactError, "max_depth must be a non-negative integer"):
                redact_record({}, max_depth=bad)  # type: ignore[arg-type]

    def test_is_value_error(self) -> None:
        self.assertTrue(issubclass(LogRedactError, ValueError))


class TestJsonLine(unittest.TestCase):
    def test_round_trip_canonical(self) -> None:
        line = json.dumps({"msg": "Bearer abc", "level": "café", "user": "zoe@example.org", "password": "hunter2"})
        self.assertEqual(
            redact_json_line(line),
            '{"level":"café","msg":"Bearer [REDACTED]","password":"[REDACTED]","user":"[REDACTED]"}',
        )

    def test_empty_object_line(self) -> None:
        self.assertEqual(redact_json_line("  {}\n"), "{}")

    def test_empty_line(self) -> None:
        for bad in ("", "   \n"):
            with self.assertRaisesRegex(LogRedactError, "line is empty"):
                redact_json_line(bad)

    def test_malformed_json_does_not_leak(self) -> None:
        with self.assertRaises(LogRedactError) as ctx:
            redact_json_line('{"password": "hunter2"')
        self.assertIn("line is not valid JSON", str(ctx.exception))
        self.assertNotIn("hunter2", str(ctx.exception))

    def test_non_object_line(self) -> None:
        for bad in ("[]", '"text"', "1", "null"):
            with self.assertRaisesRegex(LogRedactError, "line must encode a JSON object"):
                redact_json_line(bad)

    def test_non_finite_constants_rejected(self) -> None:
        with self.assertRaisesRegex(LogRedactError, "non-finite number NaN"):
            redact_json_line('{"v": NaN}')

    def test_line_must_be_str(self) -> None:
        with self.assertRaisesRegex(LogRedactError, "line must be a str"):
            redact_json_line(b"{}")  # type: ignore[arg-type]

    def test_max_depth_forwarded(self) -> None:
        with self.assertRaisesRegex(LogRedactError, "max_depth=0"):
            redact_json_line('{"a": {}}', max_depth=0)


if __name__ == "__main__":
    unittest.main()
