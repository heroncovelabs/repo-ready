import dataclasses
import json
import unittest

from repo_ready.d30a_log_redact_178 import (
    DEFAULT_MAX_DEPTH,
    REDACTED,
    LogRedactError,
    RedactionResult,
    redact_json_line,
    redact_record,
    redact_records,
    redact_text,
)

# Secret-shaped values are assembled from parts so no full literal appears in source.
AWS_KEY = "AKIA" + "ABCD" * 4
GITHUB_TOKEN = "ghp_" + "a1B2" * 9
SLACK_TOKEN = "xoxb-" + "1234-abcd" * 2
OPENAI_KEY = "sk-" + "Zx9" * 8
BEARER = "eyJ" + "hbGciOi" * 3


class TestRedactText(unittest.TestCase):
    def test_plain_text_unchanged(self) -> None:
        self.assertEqual(redact_text("request served in 12ms"), ("request served in 12ms", ()))

    def test_empty_text(self) -> None:
        self.assertEqual(redact_text(""), ("", ()))

    def test_bearer_token(self) -> None:
        text, counts = redact_text(f"Authorization: Bearer {BEARER}")
        self.assertEqual(text, f"Authorization: Bearer {REDACTED}")
        self.assertEqual(counts, (("bearer-token", 1),))

    def test_bearer_is_case_insensitive(self) -> None:
        self.assertEqual(redact_text(f"bearer {BEARER}")[0], f"bearer {REDACTED}")

    def test_short_bearer_word_is_not_a_token(self) -> None:
        self.assertEqual(redact_text("the bearer of news")[1], ())

    def test_api_key_shapes(self) -> None:
        for key in (AWS_KEY, GITHUB_TOKEN, SLACK_TOKEN, OPENAI_KEY):
            with self.subTest(key=key[:4]):
                self.assertEqual(redact_text(f"key {key} used"), (f"key {REDACTED} used", (("api-key", 1),)))

    def test_aws_key_boundary_length(self) -> None:
        self.assertEqual(redact_text("AKIA" + "A" * 15)[1], ())
        self.assertEqual(redact_text("AKIA" + "A" * 17)[1], ())

    def test_credential_assignment(self) -> None:
        text, counts = redact_text("login password=hunter2 api_key: s3cr3t, user=bob")
        self.assertEqual(text, f"login password={REDACTED} api_key: {REDACTED}, user=bob")
        self.assertEqual(counts, (("credential-assignment", 2),))

    def test_url_credentials(self) -> None:
        text, counts = redact_text("connect postgres://app:hunter2@db.internal/main")
        self.assertEqual(text, f"connect postgres://app:{REDACTED}@db.internal/main")
        self.assertEqual(counts, (("url-credentials", 1),))

    def test_email(self) -> None:
        text, counts = redact_text("sent to jane.doe+logs@example.co.uk and ops@example.org")
        self.assertEqual(text, f"sent to {REDACTED} and {REDACTED}")
        self.assertEqual(counts, (("email", 2),))

    def test_local_host_address_is_not_an_email(self) -> None:
        self.assertEqual(redact_text("root@localhost")[1], ())

    def test_counts_follow_rule_order(self) -> None:
        _, counts = redact_text(f"a@example.com token=hunter2 {AWS_KEY} Bearer {BEARER}")
        self.assertEqual(
            counts,
            (("bearer-token", 1), ("api-key", 1), ("credential-assignment", 1), ("email", 1)),
        )

    def test_idempotent(self) -> None:
        once, _ = redact_text(f"https://u:p@h.io Bearer {BEARER} password=hunter2 a@b.io")
        self.assertEqual(redact_text(once), (once, ()))

    def test_rejects_non_string(self) -> None:
        for bad in (None, b"bytes", 3):
            with self.subTest(bad=bad), self.assertRaises(LogRedactError):
                redact_text(bad)  # type: ignore[arg-type]


class TestRedactRecord(unittest.TestCase):
    def test_empty_record(self) -> None:
        self.assertEqual(redact_record({}), RedactionResult({}, (), ()))
        self.assertFalse(redact_record({}).changed)

    def test_clean_record_is_copied_unchanged(self) -> None:
        record = {"msg": "ok", "n": 1, "f": 1.5, "ok": True, "none": None, "tags": ["a"]}
        result = redact_record(record)
        self.assertEqual(result.record, record)
        self.assertIsNot(result.record, record)
        self.assertIsNot(result.record["tags"], record["tags"])
        self.assertFalse(result.changed)

    def test_input_not_mutated(self) -> None:
        record = {"password": "hunter2", "nested": {"msg": "a@example.com"}}
        snapshot = json.loads(json.dumps(record))
        redact_record(record)
        self.assertEqual(record, snapshot)

    def test_sensitive_keys(self) -> None:
        record = {
            "Authorization": "Basic aGVsbG8=",
            "api_key": "hunter2",
            "clientSecret": "hunter2",
            "user-password": "hunter2",
            "max_tokens": 100,
            "token_present": True,
            "session_token": None,
            "author": "bob",
        }
        result = redact_record(record)
        self.assertEqual(
            result.record,
            {
                "Authorization": REDACTED,
                "api_key": REDACTED,
                "author": "bob",
                "clientSecret": REDACTED,
                "max_tokens": 100,
                "session_token": None,
                "token_present": True,
                "user-password": REDACTED,
            },
        )
        self.assertEqual(result.redacted_paths, ("/Authorization", "/api_key", "/clientSecret", "/user-password"))
        self.assertEqual(result.rule_counts, (("sensitive-key", 4),))

    def test_sensitive_key_covers_nested_strings(self) -> None:
        record = {"credentials": {"user": "bob", "pins": ["1", 2]}}
        result = redact_record(record)
        self.assertEqual(result.record, {"credentials": {"pins": [REDACTED, 2], "user": REDACTED}})
        self.assertEqual(result.redacted_paths, ("/credentials/pins/0", "/credentials/user"))

    def test_patterns_in_nested_values(self) -> None:
        record = {
            "msg": f"call with Bearer {BEARER}",
            "ctx": {"emails": ["x@example.com", "none"], "dsn": "redis://u:hunter2@cache:6379"},
        }
        result = redact_record(record)
        self.assertEqual(
            result.record,
            {
                "ctx": {"dsn": f"redis://u:{REDACTED}@cache:6379", "emails": [REDACTED, "none"]},
                "msg": f"call with Bearer {REDACTED}",
            },
        )
        self.assertEqual(result.redacted_paths, ("/ctx/dsn", "/ctx/emails/0", "/msg"))
        self.assertEqual(result.rule_counts, (("url-credentials", 1), ("bearer-token", 1), ("email", 1)))
        self.assertTrue(result.changed)

    def test_output_keys_sorted_and_deterministic(self) -> None:
        record = {"b": 1, "a": {"z": 1, "y": 2}}
        first = redact_record(record)
        self.assertEqual(list(first.record), ["a", "b"])
        self.assertEqual(list(first.record["a"]), ["y", "z"])  # type: ignore[arg-type]
        self.assertEqual(first, redact_record({"a": {"y": 2, "z": 1}, "b": 1}))

    def test_json_pointer_escaping(self) -> None:
        result = redact_record({"a/b": {"c~d": "x@example.com"}})
        self.assertEqual(result.redacted_paths, ("/a~1b/c~0d",))

    def test_already_redacted_value_not_reported(self) -> None:
        result = redact_record({"password": REDACTED})
        self.assertEqual(result, RedactionResult({"password": REDACTED}, (), ()))

    def test_idempotent(self) -> None:
        once = redact_record({"token": "hunter2", "msg": "a@example.com"}).record
        self.assertFalse(redact_record(once).changed)

    def test_result_is_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            redact_record({}).record = {}  # type: ignore[misc]

    def test_max_depth_boundary(self) -> None:
        self.assertEqual(redact_record({"a": 1}, max_depth=1).record, {"a": 1})
        self.assertEqual(redact_record({"a": {"b": []}}, max_depth=3).record, {"a": {"b": []}})
        with self.assertRaisesRegex(LogRedactError, "exceeds max_depth 2"):
            redact_record({"a": {"b": []}}, max_depth=2)
        with self.assertRaisesRegex(LogRedactError, "exceeds max_depth 1"):
            redact_record({"a": []}, max_depth=1)

    def test_default_max_depth(self) -> None:
        nested: object = 1
        for _ in range(DEFAULT_MAX_DEPTH - 1):
            nested = [nested]
        redact_record({"a": nested})
        with self.assertRaises(LogRedactError):
            redact_record({"a": [nested]})

    def test_rejects_invalid_max_depth(self) -> None:
        for bad in (0, -1, True, 1.0, "3", None):
            with self.subTest(bad=bad), self.assertRaisesRegex(LogRedactError, "max_depth"):
                redact_record({}, max_depth=bad)  # type: ignore[arg-type]

    def test_rejects_non_dict_record(self) -> None:
        for bad in (None, [], "{}", 1, (("a", 1),)):
            with self.subTest(bad=bad), self.assertRaisesRegex(LogRedactError, "^record must be a dict$"):
                redact_record(bad)  # type: ignore[arg-type]

    def test_rejects_non_string_keys(self) -> None:
        with self.assertRaisesRegex(LogRedactError, "^record has a non-string key$"):
            redact_record({1: "a"})  # type: ignore[dict-item]
        with self.assertRaisesRegex(LogRedactError, "'/a' has a non-string key"):
            redact_record({"a": {None: 1}})  # type: ignore[dict-item]

    def test_rejects_non_finite_floats(self) -> None:
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(bad=bad), self.assertRaisesRegex(LogRedactError, "'/x/0' must be a finite number"):
                redact_record({"x": [bad]})

    def test_rejects_unsupported_types(self) -> None:
        for bad in (b"hunter2", (1,), {1}, object()):
            with self.subTest(bad=type(bad).__name__), self.assertRaisesRegex(LogRedactError, "unsupported type"):
                redact_record({"x": bad})

    def test_error_does_not_leak_values(self) -> None:
        with self.assertRaises(LogRedactError) as ctx:
            redact_record({"password": "hunter2", "x": b"hunter2"})
        self.assertNotIn("hunter2", str(ctx.exception))


class TestRedactRecords(unittest.TestCase):
    def test_empty_sequence(self) -> None:
        self.assertEqual(redact_records([]), ())
        self.assertEqual(redact_records(()), ())

    def test_keeps_order(self) -> None:
        results = redact_records([{"token": "hunter2"}, {}, {"msg": "a@example.com"}])
        self.assertEqual(
            [r.record for r in results],
            [{"token": REDACTED}, {}, {"msg": REDACTED}],
        )

    def test_rejects_non_sequence(self) -> None:
        for bad in (None, {"a": 1}, "abc", iter([{}])):
            with self.subTest(bad=bad), self.assertRaisesRegex(LogRedactError, "list or tuple"):
                redact_records(bad)  # type: ignore[arg-type]

    def test_error_names_index(self) -> None:
        with self.assertRaisesRegex(LogRedactError, r"^records\[1\]: record must be a dict$"):
            redact_records([{}, "bad"])  # type: ignore[list-item]


class TestRedactJsonLine(unittest.TestCase):
    def test_canonical_output(self) -> None:
        line = json.dumps({"z": "ok", "password": "hunter2", "msg": "mail é@x.io now", "n": 1})
        self.assertEqual(
            redact_json_line(line),
            f'{{"msg":"mail é@x.io now","n":1,"password":"{REDACTED}","z":"ok"}}',
        )

    def test_email_in_line(self) -> None:
        line = '{"msg": "from bob@example.com"}'
        self.assertEqual(redact_json_line(line), f'{{"msg":"from {REDACTED}"}}')

    def test_empty_object(self) -> None:
        self.assertEqual(redact_json_line("{}"), "{}")
        self.assertEqual(redact_json_line("  { }  "), "{}")

    def test_deterministic(self) -> None:
        a = redact_json_line('{"b": 1, "a": "token=hunter2"}')
        b = redact_json_line('{"a": "token=hunter2", "b": 1}')
        self.assertEqual(a, b)
        self.assertEqual(a, f'{{"a":"token={REDACTED}","b":1}}')

    def test_rejects_empty_and_blank(self) -> None:
        for bad in ("", "   ", "\t"):
            with self.subTest(bad=bad), self.assertRaisesRegex(LogRedactError, "must not be empty"):
                redact_json_line(bad)

    def test_rejects_line_breaks(self) -> None:
        for bad in ("{}\n", "{}\r\n", "{\n}", "\r{}"):
            with self.subTest(bad=bad), self.assertRaisesRegex(LogRedactError, "line breaks"):
                redact_json_line(bad)

    def test_rejects_malformed_json(self) -> None:
        for bad in ("{", '{"a":}', "{'a': 1}", '{"a": 1} x', '{"a": 1}{}', "[" * 100000):
            with self.subTest(bad=bad[:10]), self.assertRaisesRegex(LogRedactError, "not valid JSON"):
                redact_json_line(bad)

    def test_rejects_non_object(self) -> None:
        for bad in ("[]", "1", '"text"', "null", "true"):
            with self.subTest(bad=bad), self.assertRaisesRegex(LogRedactError, "JSON object"):
                redact_json_line(bad)

    def test_rejects_non_finite_constants(self) -> None:
        for bad in ("NaN", "Infinity", "-Infinity"):
            with self.subTest(bad=bad), self.assertRaisesRegex(LogRedactError, "non-finite"):
                redact_json_line(f'{{"x": [{bad}]}}')

    def test_rejects_duplicate_keys(self) -> None:
        with self.assertRaisesRegex(LogRedactError, "duplicate key 'a'"):
            redact_json_line('{"a": 1, "b": {"a": 2}, "a": 3}')

    def test_rejects_too_deep(self) -> None:
        with self.assertRaisesRegex(LogRedactError, "exceeds max_depth 2"):
            redact_json_line('{"a": {"b": {}}}', max_depth=2)

    def test_rejects_invalid_arguments(self) -> None:
        with self.assertRaisesRegex(LogRedactError, "line must be a str"):
            redact_json_line(b"{}")  # type: ignore[arg-type]
        with self.assertRaisesRegex(LogRedactError, "max_depth"):
            redact_json_line("{}", max_depth=0)


if __name__ == "__main__":
    unittest.main()
