import dataclasses
import json
import unittest

from repo_ready.d30a_log_redact_158 import (
    DEFAULT_MAX_DEPTH,
    MAX_DEPTH_LIMIT,
    REDACTED,
    LogRedactError,
    Redaction,
    RedactionResult,
    redact_json_line,
    redact_record,
    redact_records,
    redact_text,
)

# Token-shaped values are assembled from parts so no full credential literal appears in source.
AWS_KEY = "AKIA" + "ABCD" * 4
GITHUB_TOKEN = "ghp" + "_" + "a1B2" * 9
SLACK_TOKEN = "xoxb" + "-" + "1234-5678-abcd"
SK_KEY = "sk" + "-" + "Zx9" * 8
BEARER = "eyJhbGciOi" + ".payload" + ".sig-123"


class TestRedactText(unittest.TestCase):
    def test_plain_text_unchanged(self) -> None:
        self.assertEqual(redact_text("request served in 12ms"), ("request served in 12ms", ()))

    def test_empty_text(self) -> None:
        self.assertEqual(redact_text(""), ("", ()))

    def test_bearer_token(self) -> None:
        text, rules = redact_text(f"Authorization: Bearer {BEARER}")
        self.assertEqual(text, f"Authorization: Bearer {REDACTED}")
        self.assertEqual(rules, ("bearer-token",))

    def test_bearer_is_case_insensitive(self) -> None:
        self.assertEqual(redact_text("bearer abc123")[0], f"bearer {REDACTED}")

    def test_bearer_prose_is_kept(self) -> None:
        self.assertEqual(redact_text("the bearer messenger"), ("the bearer messenger", ()))

    def test_api_key_shapes(self) -> None:
        cases = [
            (AWS_KEY, "aws-access-key"),
            (GITHUB_TOKEN, "github-token"),
            (SLACK_TOKEN, "slack-token"),
            (SK_KEY, "secret-key"),
        ]
        for value, rule in cases:
            with self.subTest(rule=rule):
                self.assertEqual(redact_text(f"key {value} used"), (f"key {REDACTED} used", (rule,)))

    def test_short_lookalikes_are_kept(self) -> None:
        for value in ("AKIA" + "ABC", "sk-short", "ghp_abc"):
            with self.subTest(value=value):
                self.assertEqual(redact_text(value), (value, ()))

    def test_credential_assignment(self) -> None:
        text, rules = redact_text("login password=hunter2 user=bob api-key: abc123; db_token='xyz'")
        self.assertEqual(
            text,
            f"login password={REDACTED} user=bob api-key: {REDACTED}; db_token='{REDACTED}'",
        )
        self.assertEqual(rules, ("credential-assignment",) * 3)

    def test_assignment_needs_keyword_at_end_of_key(self) -> None:
        self.assertEqual(redact_text("tokens=5 passwords_reset=yes"), ("tokens=5 passwords_reset=yes", ()))

    def test_url_credentials(self) -> None:
        text, rules = redact_text("dsn postgres://app:hunter2@db.internal:5432/main")
        self.assertEqual(text, f"dsn postgres://app:{REDACTED}@db.internal:5432/main")
        self.assertEqual(rules, ("url-credentials",))

    def test_email(self) -> None:
        text, rules = redact_text("sent to alice.smith+ops@mail.example.co.uk, bob@example.org")
        self.assertEqual(text, f"sent to {REDACTED}, {REDACTED}")
        self.assertEqual(rules, ("email", "email"))

    def test_not_an_email(self) -> None:
        for value in ("user@localhost", "@example.com", "a@b.c"):
            with self.subTest(value=value):
                self.assertEqual(redact_text(value), (value, ()))

    def test_api_key_inside_assignment_counted_once(self) -> None:
        self.assertEqual(redact_text(f"api_key={AWS_KEY}"), (f"api_key={REDACTED}", ("aws-access-key",)))

    def test_idempotent(self) -> None:
        text, _ = redact_text(
            f"Bearer {BEARER} password=hunter2 https://u:p@h.example {AWS_KEY} me@example.com"
        )
        self.assertEqual(redact_text(text), (text, ()))

    def test_rejects_non_string(self) -> None:
        for value in (None, b"bytes", 5):
            with self.subTest(value=value), self.assertRaises(LogRedactError):
                redact_text(value)  # type: ignore[arg-type]


class TestRedactRecord(unittest.TestCase):
    def test_secret_keys_redacted_by_name(self) -> None:
        record = {
            "msg": "login",
            "password": "hunter2",
            "Authorization": "Basic abc",
            "user": {"apiKey": 12345, "session_id": "s1", "name": "bob"},
        }
        result = redact_record(record)
        self.assertEqual(
            result.record,
            {
                "Authorization": REDACTED,
                "msg": "login",
                "password": REDACTED,
                "user": {"apiKey": REDACTED, "name": "bob", "session_id": REDACTED},
            },
        )
        self.assertEqual(
            result.redactions,
            (
                Redaction("/Authorization", "secret-key"),
                Redaction("/password", "secret-key"),
                Redaction("/user/apiKey", "secret-key"),
                Redaction("/user/session_id", "secret-key"),
            ),
        )
        self.assertEqual(result.count, 4)

    def test_secret_key_with_container_value(self) -> None:
        result = redact_record({"credentials": {"user": "bob", "pass": "x"}})
        self.assertEqual(result.record, {"credentials": REDACTED})

    def test_secret_key_with_null_is_kept(self) -> None:
        result = redact_record({"token": None})
        self.assertEqual(result, RedactionResult({"token": None}, ()))

    def test_patterns_in_nested_strings(self) -> None:
        record = {"ctx": {"headers": [f"Bearer {BEARER}", "Accept: */*"]}, "to": "a@example.com"}
        result = redact_record(record)
        self.assertEqual(
            result.record,
            {"ctx": {"headers": [f"Bearer {REDACTED}", "Accept: */*"]}, "to": REDACTED},
        )
        self.assertEqual(
            result.redactions,
            (Redaction("/ctx/headers/0", "bearer-token"), Redaction("/to", "email")),
        )

    def test_non_string_scalars_preserved(self) -> None:
        record = {"n": 1, "f": 1.5, "b": True, "z": None, "big": 10**30}
        self.assertEqual(redact_record(record), RedactionResult(record, ()))

    def test_empty_record_and_containers(self) -> None:
        self.assertEqual(redact_record({}), RedactionResult({}, ()))
        self.assertEqual(redact_record({"a": [], "b": {}, "c": ""}).record, {"a": [], "b": {}, "c": ""})

    def test_pointer_escaping(self) -> None:
        result = redact_record({"a/b": {"c~d": "x@example.com"}})
        self.assertEqual(result.redactions, (Redaction("/a~1b/c~0d", "email"),))

    def test_deterministic_ordering(self) -> None:
        a = redact_record({"z": "z@example.com", "a": "a@example.com", "m": {"token": "t"}})
        b = redact_record({"m": {"token": "t"}, "a": "a@example.com", "z": "z@example.com"})
        self.assertEqual(a, b)
        self.assertEqual(list(a.record), ["a", "m", "z"])
        self.assertEqual([r.path for r in a.redactions], ["/a", "/m/token", "/z"])

    def test_input_not_mutated(self) -> None:
        record = {"password": "hunter2", "items": ["me@example.com"]}
        redact_record(record)
        self.assertEqual(record, {"password": "hunter2", "items": ["me@example.com"]})

    def test_idempotent(self) -> None:
        first = redact_record({"password": "hunter2", "msg": f"key {AWS_KEY}"})
        second = redact_record(first.record)
        self.assertEqual(second, RedactionResult(first.record, ()))

    def test_result_is_frozen(self) -> None:
        result = redact_record({})
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.redactions = ()  # type: ignore[misc]

    def test_to_json_is_compact_and_sorted(self) -> None:
        result = redact_record({"b": "é", "a": {"password": "x"}})
        self.assertEqual(result.to_json(), '{"a":{"password":"[REDACTED]"},"b":"é"}')

    def test_max_depth_boundaries(self) -> None:
        self.assertEqual(redact_record({"a": 1}, max_depth=1).record, {"a": 1})
        with self.assertRaises(LogRedactError):
            redact_record({"a": {}}, max_depth=1)
        with self.assertRaises(LogRedactError):
            redact_record({"a": []}, max_depth=1)
        nested: dict[str, object] = {}
        for _ in range(DEFAULT_MAX_DEPTH - 1):
            nested = {"n": nested}
        redact_record(nested)
        with self.assertRaises(LogRedactError):
            redact_record({"n": nested})
        redact_record({"n": nested}, max_depth=MAX_DEPTH_LIMIT)

    def test_invalid_max_depth(self) -> None:
        for value in (0, -1, MAX_DEPTH_LIMIT + 1, True, 2.0, "3", None):
            with self.subTest(value=value), self.assertRaises(LogRedactError):
                redact_record({}, max_depth=value)  # type: ignore[arg-type]

    def test_rejects_non_mapping_record(self) -> None:
        for value in (None, [], "{}", 5):
            with self.subTest(value=value), self.assertRaises(LogRedactError):
                redact_record(value)  # type: ignore[arg-type]

    def test_rejects_malformed_values(self) -> None:
        cases = [
            ({1: "x"}, "object keys must be str, got int at /"),
            ({"a": {"b": (1, 2)}}, "unsupported value type tuple at /a/b"),
            ({"a": [b"x"]}, "unsupported value type bytes at /a/0"),
            ({"a": {1, 2}}, "unsupported value type set at /a"),
            ({"a": float("nan")}, "non-finite number at /a"),
            ({"a": [float("inf")]}, "non-finite number at /a/0"),
        ]
        for record, message in cases:
            with self.subTest(message=message):
                with self.assertRaises(LogRedactError) as ctx:
                    redact_record(record)  # type: ignore[arg-type]
                self.assertEqual(str(ctx.exception), message)
                self.assertIsInstance(ctx.exception, ValueError)

    def test_malformed_value_under_secret_key_rejected(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_record({"password": object()})

    def test_errors_do_not_leak_values(self) -> None:
        with self.assertRaises(LogRedactError) as ctx:
            redact_record({"password": "hunter2", "x": float("nan")})
        self.assertNotIn("hunter2", str(ctx.exception))


class TestRedactRecords(unittest.TestCase):
    def test_batch_preserves_order(self) -> None:
        results = redact_records([{"token": "a"}, {"msg": "ok"}])
        self.assertEqual([r.record for r in results], [{"token": REDACTED}, {"msg": "ok"}])

    def test_empty_batch(self) -> None:
        self.assertEqual(redact_records([]), ())

    def test_error_names_record_index(self) -> None:
        with self.assertRaises(LogRedactError) as ctx:
            redact_records([{}, {"a": float("nan")}])
        self.assertEqual(str(ctx.exception), "record 1: non-finite number at /a")

    def test_rejects_non_sequence(self) -> None:
        for value in ("abc", b"abc", {"a": 1}, None, iter([{}])):
            with self.subTest(value=value), self.assertRaises(LogRedactError):
                redact_records(value)  # type: ignore[arg-type]

    def test_rejects_invalid_max_depth(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_records([], max_depth=0)


class TestRedactJsonLine(unittest.TestCase):
    def test_happy_path(self) -> None:
        line = json.dumps({"level": "info", "auth": f"Bearer {BEARER}", "api_key": "k"})
        result = redact_json_line(line)
        self.assertEqual(result.to_json(), f'{{"api_key":"{REDACTED}","auth":"Bearer {REDACTED}","level":"info"}}')
        self.assertEqual(
            result.redactions,
            (Redaction("/api_key", "secret-key"), Redaction("/auth", "bearer-token")),
        )

    def test_surrounding_spaces_allowed(self) -> None:
        self.assertEqual(redact_json_line('  {"a": 1}  ').record, {"a": 1})

    def test_empty_object(self) -> None:
        self.assertEqual(redact_json_line("{}"), RedactionResult({}, ()))

    def test_rejects_malformed_lines(self) -> None:
        cases = [
            ("", "line is empty"),
            ("   ", "line is empty"),
            ('{"a": 1}\n', "line must not contain line breaks"),
            ('{"a":\r 1}', "line must not contain line breaks"),
            ('{"a": 1', "line is not valid JSON"),
            ('{"a": 1} {}', "line is not valid JSON"),
            ("password=hunter2", "line is not valid JSON"),
            ("[1, 2]", "line must hold a JSON object"),
            ('"text"', "line must hold a JSON object"),
            ("null", "line must hold a JSON object"),
            ('{"a": NaN}', "non-finite number NaN is not allowed"),
            ('{"a": [-Infinity]}', "non-finite number -Infinity is not allowed"),
            ('{"a": 1, "a": 2}', "duplicate key 'a'"),
        ]
        for line, message in cases:
            with self.subTest(line=line):
                with self.assertRaises(LogRedactError) as ctx:
                    redact_json_line(line)
                self.assertEqual(str(ctx.exception), message)

    def test_rejects_non_string(self) -> None:
        for value in (b"{}", None, {}):
            with self.subTest(value=value), self.assertRaises(LogRedactError):
                redact_json_line(value)  # type: ignore[arg-type]

    def test_depth_limit_applies(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_json_line('{"a": {"b": {}}}', max_depth=2)
        with self.assertRaises(LogRedactError):
            redact_json_line("{" + '"a":[' * 100_000 + "]" * 100_000 + "}")


if __name__ == "__main__":
    unittest.main()
