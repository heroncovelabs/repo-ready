import json
import unittest

from repo_ready.d30b_log_redact_108 import (
    MAX_DEPTH,
    REDACTED,
    LogRedactionError,
    RedactionResult,
    redact_json_line,
    redact_record,
    redact_text,
)

# Credential-shaped literals are assembled at run time so no full token sits in the source.
AWS_KEY = "AKIA" + "ABCDEFGHIJKLMNOP"
GITHUB_TOKEN = "gh" + "p_" + "a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6q7R8"
SLACK_TOKEN = "xox" + "b-" + "1" * 12
OPENAI_STYLE_KEY = "sk" + "-" + "a1b2c3d4e5f6g7h8i9j0"
BEARER = "Bearer " + "abc.DEF_123-xyz~+/=="
EMAIL = "alice" + "@" + "example.com"


class TestRedactText(unittest.TestCase):
    def test_redacts_bearer_token_and_keeps_scheme_case(self) -> None:
        self.assertEqual(redact_text("auth " + BEARER), "auth Bearer " + REDACTED)
        self.assertEqual(redact_text("authorization: bearer abcdefgh1234"), f"authorization: bearer {REDACTED}")

    def test_short_bearer_word_is_not_a_token(self) -> None:
        self.assertEqual(redact_text("Bearer of bad news"), "Bearer of bad news")

    def test_redacts_api_key_shapes(self) -> None:
        for token in (AWS_KEY, GITHUB_TOKEN, SLACK_TOKEN, OPENAI_STYLE_KEY):
            with self.subTest(token=token[:4]):
                self.assertEqual(redact_text(f"key={token} end"), f"key={REDACTED} end")

    def test_token_shape_needs_word_boundary(self) -> None:
        self.assertEqual(redact_text("task-" + "a" * 20), "task-" + "a" * 20)

    def test_redacts_password_inside_url(self) -> None:
        url = "postgres://bob:" + "hunter2" + "@db.internal:5432/app"
        self.assertEqual(redact_text(url), f"postgres://bob:{REDACTED}@db.internal:5432/app")

    def test_url_without_password_is_unchanged(self) -> None:
        self.assertEqual(redact_text("https://example.org/a"), "https://example.org/a")

    def test_redacts_credential_assignments(self) -> None:
        self.assertEqual(redact_text("password=hunter2"), f"password={REDACTED}")
        self.assertEqual(redact_text("db_password: hunter2"), f"db_password: {REDACTED}")
        self.assertEqual(redact_text("X-API-Key=abc123"), f"X-API-Key={REDACTED}")
        self.assertEqual(redact_text("client_secret=s3cr3t"), f"client_secret={REDACTED}")
        self.assertEqual(redact_text("access_key = AKEY"), f"access_key = {REDACTED}")

    def test_quoted_assignment_keeps_quotes(self) -> None:
        self.assertEqual(redact_text('token: "abc 123"'), f'token: "{REDACTED}"')
        self.assertEqual(redact_text("secret='x y'"), f"secret='{REDACTED}'")

    def test_assignment_names_are_whole_words(self) -> None:
        self.assertEqual(redact_text("tokens_used=5"), "tokens_used=5")
        self.assertEqual(redact_text("passwordless=yes"), "passwordless=yes")

    def test_redacts_email_addresses(self) -> None:
        self.assertEqual(redact_text(f"user {EMAIL} logged in"), f"user {REDACTED} logged in")

    def test_plain_text_is_unchanged(self) -> None:
        text = "request 42 finished in 13ms"
        self.assertEqual(redact_text(text), text)

    def test_empty_string(self) -> None:
        self.assertEqual(redact_text(""), "")

    def test_is_idempotent(self) -> None:
        once = redact_text(f"{BEARER} {EMAIL} password=x {SLACK_TOKEN}")
        self.assertEqual(redact_text(once), once)

    def test_rejects_non_str(self) -> None:
        for bad in (None, b"password=x", 5, True, ["password=x"]):
            with self.subTest(value=bad):
                with self.assertRaises(TypeError):
                    redact_text(bad)  # type: ignore[arg-type]


class TestRedactRecord(unittest.TestCase):
    def test_returns_result_with_counts(self) -> None:
        result = redact_record({"msg": f"mail {EMAIL}", "status": 200})
        self.assertIsInstance(result, RedactionResult)
        self.assertEqual(result.record, {"msg": f"mail {REDACTED}", "status": 200})
        self.assertEqual(result.redactions, 1)

    def test_sensitive_keys_are_replaced_wholesale(self) -> None:
        result = redact_record({"password": "hunter2", "api_key": 12345, "Authorization": "x", "user": "bob"})
        self.assertEqual(
            result.record,
            {"password": REDACTED, "api_key": REDACTED, "Authorization": REDACTED, "user": "bob"},
        )
        self.assertEqual(result.redactions, 3)

    def test_sensitive_key_with_none_stays_none(self) -> None:
        result = redact_record({"token": None})
        self.assertEqual(result.record, {"token": None})
        self.assertEqual(result.redactions, 0)

    def test_sensitive_key_with_container_value_is_replaced(self) -> None:
        result = redact_record({"credentials": {"user": "bob"}, "secrets": [1, 2]})
        self.assertEqual(result.record, {"credentials": REDACTED, "secrets": REDACTED})

    def test_nested_and_list_values_are_walked(self) -> None:
        record = {"http": {"headers": [f"Bearer {'a' * 12}", {"email": EMAIL}]}, "tags": ("x", 1.5, False)}
        result = redact_record(record)
        self.assertEqual(
            result.record,
            {"http": {"headers": [f"Bearer {REDACTED}", {"email": REDACTED}]}, "tags": ["x", 1.5, False]},
        )
        self.assertEqual(result.redactions, 2)

    def test_non_redacted_values_pass_through(self) -> None:
        record = {"n": 0, "big": 10**400, "neg": -3, "f": 0.0, "none": None, "empty": "", "list": []}
        self.assertEqual(redact_record(record).record, record)

    def test_empty_mapping(self) -> None:
        self.assertEqual(redact_record({}), RedactionResult(record={}, redactions=0))

    def test_input_is_not_mutated(self) -> None:
        record = {"password": "x", "nested": {"msg": EMAIL}}
        redact_record(record)
        self.assertEqual(record, {"password": "x", "nested": {"msg": EMAIL}})

    def test_shared_references_are_not_cycles(self) -> None:
        shared = {"msg": "ok"}
        result = redact_record({"a": shared, "b": shared})
        self.assertEqual(result.record, {"a": {"msg": "ok"}, "b": {"msg": "ok"}})

    def test_rejects_non_mapping(self) -> None:
        for bad in (None, [], "password=x", 3):
            with self.subTest(value=bad):
                with self.assertRaises(TypeError):
                    redact_record(bad)  # type: ignore[arg-type]

    def test_rejects_non_str_key(self) -> None:
        with self.assertRaises(TypeError):
            redact_record({1: "x"})  # type: ignore[dict-item]
        with self.assertRaises(TypeError):
            redact_record({"outer": {("a", "b"): "x"}})  # type: ignore[dict-item]

    def test_rejects_unsupported_value_type(self) -> None:
        for bad in ({1, 2}, object(), b"raw"):
            with self.subTest(value=type(bad).__name__):
                with self.assertRaises(TypeError):
                    redact_record({"x": bad})

    def test_rejects_non_finite_float(self) -> None:
        for bad in (float("nan"), float("inf"), -float("inf")):
            with self.subTest(value=bad):
                with self.assertRaises(LogRedactionError):
                    redact_record({"x": bad})

    def test_rejects_cycles(self) -> None:
        record: dict[str, object] = {"a": 1}
        record["self"] = record
        with self.assertRaises(LogRedactionError):
            redact_record(record)

    def test_depth_boundary(self) -> None:
        def nested(levels: int) -> dict[str, object]:
            value: object = "leaf"
            for _ in range(levels):
                value = {"k": value}
            return {"root": value}  # type: ignore[return-value]

        # root mapping is depth 0, so MAX_DEPTH - 1 wrappers plus the root is still allowed.
        redact_record(nested(MAX_DEPTH - 2))
        with self.assertRaises(LogRedactionError):
            redact_record(nested(MAX_DEPTH + 5))


class TestRedactJsonLine(unittest.TestCase):
    def test_redacts_and_sorts_keys(self) -> None:
        line = json.dumps({"zeta": 1, "alpha": {"token": "t", "msg": f"hi {EMAIL}"}})
        self.assertEqual(
            redact_json_line(line),
            f'{{"alpha":{{"msg":"hi {REDACTED}","token":"{REDACTED}"}},"zeta":1}}',
        )

    def test_is_deterministic(self) -> None:
        line = '{"b": 2, "a": "Bearer ' + "x" * 10 + '"}'
        self.assertEqual(redact_json_line(line), redact_json_line(line))

    def test_keeps_unicode_and_escapes_control_characters(self) -> None:
        line = json.dumps({"msg": "héllo\nworld"})
        self.assertEqual(json.loads(redact_json_line(line)), {"msg": "héllo\nworld"})
        self.assertIn("é", redact_json_line(line))

    def test_empty_object(self) -> None:
        self.assertEqual(redact_json_line("{}"), "{}")

    def test_surrounding_whitespace_is_allowed(self) -> None:
        self.assertEqual(redact_json_line('  {"a": 1}\n'), '{"a":1}')

    def test_rejects_non_str(self) -> None:
        for bad in (None, b"{}", {"a": 1}):
            with self.subTest(value=bad):
                with self.assertRaises(TypeError):
                    redact_json_line(bad)  # type: ignore[arg-type]

    def test_rejects_invalid_json(self) -> None:
        for bad in ("", "   ", "{", '{"a": }', "not json"):
            with self.subTest(line=bad):
                with self.assertRaises(LogRedactionError):
                    redact_json_line(bad)

    def test_rejects_non_object_json(self) -> None:
        for bad in ("[]", '"text"', "42", "null", "true"):
            with self.subTest(line=bad):
                with self.assertRaises(LogRedactionError):
                    redact_json_line(bad)

    def test_rejects_duplicate_keys(self) -> None:
        with self.assertRaises(LogRedactionError):
            redact_json_line('{"a": 1, "a": 2}')

    def test_rejects_non_finite_numbers(self) -> None:
        for bad in ('{"a": NaN}', '{"a": Infinity}', '{"a": -Infinity}'):
            with self.subTest(line=bad):
                with self.assertRaises(LogRedactionError):
                    redact_json_line(bad)

    def test_rejects_too_deep_json(self) -> None:
        line = "{" + '"a":' * 5000 + "1" + "}" * 5000
        with self.assertRaises(LogRedactionError):
            redact_json_line(line)

    def test_integer_over_digit_limit_is_a_log_error(self) -> None:
        line = '{"n": ' + "9" * 5000 + "}"
        with self.assertRaises(LogRedactionError):
            redact_json_line(line)

    def test_large_integer_within_limit_is_kept(self) -> None:
        line = '{"n": ' + "9" * 1000 + "}"
        self.assertEqual(redact_json_line(line), '{"n":' + "9" * 1000 + "}")


if __name__ == "__main__":
    unittest.main()
