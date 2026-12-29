import dataclasses
import json
import math
import unittest

from repo_ready.d29a_log_redact_218 import (
    KIND_API_KEY,
    KIND_BEARER_TOKEN,
    KIND_CREDENTIAL,
    KIND_EMAIL,
    KIND_SENSITIVE_KEY,
    KINDS,
    MAX_DEPTH,
    REDACTED,
    LogRedactError,
    Redaction,
    RedactionResult,
    TextRedaction,
    redact_json_line,
    redact_record,
    redact_text,
)

# Secret-looking values are assembled at run time so no literal token sits in source.
AWS_KEY = "AKIA" + "A" * 16
GH_TOKEN = "ghp_" + "b" * 36
SLACK_TOKEN = "xoxb-" + "1" * 12
SK_KEY = "sk-" + "c" * 20


class TestRedactTextHappy(unittest.TestCase):
    def test_bearer_token_masked_keeping_scheme(self) -> None:
        result = redact_text("Authorization: Bearer abc.def-123_~+/==")
        self.assertEqual(result.text, f"Authorization: Bearer {REDACTED}")
        self.assertEqual(result.kinds, (KIND_BEARER_TOKEN,))

    def test_bearer_is_case_insensitive(self) -> None:
        self.assertEqual(redact_text("bEaReR xyz").text, f"bEaReR {REDACTED}")

    def test_email_masked(self) -> None:
        result = redact_text("user alice.smith+ops@mail.example.org logged in")
        self.assertEqual(result.text, f"user {REDACTED} logged in")
        self.assertEqual(result.kinds, (KIND_EMAIL,))

    def test_credential_url_password_masked(self) -> None:
        result = redact_text("connect https://svc:hunter2@db.internal/x")
        self.assertEqual(result.text, f"connect https://svc:{REDACTED}@db.internal/x")
        self.assertEqual(result.kinds, (KIND_CREDENTIAL,))

    def test_key_value_api_key_masked(self) -> None:
        result = redact_text("api_key=abc123 other=1")
        self.assertEqual(result.text, f"api_key={REDACTED} other=1")
        self.assertEqual(result.kinds, (KIND_API_KEY,))

    def test_password_assignment_is_credential(self) -> None:
        result = redact_text("password: s3cret")
        self.assertEqual(result.text, f"password: {REDACTED}")
        self.assertEqual(result.kinds, (KIND_CREDENTIAL,))

    def test_quoted_value_with_spaces_fully_masked(self) -> None:
        result = redact_text('{"password": "my secret pass", "n": 1}')
        self.assertEqual(result.text, f'{{"password": "{REDACTED}", "n": 1}}')

    def test_single_quoted_value_masked(self) -> None:
        self.assertEqual(redact_text("token='abc def'").text, f"token='{REDACTED}'")

    def test_known_prefixed_keys_masked(self) -> None:
        text = f"{AWS_KEY} {GH_TOKEN} {SLACK_TOKEN} {SK_KEY}"
        result = redact_text(text)
        self.assertEqual(result.text, f"{REDACTED} {REDACTED} {REDACTED} {REDACTED}")
        self.assertEqual(result.kinds, (KIND_API_KEY,))

    def test_multiple_kinds_sorted(self) -> None:
        result = redact_text(f"bob@example.com Bearer tok {AWS_KEY}")
        self.assertEqual(result.kinds, (KIND_API_KEY, KIND_BEARER_TOKEN, KIND_EMAIL))

    def test_redaction_is_idempotent(self) -> None:
        once = redact_text("Bearer abc user@x.io password=pw").text
        self.assertEqual(redact_text(once).text, once)
        self.assertEqual(redact_text(once).kinds, ())

    def test_clean_text_unchanged(self) -> None:
        self.assertEqual(redact_text("GET /health 200 in 3ms"), TextRedaction("GET /health 200 in 3ms", ()))

    def test_result_is_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            redact_text("x").text = "y"  # type: ignore[misc]


class TestRedactTextEdges(unittest.TestCase):
    def test_empty_string(self) -> None:
        self.assertEqual(redact_text(""), TextRedaction("", ()))

    def test_bare_bearer_word_not_redacted(self) -> None:
        self.assertEqual(redact_text("bearer").kinds, ())

    def test_short_prefixed_look_alike_not_redacted(self) -> None:
        self.assertEqual(redact_text("sk-short").kinds, ())

    def test_prefix_inside_word_not_redacted(self) -> None:
        self.assertEqual(redact_text("xsk-" + "c" * 20).kinds, ())

    def test_token_word_without_assignment_not_redacted(self) -> None:
        self.assertEqual(redact_text("token count is 4").kinds, ())

    def test_plural_tokens_key_not_treated_as_assignment(self) -> None:
        self.assertEqual(redact_text("max_tokens=512").kinds, ())

    def test_unicode_text_preserved(self) -> None:
        result = redact_text("héllo wörld ✓ Bearer tok")
        self.assertEqual(result.text, f"héllo wörld ✓ Bearer {REDACTED}")

    def test_large_input_completes(self) -> None:
        result = redact_text("ok " * 20000 + "bob@example.com")
        self.assertTrue(result.text.endswith(REDACTED))

    def test_rejects_non_str(self) -> None:
        for bad in (None, b"Bearer x", 3, ["Bearer x"]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                redact_text(bad)  # type: ignore[arg-type]


class TestRedactRecordHappy(unittest.TestCase):
    def test_sensitive_keys_masked_wholesale(self) -> None:
        result = redact_record({"password": "pw", "Authorization": "Bearer x", "msg": "hi"})
        self.assertIsInstance(result, RedactionResult)
        self.assertEqual(result.record, {"password": REDACTED, "Authorization": REDACTED, "msg": "hi"})
        self.assertEqual(
            result.redactions,
            (Redaction("$.Authorization", KIND_SENSITIVE_KEY), Redaction("$.password", KIND_SENSITIVE_KEY)),
        )

    def test_sensitive_key_variants(self) -> None:
        for key in ("api-key", "API_KEY", "accessToken", "client_secret", "privateKey", "x-credential"):
            with self.subTest(key=key):
                self.assertEqual(redact_record({key: "v"}).record, {key: REDACTED})

    def test_nested_and_list_paths(self) -> None:
        record = {"req": {"headers": [{"token": "t"}, {"note": "ok"}]}}
        result = redact_record(record)
        self.assertEqual(result.record, {"req": {"headers": [{"token": REDACTED}, {"note": "ok"}]}})
        self.assertEqual(result.redactions, (Redaction("$.req.headers[0].token", KIND_SENSITIVE_KEY),))

    def test_string_values_scanned_under_normal_keys(self) -> None:
        result = redact_record({"user": "bob@example.com", "hdr": "Bearer abc"})
        self.assertEqual(result.record, {"user": REDACTED, "hdr": f"Bearer {REDACTED}"})
        self.assertEqual(
            result.redactions,
            (Redaction("$.hdr", KIND_BEARER_TOKEN), Redaction("$.user", KIND_EMAIL)),
        )

    def test_sensitive_container_is_recursed_not_flattened(self) -> None:
        result = redact_record({"secrets": {"inner": "keep", "count": 2, "password": "p"}})
        self.assertEqual(result.record, {"secrets": {"inner": "keep", "count": 2, "password": REDACTED}})

    def test_tuple_becomes_list(self) -> None:
        self.assertEqual(redact_record({"t": ("a", 1)}).record, {"t": ["a", 1]})

    def test_scalars_preserved(self) -> None:
        record = {"n": 1, "f": 2.5, "b": True, "z": None}
        self.assertEqual(redact_record(record).record, record)

    def test_sensitive_scalars_masked(self) -> None:
        result = redact_record({"token": 12345, "password": False})
        self.assertEqual(result.record, {"token": REDACTED, "password": REDACTED})

    def test_keys_are_scanned(self) -> None:
        result = redact_record({"bob@example.com": 1})
        self.assertEqual(result.record, {REDACTED: 1})
        self.assertEqual(result.redactions, (Redaction("$.bob@example.com", KIND_EMAIL),))

    def test_input_not_mutated(self) -> None:
        record = {"password": "pw", "list": ["bob@example.com"]}
        snapshot = json.dumps(record, sort_keys=True)
        redact_record(record)
        self.assertEqual(json.dumps(record, sort_keys=True), snapshot)

    def test_output_order_follows_input(self) -> None:
        result = redact_record({"z": 1, "a": 2, "m": 3})
        self.assertEqual(list(result.record), ["z", "a", "m"])

    def test_deterministic_across_calls(self) -> None:
        record = {"b": "bob@x.io", "a": "Bearer q", "password": "p"}
        self.assertEqual(redact_record(record), redact_record(dict(record)))

    def test_to_json_is_compact(self) -> None:
        self.assertEqual(redact_record({"a": 1, "b": "x"}).to_json(), '{"a":1,"b":"x"}')

    def test_nothing_redacted_yields_empty_redactions(self) -> None:
        self.assertEqual(redact_record({"msg": "ok"}).redactions, ())

    def test_redactions_unique_per_path_and_kind(self) -> None:
        result = redact_record({"s": "bob@x.io bob@y.io"})
        self.assertEqual(result.redactions, (Redaction("$.s", KIND_EMAIL),))

    def test_result_is_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            redact_record({}).redactions = ()  # type: ignore[misc]


class TestRedactRecordEdges(unittest.TestCase):
    def test_empty_record(self) -> None:
        self.assertEqual(redact_record({}), RedactionResult({}, ()))

    def test_empty_sensitive_string_left_alone(self) -> None:
        result = redact_record({"password": ""})
        self.assertEqual(result.record, {"password": ""})
        self.assertEqual(result.redactions, ())

    def test_none_under_sensitive_key_left_alone(self) -> None:
        self.assertEqual(redact_record({"token": None}).record, {"token": None})

    def test_empty_containers(self) -> None:
        self.assertEqual(redact_record({"a": [], "b": {}, "c": ()}).record, {"a": [], "b": {}, "c": []})

    def test_empty_list_under_sensitive_key(self) -> None:
        self.assertEqual(redact_record({"tokens": []}).record, {"tokens": []})

    def test_boundary_integers(self) -> None:
        huge = 10**400
        result = redact_record({"big": huge, "neg": -(2**63)})
        self.assertEqual(result.record, {"big": huge, "neg": -(2**63)})

    def test_huge_integer_under_sensitive_key_masked_without_conversion(self) -> None:
        self.assertEqual(redact_record({"secret": 10**400}).record, {"secret": REDACTED})

    def test_boundary_depth_accepted(self) -> None:
        record: dict = {}
        node = record
        for _ in range(MAX_DEPTH - 1):
            node["c"] = {}
            node = node["c"]
        self.assertEqual(redact_record(record).record, record)

    def test_depth_over_limit_rejected(self) -> None:
        record: dict = {}
        node = record
        for _ in range(MAX_DEPTH + 5):
            node["c"] = {}
            node = node["c"]
        with self.assertRaises(LogRedactError):
            redact_record(record)

    def test_cycle_rejected(self) -> None:
        record: dict = {}
        record["self"] = record
        with self.assertRaises(LogRedactError):
            redact_record(record)

    def test_shared_non_cyclic_reference_allowed(self) -> None:
        shared = {"x": 1}
        self.assertEqual(redact_record({"a": shared, "b": shared}).record, {"a": {"x": 1}, "b": {"x": 1}})

    def test_key_collision_after_redaction_rejected(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_record({"bob@x.io": 1, REDACTED: 2})

    def test_error_message_names_path_not_value(self) -> None:
        secret = "hunter2-" + "9" * 6
        with self.assertRaises(TypeError) as ctx:
            redact_record({"outer": {"bad": {1, 2}, "pw": secret}})
        self.assertIn("$.outer.bad", str(ctx.exception))
        self.assertNotIn(secret, str(ctx.exception))


class TestRedactRecordInvalid(unittest.TestCase):
    def test_record_must_be_mapping(self) -> None:
        for bad in (None, [], "x", 3, ("a", 1)):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                redact_record(bad)  # type: ignore[arg-type]

    def test_non_str_top_level_key_rejected(self) -> None:
        with self.assertRaises(TypeError):
            redact_record({1: "x"})  # type: ignore[dict-item]

    def test_non_str_nested_key_rejected(self) -> None:
        with self.assertRaises(TypeError):
            redact_record({"a": {None: "x"}})  # type: ignore[dict-item]

    def test_unsupported_value_type_rejected(self) -> None:
        for bad in (object(), {1, 2}, b"bytes", 1 + 2j):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                redact_record({"v": bad})

    def test_unsupported_value_under_sensitive_key_rejected(self) -> None:
        with self.assertRaises(TypeError):
            redact_record({"password": {1, 2}})

    def test_non_finite_float_rejected(self) -> None:
        for bad in (math.nan, math.inf, -math.inf):
            with self.subTest(bad=bad), self.assertRaises(LogRedactError):
                redact_record({"v": bad})

    def test_non_finite_float_under_sensitive_key_rejected(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_record({"token": math.nan})


class TestRedactJsonLine(unittest.TestCase):
    def test_happy_path(self) -> None:
        result = redact_json_line('{"level":"info","password":"pw","user":"bob@example.com"}')
        self.assertEqual(result.record, {"level": "info", "password": REDACTED, "user": REDACTED})
        self.assertEqual(json.loads(result.to_json()), result.record)

    def test_nested_bearer_in_line(self) -> None:
        result = redact_json_line('{"h":{"auth":"Bearer abc"}}')
        self.assertEqual(result.record, {"h": {"auth": f"Bearer {REDACTED}"}})

    def test_empty_object(self) -> None:
        self.assertEqual(redact_json_line("{}"), RedactionResult({}, ()))

    def test_surrounding_whitespace_accepted(self) -> None:
        self.assertEqual(redact_json_line('  {"a":1}\n').record, {"a": 1})

    def test_malformed_json_rejected(self) -> None:
        for bad in ("", "{", '{"a":}', "not json", "{'a':1}"):
            with self.subTest(bad=bad), self.assertRaises(LogRedactError):
                redact_json_line(bad)

    def test_non_object_json_rejected(self) -> None:
        for bad in ("[]", '"Bearer x"', "1", "null", "true"):
            with self.subTest(bad=bad), self.assertRaises(LogRedactError):
                redact_json_line(bad)

    def test_nan_literal_rejected(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_json_line('{"v":NaN}')

    def test_deeply_nested_json_rejected_cleanly(self) -> None:
        line = "[" * 100000 + "]" * 100000
        with self.assertRaises(LogRedactError):
            redact_json_line('{"a":' + line + "}")

    def test_rejects_non_str(self) -> None:
        for bad in (None, b'{"a":1}', 1, {"a": 1}):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                redact_json_line(bad)  # type: ignore[arg-type]


class TestPublicSurface(unittest.TestCase):
    def test_kinds_constant_is_sorted_and_complete(self) -> None:
        self.assertEqual(KINDS, tuple(sorted(KINDS)))
        self.assertEqual(
            set(KINDS),
            {KIND_API_KEY, KIND_BEARER_TOKEN, KIND_CREDENTIAL, KIND_EMAIL, KIND_SENSITIVE_KEY},
        )

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(LogRedactError, ValueError))


if __name__ == "__main__":
    unittest.main()
