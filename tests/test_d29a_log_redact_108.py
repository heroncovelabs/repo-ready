import dataclasses
import json
import unittest

from repo_ready.d29a_log_redact_108 import (
    MAX_DEPTH,
    REDACTED,
    LogRedactError,
    RedactionHit,
    RedactionResult,
    redact_json_line,
    redact_record,
    redact_text,
)

# Token-shaped values are assembled at run time so no literal credential appears in the source.
GH_TOKEN = "gh" + "p_" + "a" * 36
AWS_KEY = "AK" + "IA" + "B" * 16
SLACK_TOKEN = "xox" + "b-" + "1" * 12
SK_KEY = "s" + "k-" + "Z" * 20
PEM_HEADER = "-----BEGIN " + "RSA PRIVATE KEY-----"
PEM_FOOTER = "-----END " + "RSA PRIVATE KEY-----"


class TestRedactText(unittest.TestCase):
    def test_empty_string_is_unchanged(self) -> None:
        self.assertEqual(redact_text(""), "")

    def test_plain_text_is_unchanged(self) -> None:
        self.assertEqual(redact_text("request finished in 12 ms"), "request finished in 12 ms")

    def test_bearer_token_is_redacted_keeping_scheme(self) -> None:
        self.assertEqual(redact_text("auth Bearer abc.def-ghi_jkl~mno+pqr/stu=="), f"auth Bearer {REDACTED}")

    def test_bearer_scheme_is_case_insensitive(self) -> None:
        self.assertEqual(redact_text("bearer abc123"), f"Bearer {REDACTED}")

    def test_bearer_without_token_is_unchanged(self) -> None:
        self.assertEqual(redact_text("Bearer"), "Bearer")

    def test_authorization_header_value_is_redacted(self) -> None:
        self.assertEqual(redact_text("Authorization: Basic dXNlcjpwYXNz"), f"Authorization: {REDACTED}")

    def test_authorization_header_with_equals_is_redacted(self) -> None:
        self.assertEqual(redact_text('authorization="xyz123"'), f'authorization="{REDACTED}"')

    def test_github_token_is_redacted(self) -> None:
        self.assertEqual(redact_text(f"used {GH_TOKEN} today"), f"used {REDACTED} today")

    def test_aws_access_key_id_is_redacted(self) -> None:
        self.assertEqual(redact_text(f"key={AWS_KEY}"), f"key={REDACTED}")

    def test_slack_token_is_redacted(self) -> None:
        self.assertEqual(redact_text(SLACK_TOKEN), REDACTED)

    def test_sk_api_key_is_redacted(self) -> None:
        self.assertEqual(redact_text(f"sent {SK_KEY}."), f"sent {REDACTED}.")

    def test_short_sk_prefix_is_not_a_key(self) -> None:
        self.assertEqual(redact_text("task-1 and sk-short"), "task-1 and sk-short")

    def test_key_value_assignment_keeps_key(self) -> None:
        self.assertEqual(redact_text("api_key=abc123 status=ok"), f"api_key={REDACTED} status=ok")

    def test_json_style_assignment_keeps_quotes(self) -> None:
        self.assertEqual(redact_text('{"password": "hunter2"}'), f'{{"password": "{REDACTED}"}}')

    def test_hyphenated_and_prefixed_key_names_are_redacted(self) -> None:
        self.assertEqual(redact_text("x-api-key: k1 client-secret=s2"), f"x-api-key: {REDACTED} client-secret={REDACTED}")

    def test_url_password_is_redacted_but_user_kept(self) -> None:
        self.assertEqual(
            redact_text("connect https://svc:p4ss@db.example.org/x"),
            f"connect https://svc:{REDACTED}@db.example.org/x",
        )

    def test_email_is_redacted(self) -> None:
        self.assertEqual(redact_text("mail jane.doe+ops@example.co.uk now"), f"mail {REDACTED} now")

    def test_two_emails_are_both_redacted(self) -> None:
        self.assertEqual(redact_text("a@b.io, c@d.io"), f"{REDACTED}, {REDACTED}")

    def test_private_key_block_is_redacted_completely(self) -> None:
        text = f"before\n{PEM_HEADER}\nMIIBOgIBAAJ\n{PEM_FOOTER}\nafter"
        self.assertEqual(redact_text(text), f"before\n{REDACTED}\nafter")

    def test_truncated_private_key_block_is_redacted_to_end(self) -> None:
        self.assertEqual(redact_text(f"x {PEM_HEADER}\nabc"), f"x {REDACTED}")

    def test_redaction_is_idempotent(self) -> None:
        text = f"Bearer tok123 {GH_TOKEN} u@x.io password=pw url://a:b@c"
        once = redact_text(text)
        self.assertEqual(redact_text(once), once)

    def test_redaction_is_deterministic(self) -> None:
        text = f"{GH_TOKEN} u@x.io"
        self.assertEqual(redact_text(text), redact_text(text))

    def test_non_string_text_is_type_error(self) -> None:
        for bad in (None, b"Bearer abc", 42, ["Bearer abc"]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                redact_text(bad)  # type: ignore[arg-type]


class TestRedactRecord(unittest.TestCase):
    def test_empty_record_gives_empty_result(self) -> None:
        result = redact_record({})
        self.assertEqual(result.record, {})
        self.assertEqual(result.hits, ())
        self.assertFalse(result.redacted)

    def test_clean_record_is_unchanged(self) -> None:
        record = {"level": "info", "count": 3, "ok": True, "ratio": 0.5, "missing": None}
        result = redact_record(record)
        self.assertEqual(result.record, record)
        self.assertFalse(result.redacted)

    def test_input_is_not_mutated(self) -> None:
        record = {"token": "abc", "nested": {"msg": "Bearer xyz"}}
        snapshot = json.dumps(record, sort_keys=True)
        redact_record(record)
        self.assertEqual(json.dumps(record, sort_keys=True), snapshot)

    def test_secret_named_key_value_is_replaced(self) -> None:
        result = redact_record({"password": "hunter2", "user": "ann"})
        self.assertEqual(result.record, {"password": REDACTED, "user": "ann"})

    def test_secret_key_matching_ignores_case_and_separators(self) -> None:
        result = redact_record({"X-Api-Key": "a", "clientSecret": "b", "Access_Token": "c"})
        self.assertEqual(result.record, {"X-Api-Key": REDACTED, "clientSecret": REDACTED, "Access_Token": REDACTED})

    def test_secret_key_with_none_stays_none(self) -> None:
        self.assertEqual(redact_record({"token": None}).record, {"token": None})

    def test_secret_key_with_number_or_bool_is_replaced(self) -> None:
        self.assertEqual(redact_record({"password": 1234, "secret": False}).record, {"password": REDACTED, "secret": REDACTED})

    def test_secret_key_with_container_redacts_every_scalar_inside(self) -> None:
        result = redact_record({"tokens": ["a", 7, None, {"inner": "b"}]})
        self.assertEqual(result.record, {"tokens": [REDACTED, REDACTED, None, {"inner": REDACTED}]})

    def test_nested_objects_and_lists_are_redacted(self) -> None:
        record = {"event": {"items": [{"msg": f"Bearer t0k"}, {"msg": "ok"}]}}
        result = redact_record(record)
        self.assertEqual(result.record, {"event": {"items": [{"msg": f"Bearer {REDACTED}"}, {"msg": "ok"}]}})

    def test_tuple_becomes_list(self) -> None:
        self.assertEqual(redact_record({"a": ("x", "y")}).record, {"a": ["x", "y"]})

    def test_key_order_is_preserved(self) -> None:
        result = redact_record({"z": 1, "a": "x", "m": 2})
        self.assertEqual(list(result.record), ["z", "a", "m"])

    def test_hits_are_sorted_and_counted(self) -> None:
        record = {"b": "u1@x.io u2@x.io", "a": f"{GH_TOKEN}", "c": {"password": "p"}}
        result = redact_record(record)
        self.assertEqual(
            result.hits,
            (
                RedactionHit("/a", "github-token", 1),
                RedactionHit("/b", "email", 2),
                RedactionHit("/c/password", "sensitive-key", 1),
            ),
        )
        self.assertTrue(result.redacted)

    def test_hit_paths_escape_json_pointer_characters(self) -> None:
        result = redact_record({"a/b": {"c~d": "Bearer x1"}})
        self.assertEqual(result.hits, (RedactionHit("/a~1b/c~0d", "bearer-token", 1),))

    def test_hit_paths_include_list_indexes(self) -> None:
        result = redact_record({"items": ["ok", "Bearer q1"]})
        self.assertEqual(result.hits, (RedactionHit("/items/1", "bearer-token", 1),))

    def test_to_json_is_sorted_and_compact(self) -> None:
        result = redact_record({"b": 1, "a": {"token": "x"}})
        self.assertEqual(result.to_json(), '{"a":{"token":"[REDACTED]"},"b":1}')

    def test_to_json_is_deterministic(self) -> None:
        record = {"msg": f"{GH_TOKEN}", "n": 1}
        self.assertEqual(redact_record(record).to_json(), redact_record(record).to_json())

    def test_non_mapping_record_is_type_error(self) -> None:
        for bad in ([], "password=x", None, 3, [("a", 1)]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                redact_record(bad)  # type: ignore[arg-type]

    def test_non_string_key_is_log_error(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_record({1: "x"})  # type: ignore[dict-item]

    def test_nested_non_string_key_is_log_error(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_record({"a": {(1, 2): "x"}})  # type: ignore[dict-item]

    def test_nan_is_log_error(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_record({"ratio": float("nan")})

    def test_infinite_float_is_log_error(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_record({"ratio": [float("inf")]})

    def test_integer_at_int64_boundaries_is_accepted(self) -> None:
        record = {"lo": -(2**63), "hi": 2**63 - 1}
        self.assertEqual(redact_record(record).record, record)

    def test_integer_past_int64_boundary_is_log_error(self) -> None:
        for bad in (2**63, -(2**63) - 1, 10**400):
            with self.subTest(bad=bad), self.assertRaises(LogRedactError):
                redact_record({"n": bad})

    def test_unsupported_value_types_are_log_error(self) -> None:
        for bad in (set(), {1}, b"bytes", object(), lambda: 1):
            with self.subTest(bad=bad), self.assertRaises(LogRedactError):
                redact_record({"v": bad})

    def test_unhashable_list_value_is_accepted(self) -> None:
        self.assertEqual(redact_record({"v": [[1], {"k": []}]}).record, {"v": [[1], {"k": []}]})

    def test_depth_limit_accepts_boundary(self) -> None:
        record: dict = {}
        node = record
        for _ in range(MAX_DEPTH - 1):
            node["n"] = {}
            node = node["n"]
        redact_record(record)

    def test_depth_over_limit_is_log_error(self) -> None:
        record: dict = {}
        node = record
        for _ in range(MAX_DEPTH + 5):
            node["n"] = {}
            node = node["n"]
        with self.assertRaises(LogRedactError):
            redact_record(record)

    def test_deep_list_over_limit_is_log_error(self) -> None:
        value: list = []
        for _ in range(MAX_DEPTH + 5):
            value = [value]
        with self.assertRaises(LogRedactError):
            redact_record({"v": value})


class TestRedactJsonLine(unittest.TestCase):
    def test_valid_line_is_redacted(self) -> None:
        line = json.dumps({"msg": "Bearer abc", "user": "a@b.io"})
        result = redact_json_line(line)
        self.assertEqual(result.record, {"msg": f"Bearer {REDACTED}", "user": REDACTED})

    def test_empty_object_line(self) -> None:
        self.assertEqual(redact_json_line("{}").record, {})

    def test_empty_line_is_log_error(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_json_line("")

    def test_invalid_json_is_log_error(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_json_line('{"a": ')

    def test_non_object_json_is_log_error(self) -> None:
        for bad in ("[]", '"text"', "12", "null", "true"):
            with self.subTest(bad=bad), self.assertRaises(LogRedactError):
                redact_json_line(bad)

    def test_nan_constant_is_log_error(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_json_line('{"v": NaN}')

    def test_infinity_constant_is_log_error(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_json_line('{"v": -Infinity}')

    def test_duplicate_key_is_log_error(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_json_line('{"a": 1, "a": 2}')

    def test_oversized_integer_line_is_log_error(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_json_line('{"n": ' + "9" * 5000 + "}")

    def test_non_string_line_is_type_error(self) -> None:
        for bad in (None, b"{}", 5, {"a": 1}):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                redact_json_line(bad)  # type: ignore[arg-type]


class TestRedactionHit(unittest.TestCase):
    def test_valid_hit(self) -> None:
        hit = RedactionHit("/a", "email", 2)
        self.assertEqual((hit.path, hit.rule, hit.count), ("/a", "email", 2))

    def test_hit_is_frozen(self) -> None:
        hit = RedactionHit("/a", "email", 1)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            hit.count = 5  # type: ignore[misc]

    def test_hit_rejects_non_string_path(self) -> None:
        with self.assertRaises(TypeError):
            RedactionHit(["/a"], "email", 1)  # type: ignore[arg-type]

    def test_hit_rejects_non_string_rule(self) -> None:
        with self.assertRaises(TypeError):
            RedactionHit("/a", None, 1)  # type: ignore[arg-type]

    def test_hit_rejects_zero_or_negative_count(self) -> None:
        for bad in (0, -1):
            with self.subTest(bad=bad), self.assertRaises(LogRedactError):
                RedactionHit("/a", "email", bad)

    def test_hit_rejects_bool_or_float_count(self) -> None:
        for bad in (True, 1.0, "1"):
            with self.subTest(bad=bad), self.assertRaises(LogRedactError):
                RedactionHit("/a", "email", bad)  # type: ignore[arg-type]


class TestRedactionResult(unittest.TestCase):
    def test_default_hits_is_empty_tuple(self) -> None:
        result = RedactionResult(record={"a": 1})
        self.assertEqual(result.hits, ())
        self.assertFalse(result.redacted)

    def test_result_is_frozen(self) -> None:
        result = RedactionResult(record={})
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.record = {"a": 1}  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
