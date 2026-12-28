import json
import unittest
from collections import OrderedDict

from repo_ready.d28f_log_redact_118 import (
    MAX_DEPTH,
    REDACTED,
    Redaction,
    RedactionResult,
    is_secret_key,
    redact_json_log_line,
    redact_log_record,
    redact_text,
)

# Credential-shaped values are assembled at run time so no literal token sits in source.
AWS_KEY = "AKIA" + "Z" * 16
GH_TOKEN = "ghp" + "_" + "a" * 24
SLACK_TOKEN = "xoxb" + "-" + "1" * 12
SK_KEY = "sk" + "-" + "b" * 20


class TestRedactText(unittest.TestCase):
    def test_bearer_token_is_redacted(self) -> None:
        self.assertEqual(redact_text("sent Bearer abc.def-ghi_jkl== upstream"), f"sent Bearer {REDACTED} upstream")

    def test_bearer_is_case_insensitive(self) -> None:
        self.assertEqual(redact_text("bearer xyz"), f"Bearer {REDACTED}")

    def test_authorization_header_is_redacted_whole(self) -> None:
        self.assertEqual(redact_text("Authorization: Bearer abc123"), f"Authorization: {REDACTED}")

    def test_credential_assignment_keeps_key(self) -> None:
        self.assertEqual(redact_text("api_key=hunter22 next"), f"api_key={REDACTED} next")

    def test_credential_assignment_with_dash_and_colon(self) -> None:
        self.assertEqual(redact_text("x-api-key: s3cr3tvalue"), f"x-api-key: {REDACTED}")

    def test_json_style_assignment_keeps_quotes(self) -> None:
        self.assertEqual(redact_text('{"password": "hunter2"}'), f'{{"password": "{REDACTED}"}}')

    def test_password_spelling_variants(self) -> None:
        self.assertEqual(redact_text("passwd=x1"), f"passwd={REDACTED}")
        self.assertEqual(redact_text("password=x2"), f"password={REDACTED}")

    def test_plural_tokens_key_is_not_an_assignment(self) -> None:
        self.assertEqual(redact_text("max_tokens=100"), "max_tokens=100")

    def test_url_password_is_redacted_user_kept(self) -> None:
        self.assertEqual(
            redact_text("connect https://alice:pw123@db.example.com/x"),
            f"connect https://alice:{REDACTED}@db.example.com/x",
        )

    def test_token_shapes_are_redacted(self) -> None:
        text = f"{AWS_KEY} {GH_TOKEN} {SLACK_TOKEN} {SK_KEY}"
        self.assertEqual(redact_text(text), " ".join([REDACTED] * 4))

    def test_email_is_redacted(self) -> None:
        self.assertEqual(redact_text("mail bob.smith+x@corp.example.org now"), f"mail {REDACTED} now")

    def test_plain_text_is_unchanged(self) -> None:
        self.assertEqual(redact_text("GET /health 200 in 3ms"), "GET /health 200 in 3ms")

    def test_empty_string_is_unchanged(self) -> None:
        self.assertEqual(redact_text(""), "")

    def test_redaction_is_idempotent(self) -> None:
        once = redact_text("api_key=abc Bearer tok alice@example.com")
        self.assertEqual(redact_text(once), once)

    def test_non_string_text_raises_type_error(self) -> None:
        for bad in (None, b"bytes", 12, ["x"]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                redact_text(bad)  # type: ignore[arg-type]


class TestIsSecretKey(unittest.TestCase):
    def test_secret_names_match(self) -> None:
        for key in ("apiKey", "API_KEY", "Authorization", "access_token", "refresh-token", "clientSecret", "DB_PASSWORD", "credentials"):
            with self.subTest(key=key):
                self.assertTrue(is_secret_key(key))

    def test_ordinary_names_do_not_match(self) -> None:
        for key in ("message", "level", "user_id", "status", "path", ""):
            with self.subTest(key=key):
                self.assertFalse(is_secret_key(key))

    def test_non_string_key_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            is_secret_key(None)  # type: ignore[arg-type]


class TestRedactLogRecord(unittest.TestCase):
    def test_happy_path_redacts_strings_and_keeps_others(self) -> None:
        result = redact_log_record({"level": "info", "msg": "login bob@example.com", "status": 200, "ok": True})
        self.assertEqual(result.record, {"level": "info", "msg": f"login {REDACTED}", "status": 200, "ok": True})
        self.assertEqual(result.redactions, (Redaction("/msg", "email-address"),))

    def test_secret_key_value_is_replaced(self) -> None:
        result = redact_log_record({"apiKey": "abcdef", "count": 3})
        self.assertEqual(result.record, {"apiKey": REDACTED, "count": 3})
        self.assertEqual(result.redactions, (Redaction("/apiKey", "secret-key"),))

    def test_secret_key_numeric_value_is_replaced(self) -> None:
        result = redact_log_record({"pin_token": 123456})
        self.assertEqual(result.record, {"pin_token": REDACTED})

    def test_secret_key_none_and_bool_are_kept(self) -> None:
        result = redact_log_record({"token": None, "password_set": True})
        self.assertEqual(result.record, {"token": None, "password_set": True})
        self.assertEqual(result.redactions, ())

    def test_empty_secret_string_is_kept(self) -> None:
        self.assertEqual(redact_log_record({"token": ""}).record, {"token": ""})

    def test_nested_containers_and_pointer_paths(self) -> None:
        record = {"req": {"headers": {"Authorization": "Bearer t0k"}, "urls": ["https://u:p@h.io", "ok"]}}
        result = redact_log_record(record)
        self.assertEqual(
            result.record,
            {"req": {"headers": {"Authorization": REDACTED}, "urls": [f"https://u:{REDACTED}@h.io", "ok"]}},
        )
        self.assertEqual(
            result.redactions,
            (
                Redaction("/req/headers/Authorization", "secret-key"),
                Redaction("/req/urls/0", "url-credentials"),
            ),
        )

    def test_tuple_is_rendered_as_list(self) -> None:
        self.assertEqual(redact_log_record({"xs": (1, "a")}).record, {"xs": [1, "a"]})

    def test_secret_key_with_container_value_walks_inside(self) -> None:
        result = redact_log_record({"secrets": {"inner": "mail a@b.io", "n": 5}})
        self.assertEqual(result.record, {"secrets": {"inner": f"mail {REDACTED}", "n": 5}})

    def test_pointer_escapes_slash_and_tilde(self) -> None:
        result = redact_log_record({"a/b": {"c~d": "x@y.io"}})
        self.assertEqual(result.redactions, (Redaction("/a~1b/c~0d", "email-address"),))

    def test_input_is_not_mutated(self) -> None:
        record = {"token": "abc", "nested": {"msg": "bob@example.com"}}
        before = json.dumps(record, sort_keys=True)
        redact_log_record(record)
        self.assertEqual(json.dumps(record, sort_keys=True), before)

    def test_empty_record(self) -> None:
        result = redact_log_record({})
        self.assertEqual(result, RedactionResult(record={}, redactions=()))

    def test_ordinary_mapping_types_are_accepted(self) -> None:
        self.assertEqual(redact_log_record(OrderedDict(a=1)).record, {"a": 1})

    def test_redactions_are_sorted_and_unique(self) -> None:
        record = {"z": "a@b.io", "a": "c@d.io", "m": ["x@y.io", "Bearer q"]}
        result = redact_log_record(record)
        paths = [(r.path, r.rule) for r in result.redactions]
        self.assertEqual(paths, sorted(paths))
        self.assertEqual(len(paths), len(set(paths)))

    def test_same_rule_on_same_path_reported_once(self) -> None:
        result = redact_log_record({"msg": "a@b.io and c@d.io"})
        self.assertEqual(result.redactions, (Redaction("/msg", "email-address"),))

    def test_deterministic_output(self) -> None:
        record = {"b": "Bearer x", "a": {"token": "t"}}
        self.assertEqual(redact_log_record(record), redact_log_record(record))

    def test_non_mapping_record_raises_type_error(self) -> None:
        for bad in (None, [], "text", 3, ("a", 1)):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                redact_log_record(bad)  # type: ignore[arg-type]

    def test_non_string_key_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            redact_log_record({1: "x"})  # type: ignore[dict-item]

    def test_unsupported_value_type_raises_type_error(self) -> None:
        for bad in (object(), {1, 2}, b"raw"):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                redact_log_record({"v": bad})  # type: ignore[dict-item]

    def test_unsupported_value_inside_list_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            redact_log_record({"v": [["ok"], {"x"}]})  # type: ignore[list-item]

    def test_non_finite_float_raises_value_error(self) -> None:
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                redact_log_record({"v": bad})

    def test_non_finite_float_under_secret_key_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            redact_log_record({"token": float("nan")})

    def test_huge_int_is_accepted_without_conversion(self) -> None:
        big = 10 ** 400
        self.assertEqual(redact_log_record({"n": big}).record, {"n": big})

    def test_cycle_raises_value_error(self) -> None:
        record: dict = {}
        record["self"] = record
        with self.assertRaises(ValueError):
            redact_log_record(record)

    def test_shared_reference_is_not_a_cycle(self) -> None:
        shared = {"x": "1"}
        self.assertEqual(redact_log_record({"a": shared, "b": shared}).record, {"a": {"x": "1"}, "b": {"x": "1"}})

    def test_depth_limit_boundary(self) -> None:
        ok: object = "leaf"
        for _ in range(MAX_DEPTH - 1):
            ok = {"n": ok}
        self.assertIsInstance(redact_log_record({"root": ok}).record, dict)
        too_deep: object = "leaf"
        for _ in range(MAX_DEPTH + 1):
            too_deep = {"n": too_deep}
        with self.assertRaises(ValueError):
            redact_log_record({"root": too_deep})


class TestRedactJsonLogLine(unittest.TestCase):
    def test_happy_path(self) -> None:
        line = json.dumps({"msg": "Bearer abc", "password": "pw"})
        result = redact_json_log_line(line)
        self.assertEqual(result.record, {"msg": f"Bearer {REDACTED}", "password": REDACTED})
        self.assertEqual(
            result.to_json(),
            json.dumps({"msg": f"Bearer {REDACTED}", "password": REDACTED}, sort_keys=True, separators=(",", ":"), ensure_ascii=False),
        )

    def test_to_json_sorts_keys_compactly(self) -> None:
        self.assertEqual(redact_json_log_line('{"b": 1, "a": "x"}').to_json(), '{"a":"x","b":1}')

    def test_invalid_json_raises_value_error(self) -> None:
        for bad in ("", "{", "not json", '{"a": NaN}'):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                redact_json_log_line(bad)

    def test_non_object_json_raises_value_error(self) -> None:
        for bad in ("[1, 2]", '"text"', "3", "null"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                redact_json_log_line(bad)

    def test_non_string_line_raises_type_error(self) -> None:
        for bad in (None, b"{}", {}):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                redact_json_log_line(bad)  # type: ignore[arg-type]


class TestResultTypes(unittest.TestCase):
    def test_redaction_rejects_wrong_field_types(self) -> None:
        with self.assertRaises(TypeError):
            Redaction(path=1, rule="x")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            Redaction(path="/a", rule=None)  # type: ignore[arg-type]

    def test_result_rejects_wrong_field_types(self) -> None:
        with self.assertRaises(TypeError):
            RedactionResult(record=[], redactions=())  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            RedactionResult(record={}, redactions=[])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            RedactionResult(record={}, redactions=("not-a-redaction",))  # type: ignore[arg-type]

    def test_result_is_frozen(self) -> None:
        result = RedactionResult(record={}, redactions=())
        with self.assertRaises(AttributeError):
            result.record = {"a": 1}  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
