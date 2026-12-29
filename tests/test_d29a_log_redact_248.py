import json
import unittest

from repo_ready.d29a_log_redact_248 import (
    DEFAULT_MAX_DEPTH,
    REDACTED,
    RedactionReport,
    redact_json_line,
    redact_record,
    redact_text,
)

# Credential-shaped literals are assembled at run time so no full token sits in the source.
BEARER = "eyJhbGci" + "OiJIUzI1" + "NiJ9.abc"
AWS_KEY = "AKIA" + "ABCDEFGH" + "IJKLMNOP"
GITHUB_TOKEN = "gh" + "p_" + "a" * 36
SLACK_TOKEN = "xox" + "b-" + "1234567890-abc"
OPENAI_KEY = "s" + "k-" + "a1b2c3d4e5f6g7h8i9j0"
PASSWORD = "hunter2"
EMAIL = "alice.smith@example.com"


class TestRedactText(unittest.TestCase):
    def test_bearer_token_is_redacted_and_scheme_kept(self) -> None:
        self.assertEqual(redact_text(f"Authorization: Bearer {BEARER}"), f"Authorization: Bearer {REDACTED}")

    def test_bearer_scheme_is_case_insensitive_and_keeps_original_case(self) -> None:
        self.assertEqual(redact_text(f"bearer {BEARER}"), f"bearer {REDACTED}")
        self.assertEqual(redact_text(f"BEARER {BEARER}"), f"BEARER {REDACTED}")

    def test_basic_authorization_is_redacted(self) -> None:
        self.assertEqual(redact_text("Basic dXNlcjpwYXNz=="), f"Basic {REDACTED}")

    def test_aws_access_key_id_is_redacted(self) -> None:
        self.assertEqual(redact_text(f"key={AWS_KEY}"), f"key={REDACTED}")

    def test_github_token_is_redacted(self) -> None:
        self.assertEqual(redact_text(f"token {GITHUB_TOKEN} end"), f"token {REDACTED} end")

    def test_slack_token_is_redacted(self) -> None:
        self.assertEqual(redact_text(SLACK_TOKEN), REDACTED)

    def test_openai_style_key_is_redacted(self) -> None:
        self.assertEqual(redact_text(f"sent {OPENAI_KEY}."), f"sent {REDACTED}.")

    def test_token_shape_inside_a_word_is_not_redacted(self) -> None:
        # "task-" must not be taken for an "sk-" key because it is preceded by a word character.
        self.assertEqual(redact_text("task-manager-config-value"), "task-manager-config-value")

    def test_url_password_is_redacted_but_user_and_host_kept(self) -> None:
        self.assertEqual(
            redact_text(f"postgres://app:{PASSWORD}@db:5432/app"),
            f"postgres://app:{REDACTED}@db:5432/app",
        )

    def test_url_without_password_is_unchanged(self) -> None:
        self.assertEqual(redact_text("https://example.org/a"), "https://example.org/a")

    def test_key_value_assignments_are_redacted(self) -> None:
        self.assertEqual(redact_text(f"password={PASSWORD}"), f"password={REDACTED}")
        self.assertEqual(redact_text(f"api_key: {PASSWORD}"), f"api_key: {REDACTED}")
        self.assertEqual(redact_text(f"DB_SECRET={PASSWORD}"), f"DB_SECRET={REDACTED}")
        self.assertEqual(redact_text("access-key=abc123"), f"access-key={REDACTED}")

    def test_quoted_key_value_keeps_quote_characters(self) -> None:
        self.assertEqual(redact_text(f'"password": "{PASSWORD}"'), f'"password": "{REDACTED}"')
        self.assertEqual(redact_text(f"token='{PASSWORD}'"), f"token='{REDACTED}'")

    def test_key_value_stops_at_separator(self) -> None:
        self.assertEqual(redact_text(f"password={PASSWORD}, user=bob"), f"password={REDACTED}, user=bob")

    def test_email_is_redacted(self) -> None:
        self.assertEqual(redact_text(f"user {EMAIL} logged in"), f"user {REDACTED} logged in")

    def test_text_without_secrets_is_unchanged(self) -> None:
        text = "request completed in 35 ms for /api/v1/items"
        self.assertEqual(redact_text(text), text)

    def test_empty_string_is_returned_empty(self) -> None:
        self.assertEqual(redact_text(""), "")

    def test_redaction_is_idempotent(self) -> None:
        text = f"Bearer {BEARER} {EMAIL} password={PASSWORD} {AWS_KEY}"
        once = redact_text(text)
        self.assertEqual(redact_text(once), once)
        self.assertNotIn(BEARER, once)
        self.assertNotIn(EMAIL, once)
        self.assertNotIn(PASSWORD, once)
        self.assertNotIn(AWS_KEY, once)

    def test_non_str_text_raises_type_error(self) -> None:
        for bad in (None, b"password=x", 42, ["password=x"]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                redact_text(bad)  # type: ignore[arg-type]


class TestRedactRecord(unittest.TestCase):
    def test_returns_report_with_redacted_copy(self) -> None:
        report = redact_record({"msg": f"login {EMAIL}", "status": 200})
        self.assertIsInstance(report, RedactionReport)
        self.assertEqual(report.record, {"msg": f"login {REDACTED}", "status": 200})
        self.assertEqual(report.paths, ("msg",))

    def test_input_is_not_mutated(self) -> None:
        record = {"auth": {"token": PASSWORD}, "items": [f"Bearer {BEARER}"]}
        snapshot = json.dumps(record, sort_keys=True)
        redact_record(record)
        self.assertEqual(json.dumps(record, sort_keys=True), snapshot)

    def test_secret_named_key_replaces_any_value_type(self) -> None:
        report = redact_record({"password": "x", "api_key": 12345, "clientSecret": True, "access_token": ["a"]})
        self.assertEqual(
            report.record,
            {"password": REDACTED, "api_key": REDACTED, "clientSecret": REDACTED, "access_token": REDACTED},
        )
        self.assertEqual(report.paths, ("access_token", "api_key", "clientSecret", "password"))

    def test_secret_named_key_with_dict_value_is_replaced_whole(self) -> None:
        report = redact_record({"credentials": {"user": "bob", "pw": "x"}})
        self.assertEqual(report.record, {"credentials": REDACTED})
        self.assertEqual(report.paths, ("credentials",))

    def test_secret_key_matching_is_case_and_separator_insensitive(self) -> None:
        report = redact_record({"X-Api-Key": "a", "Private_Key": "b", "AUTHORIZATION": "c"})
        self.assertEqual(report.record, {"X-Api-Key": REDACTED, "Private_Key": REDACTED, "AUTHORIZATION": REDACTED})

    def test_none_under_secret_key_is_kept_and_not_reported(self) -> None:
        report = redact_record({"password": None})
        self.assertEqual(report.record, {"password": None})
        self.assertEqual(report.paths, ())

    def test_nested_paths_use_dots_and_indexes(self) -> None:
        report = redact_record({"a": {"b": [{"c": f"Bearer {BEARER}"}, "ok"]}, "d": f"{EMAIL}"})
        self.assertEqual(report.paths, ("a.b[0].c", "d"))
        self.assertEqual(report.record["a"]["b"][0]["c"], f"Bearer {REDACTED}")
        self.assertEqual(report.record["a"]["b"][1], "ok")

    def test_tuples_are_treated_as_lists(self) -> None:
        report = redact_record({"items": (EMAIL, "x")})
        self.assertEqual(report.record, {"items": [REDACTED, "x"]})

    def test_paths_are_sorted_and_unique(self) -> None:
        report = redact_record({"z": EMAIL, "a": [EMAIL, EMAIL], "m": {"n": EMAIL}})
        self.assertEqual(report.paths, ("a[0]", "a[1]", "m.n", "z"))

    def test_output_keys_are_sorted(self) -> None:
        report = redact_record({"b": 1, "a": {"d": 2, "c": 3}})
        self.assertEqual(list(report.record), ["a", "b"])
        self.assertEqual(list(report.record["a"]), ["c", "d"])

    def test_empty_record_gives_empty_report(self) -> None:
        report = redact_record({})
        self.assertEqual(report.record, {})
        self.assertEqual(report.paths, ())

    def test_scalars_pass_through(self) -> None:
        values = {"n": None, "b": False, "i": -(10**30), "f": 1.5, "s": "", "l": []}
        self.assertEqual(redact_record(values).record, values)

    def test_huge_integer_is_accepted_without_float_conversion(self) -> None:
        big = 10**400
        self.assertEqual(redact_record({"n": big}).record, {"n": big})

    def test_non_mapping_record_raises_type_error(self) -> None:
        for bad in (None, [], "x", 3, ("a", 1)):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                redact_record(bad)  # type: ignore[arg-type]

    def test_non_str_key_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            redact_record({1: "x"})  # type: ignore[dict-item]
        with self.assertRaises(TypeError):
            redact_record({"outer": {(1, 2): "x"}})  # type: ignore[dict-item]

    def test_unsupported_value_type_raises_type_error(self) -> None:
        for bad in (set(), {1}, b"bytes", object()):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                redact_record({"v": [bad]})  # type: ignore[dict-item]

    def test_object_inside_list_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            redact_record({"v": [object()]})  # type: ignore[list-item]

    def test_nested_lists_are_walked_not_rejected(self) -> None:
        self.assertEqual(redact_record({"v": [[EMAIL]]}).paths, ("v[0][0]",))

    def test_non_finite_float_raises_value_error(self) -> None:
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                redact_record({"f": bad})

    def test_depth_limit_counts_root_as_level_one(self) -> None:
        self.assertEqual(redact_record({"a": {"b": 1}}, max_depth=2).record, {"a": {"b": 1}})
        with self.assertRaises(ValueError):
            redact_record({"a": {"b": 1}}, max_depth=1)

    def test_depth_limit_applies_to_lists(self) -> None:
        self.assertEqual(redact_record({"a": [[1]]}, max_depth=3).record, {"a": [[1]]})
        with self.assertRaises(ValueError):
            redact_record({"a": [[1]]}, max_depth=2)

    def test_default_max_depth_is_enforced(self) -> None:
        deep: object = "leaf"
        for _ in range(DEFAULT_MAX_DEPTH):
            deep = {"x": deep}
        with self.assertRaises(ValueError):
            redact_record({"root": deep})  # root adds one level beyond the default

    def test_self_referencing_structure_raises_value_error(self) -> None:
        cyclic: list[object] = []
        cyclic.append(cyclic)
        with self.assertRaises(ValueError):
            redact_record({"v": cyclic})  # type: ignore[dict-item]

    def test_invalid_max_depth_raises(self) -> None:
        for bad in (True, 1.0, "2", None):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                redact_record({}, max_depth=bad)  # type: ignore[arg-type]
        for bad in (0, -1):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                redact_record({}, max_depth=bad)

    def test_report_is_frozen(self) -> None:
        report = redact_record({})
        with self.assertRaises(AttributeError):
            report.paths = ()  # type: ignore[misc]


class TestRedactJsonLine(unittest.TestCase):
    def test_redacts_and_serialises_with_sorted_compact_keys(self) -> None:
        line = json.dumps({"msg": f"user {EMAIL}", "level": "info", "auth": {"api_key": PASSWORD}})
        self.assertEqual(
            redact_json_line(line),
            '{"auth":{"api_key":"[REDACTED]"},"level":"info","msg":"user [REDACTED]"}',
        )

    def test_output_is_deterministic_for_reordered_input(self) -> None:
        a = '{"x": 1, "y": {"b": 2, "a": "Bearer ' + BEARER + '"}}'
        b = '{"y": {"a": "Bearer ' + BEARER + '", "b": 2}, "x": 1}'
        self.assertEqual(redact_json_line(a), redact_json_line(b))

    def test_non_ascii_text_is_kept_unescaped(self) -> None:
        self.assertEqual(redact_json_line('{"m": "café"}'), '{"m":"café"}')

    def test_empty_object_line(self) -> None:
        self.assertEqual(redact_json_line("{}"), "{}")

    def test_non_str_line_raises_type_error(self) -> None:
        for bad in (None, b"{}", 1, {"a": 1}):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                redact_json_line(bad)  # type: ignore[arg-type]

    def test_empty_or_blank_line_raises_value_error(self) -> None:
        for bad in ("", "   \n"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                redact_json_line(bad)

    def test_malformed_json_raises_value_error(self) -> None:
        for bad in ('{"a": ', "not json", '{"a": 1} trailing'):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                redact_json_line(bad)

    def test_non_object_top_level_raises_value_error(self) -> None:
        for bad in ("[1, 2]", '"text"', "42", "null", "true"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                redact_json_line(bad)

    def test_non_finite_constants_raise_value_error(self) -> None:
        for bad in ('{"a": NaN}', '{"a": Infinity}', '{"a": -Infinity}'):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                redact_json_line(bad)

    def test_max_depth_is_forwarded(self) -> None:
        with self.assertRaises(ValueError):
            redact_json_line('{"a": {"b": 1}}', max_depth=1)
        with self.assertRaises(TypeError):
            redact_json_line("{}", max_depth="3")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
