import json
import unittest

from repo_ready.d30a_log_redact_038 import (
    MAX_DEPTH,
    REDACTED,
    LogRedactError,
    RedactedRecord,
    RedactionFinding,
    redact_json_line,
    redact_log_record,
    redact_text,
)

# Credential-shaped literals are assembled at run time so no full token sits in the source.
BEARER = "Bearer " + "abc.DEF-123_xyz~+/=="
SK_KEY = "sk" + "-" + "a1B2c3D4e5F6g7H8i9J0"
AWS_KEY = "AKIA" + "ABCDEFGHIJKLMNOP"
GITHUB_TOKEN = "gh" + "p_" + "a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6q7R8"
SLACK_TOKEN = "xox" + "b-" + "1234567890-abcdefgh"
PRIVATE_KEY = "-----BEGIN RSA " + "PRIVATE KEY-----\nMIIBOgIBAAJBAK\n-----END RSA " + "PRIVATE KEY-----"


class RedactTextHappyPathTests(unittest.TestCase):
    def test_bearer_token_is_redacted_and_scheme_kept(self) -> None:
        self.assertEqual(redact_text("Authorization: " + BEARER), "Authorization: Bearer " + REDACTED)

    def test_bearer_scheme_is_case_insensitive(self) -> None:
        self.assertEqual(redact_text("bearer abc123"), "bearer " + REDACTED)

    def test_url_password_is_redacted_user_and_host_kept(self) -> None:
        self.assertEqual(
            redact_text("connect postgres://app:s3cret@db.local/prod"),
            "connect postgres://app:" + REDACTED + "@db.local/prod",
        )

    def test_known_token_shapes_are_redacted(self) -> None:
        for token in (SK_KEY, AWS_KEY, GITHUB_TOKEN, SLACK_TOKEN):
            with self.subTest(token=token[:6]):
                self.assertEqual(redact_text("key " + token + " end"), "key " + REDACTED + " end")

    def test_private_key_block_is_redacted_entirely(self) -> None:
        self.assertEqual(redact_text("before\n" + PRIVATE_KEY + "\nafter"), "before\n" + REDACTED + "\nafter")

    def test_unterminated_private_key_header_is_redacted(self) -> None:
        self.assertEqual(redact_text("-----BEGIN " + "PRIVATE KEY-----tail"), REDACTED + "tail")

    def test_secret_assignments_keep_key_and_redact_value(self) -> None:
        self.assertEqual(redact_text("api_key=abc123"), "api_key=" + REDACTED)
        self.assertEqual(redact_text("password: hunter2"), "password: " + REDACTED)
        self.assertEqual(redact_text("client-secret = xyz"), "client-secret = " + REDACTED)

    def test_quoted_assignment_keeps_quotes(self) -> None:
        self.assertEqual(redact_text('token: "abc-def"'), 'token: "' + REDACTED + '"')

    def test_email_is_redacted(self) -> None:
        self.assertEqual(redact_text("user jane.doe+ops@example.co.uk logged in"), "user " + REDACTED + " logged in")

    def test_plain_text_is_unchanged(self) -> None:
        text = "request 42 finished in 12ms for task-name"
        self.assertEqual(redact_text(text), text)

    def test_redaction_is_idempotent(self) -> None:
        once = redact_text("Bearer abc user a@b.io password=pw")
        self.assertEqual(redact_text(once), once)


class RedactTextEdgeTests(unittest.TestCase):
    def test_empty_string_returns_empty_string(self) -> None:
        self.assertEqual(redact_text(""), "")

    def test_bearer_without_token_is_left_alone(self) -> None:
        self.assertEqual(redact_text("Bearer "), "Bearer ")

    def test_word_containing_sk_prefix_is_not_a_token(self) -> None:
        text = "task-" + "a1B2c3D4e5F6g7H8i9J0"
        self.assertEqual(redact_text(text), text)

    def test_short_token_shape_is_not_redacted(self) -> None:
        text = "sk" + "-short"
        self.assertEqual(redact_text(text), text)

    def test_multiple_secrets_in_one_string_are_all_redacted(self) -> None:
        text = "a@b.io " + BEARER + " " + SK_KEY
        self.assertEqual(redact_text(text), REDACTED + " Bearer " + REDACTED + " " + REDACTED)

    def test_redacted_marker_is_not_redacted_again(self) -> None:
        self.assertEqual(redact_text("password=" + REDACTED), "password=" + REDACTED)

    def test_non_string_text_raises_type_error(self) -> None:
        for bad in (None, b"bytes", 5, ["a"]):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    redact_text(bad)  # type: ignore[arg-type]


class RedactRecordTests(unittest.TestCase):
    def test_nested_values_are_redacted_with_paths(self) -> None:
        result = redact_log_record(
            {
                "event": "login",
                "auth": {"password": "hunter2", "user": "jane@example.com"},
                "headers": [BEARER, "ok"],
            }
        )
        self.assertEqual(
            result.record,
            {
                "event": "login",
                "auth": {"password": REDACTED, "user": REDACTED},
                "headers": ["Bearer " + REDACTED, "ok"],
            },
        )
        self.assertEqual(
            result.findings,
            (
                RedactionFinding("$.auth.password", "secret-key", 1),
                RedactionFinding("$.auth.user", "email", 1),
                RedactionFinding("$.headers[0]", "bearer-token", 1),
            ),
        )

    def test_input_record_is_not_modified(self) -> None:
        record = {"token": "abc", "nested": {"email": "a@b.io"}}
        redact_log_record(record)
        self.assertEqual(record, {"token": "abc", "nested": {"email": "a@b.io"}})

    def test_empty_record_gives_empty_result(self) -> None:
        self.assertEqual(redact_log_record({}), RedactedRecord(record={}, findings=()))

    def test_clean_record_has_no_findings(self) -> None:
        result = redact_log_record({"level": "info", "count": 3, "ok": True, "x": None})
        self.assertEqual(result.record, {"level": "info", "count": 3, "ok": True, "x": None})
        self.assertEqual(result.findings, ())

    def test_secret_key_with_non_string_scalar_is_redacted(self) -> None:
        result = redact_log_record({"api_key": 12345, "auth_token": True})
        self.assertEqual(result.record, {"api_key": REDACTED, "auth_token": REDACTED})

    def test_secret_key_with_none_stays_none(self) -> None:
        self.assertEqual(redact_log_record({"password": None}).record, {"password": None})

    def test_secret_key_with_container_value_is_walked(self) -> None:
        result = redact_log_record({"secret": {"inner": "a@b.io", "n": 1}})
        self.assertEqual(result.record, {"secret": {"inner": REDACTED, "n": 1}})
        self.assertEqual(result.findings, (RedactionFinding("$.secret.inner", "email", 1),))

    def test_non_secret_key_names_are_not_redacted(self) -> None:
        result = redact_log_record({"max_tokens": 100, "tokenizer": "bpe", "keyboard": "us"})
        self.assertEqual(result.record, {"max_tokens": 100, "tokenizer": "bpe", "keyboard": "us"})
        self.assertEqual(result.findings, ())

    def test_compound_secret_key_names_are_redacted(self) -> None:
        for key in ("X-API-Key", "clientSecret", "db_password", "Authorization"):
            with self.subTest(key=key):
                self.assertEqual(redact_log_record({key: "value"}).record, {key: REDACTED})

    def test_tuple_is_treated_as_list(self) -> None:
        self.assertEqual(redact_log_record({"v": ("a@b.io", 1)}).record, {"v": [REDACTED, 1]})

    def test_findings_are_sorted_by_path_then_rule(self) -> None:
        result = redact_log_record({"z": "a@b.io", "a": "Bearer tok", "m": "a@b.io password=x"})
        self.assertEqual(
            [(f.path, f.rule) for f in result.findings],
            [
                ("$.a", "bearer-token"),
                ("$.m", "email"),
                ("$.m", "secret-assignment"),
                ("$.z", "email"),
            ],
        )

    def test_key_order_is_preserved(self) -> None:
        result = redact_log_record({"b": 1, "a": 2, "c": 3})
        self.assertEqual(list(result.record), ["b", "a", "c"])

    def test_repeated_matches_are_counted(self) -> None:
        result = redact_log_record({"msg": "a@b.io and c@d.io"})
        self.assertEqual(result.findings, (RedactionFinding("$.msg", "email", 2),))

    def test_depth_limit_boundary_is_allowed(self) -> None:
        record: dict = {}
        current = record
        for _ in range(MAX_DEPTH - 1):
            current["n"] = {}
            current = current["n"]
        self.assertEqual(redact_log_record(record).record, record)

    def test_depth_beyond_limit_raises(self) -> None:
        record: dict = {}
        current = record
        for _ in range(MAX_DEPTH):
            current["n"] = {}
            current = current["n"]
        with self.assertRaises(LogRedactError):
            redact_log_record(record)

    def test_self_referencing_list_raises_log_redact_error(self) -> None:
        cycle: list = []
        cycle.append(cycle)
        with self.assertRaises(LogRedactError):
            redact_log_record({"loop": cycle})

    def test_non_mapping_record_raises_type_error(self) -> None:
        for bad in ([], "text", None, 3, ("a", 1)):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    redact_log_record(bad)  # type: ignore[arg-type]

    def test_non_string_key_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            redact_log_record({1: "x"})  # type: ignore[dict-item]

    def test_unsupported_value_type_raises_type_error(self) -> None:
        for bad in (object(), b"bytes", {1, 2}, {"nested": {"s": set()}}):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    redact_log_record({"v": bad})

    def test_unsupported_value_under_secret_key_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            redact_log_record({"password": b"raw"})

    def test_non_finite_float_raises_log_redact_error(self) -> None:
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(bad=bad):
                with self.assertRaises(LogRedactError):
                    redact_log_record({"v": bad})

    def test_non_finite_float_under_secret_key_raises_log_redact_error(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_log_record({"token": float("nan")})

    def test_huge_integer_is_accepted_without_conversion(self) -> None:
        big = 10**400
        self.assertEqual(redact_log_record({"n": big}).record, {"n": big})


class RedactJsonLineTests(unittest.TestCase):
    def test_valid_line_is_redacted_and_compact(self) -> None:
        line = json.dumps({"msg": "Bearer " + "tok123", "email": "a@b.io", "n": 1}, separators=(", ", ": "))
        self.assertEqual(
            redact_json_line(line),
            '{"msg":"Bearer ' + REDACTED + '","email":"' + REDACTED + '","n":1}',
        )

    def test_output_is_valid_json_and_idempotent(self) -> None:
        once = redact_json_line('{"token": "abc", "u": "https://x:pw@h.io"}')
        self.assertEqual(json.loads(once), {"token": REDACTED, "u": "https://x:" + REDACTED + "@h.io"})
        self.assertEqual(redact_json_line(once), once)

    def test_empty_object_line(self) -> None:
        self.assertEqual(redact_json_line("{}"), "{}")

    def test_malformed_json_raises_log_redact_error(self) -> None:
        for bad in ("", "   ", "{bad", '{"a": 1,}', "not json"):
            with self.subTest(bad=bad):
                with self.assertRaises(LogRedactError):
                    redact_json_line(bad)

    def test_non_object_json_raises_log_redact_error(self) -> None:
        for bad in ("[]", '"text"', "12", "null", "true"):
            with self.subTest(bad=bad):
                with self.assertRaises(LogRedactError):
                    redact_json_line(bad)

    def test_non_standard_constants_raise_log_redact_error(self) -> None:
        for bad in ('{"a": NaN}', '{"a": Infinity}', '{"a": -Infinity}'):
            with self.subTest(bad=bad):
                with self.assertRaises(LogRedactError):
                    redact_json_line(bad)

    def test_too_deep_json_raises_log_redact_error(self) -> None:
        line = "{" + '"n":{' * MAX_DEPTH + "}" * (MAX_DEPTH + 1)
        with self.assertRaises(LogRedactError):
            redact_json_line(line)

    def test_non_string_line_raises_type_error(self) -> None:
        for bad in (None, b"{}", {"a": 1}, 5):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    redact_json_line(bad)  # type: ignore[arg-type]


class DataclassTests(unittest.TestCase):
    def test_finding_and_record_are_frozen(self) -> None:
        finding = RedactionFinding("$.a", "email", 1)
        with self.assertRaises(AttributeError):
            finding.count = 2  # type: ignore[misc]
        result = RedactedRecord(record={}, findings=())
        with self.assertRaises(AttributeError):
            result.record = {"x": 1}  # type: ignore[misc]

    def test_public_names_are_exported(self) -> None:
        import repo_ready.d30a_log_redact_038 as module

        for name in module.__all__:
            with self.subTest(name=name):
                self.assertTrue(hasattr(module, name))


if __name__ == "__main__":
    unittest.main()
