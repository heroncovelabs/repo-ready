import json
import re
import unittest

from repo_ready.d30a_log_redact_078 import (
    DEFAULT_RULES,
    MAX_DEPTH,
    REDACTED,
    REDACTED_EMAIL,
    LogRedactError,
    RedactionReport,
    RedactionRule,
    redact_json_line,
    redact_record,
    redact_text,
)

# Credential-shaped values are assembled at run time so no literal token
# appears in this file.
AWS_KEY = "AK" + "IA" + "A" * 16
GH_TOKEN = "gh" + "p_" + "a" * 36
SLACK_TOKEN = "xox" + "b-" + "1" * 12
SK_TOKEN = "s" + "k-" + "b" * 20
BEARER = "Bearer " + "abc.DEF_123~+/" + "=="
EMAIL = "jane.doe+ops@example.com"


def counts_of(report: RedactionReport) -> dict[str, int]:
    return dict(report.counts)


class TestRedactTextHappyPath(unittest.TestCase):
    def test_bearer_token_is_redacted(self) -> None:
        report = redact_text("auth: " + BEARER)
        self.assertEqual(report.value, "auth: Bearer " + REDACTED)
        self.assertEqual(counts_of(report)["bearer_token"], 1)

    def test_bearer_match_is_case_insensitive(self) -> None:
        report = redact_text("bearer xyz123")
        self.assertEqual(report.value, "Bearer " + REDACTED)

    def test_credential_assignment_keeps_key_name(self) -> None:
        report = redact_text("api_key=abcdef123456 other")
        self.assertEqual(report.value, "api_key=" + REDACTED + " other")
        self.assertEqual(counts_of(report)["credential_assignment"], 1)

    def test_credential_assignment_with_quoted_json_style_value(self) -> None:
        report = redact_text('"password": "hunter22xx"')
        self.assertEqual(report.value, '"password": "' + REDACTED + '"')

    def test_access_token_and_client_secret_assignments(self) -> None:
        report = redact_text("access_token:tok123456 client-secret=sec123456")
        self.assertEqual(
            report.value,
            "access_token:" + REDACTED + " client-secret=" + REDACTED,
        )

    def test_key_prefixed_tokens_are_redacted(self) -> None:
        text = " ".join([AWS_KEY, GH_TOKEN, SLACK_TOKEN, SK_TOKEN])
        report = redact_text(text)
        self.assertEqual(report.value, " ".join([REDACTED] * 4))
        self.assertEqual(counts_of(report)["key_prefixed_token"], 4)

    def test_email_address_is_redacted(self) -> None:
        report = redact_text("user " + EMAIL + " logged in")
        self.assertEqual(report.value, "user " + REDACTED_EMAIL + " logged in")
        self.assertEqual(counts_of(report)["email_address"], 1)

    def test_url_credentials_are_redacted_before_email(self) -> None:
        report = redact_text("https://bob:s3cr3t@example.com/path")
        self.assertEqual(report.value, "https://" + REDACTED + "@example.com/path")
        self.assertEqual(counts_of(report)["url_credentials"], 1)
        self.assertEqual(counts_of(report)["email_address"], 0)

    def test_counts_cover_every_rule_in_order(self) -> None:
        report = redact_text("plain text")
        self.assertEqual(
            report.counts,
            tuple((rule.name, 0) for rule in DEFAULT_RULES),
        )
        self.assertEqual(report.total, 0)

    def test_total_sums_all_rule_counts(self) -> None:
        report = redact_text(BEARER + " " + EMAIL)
        self.assertEqual(report.total, 2)


class TestRedactTextEdgeCases(unittest.TestCase):
    def test_empty_string_is_unchanged(self) -> None:
        report = redact_text("")
        self.assertEqual(report.value, "")
        self.assertEqual(report.total, 0)

    def test_redaction_is_idempotent(self) -> None:
        once = redact_text(BEARER + " " + EMAIL + " password=hunter22")
        twice = redact_text(once.value)
        self.assertEqual(twice.value, once.value)
        self.assertEqual(twice.total, 0)

    def test_short_assignment_value_is_not_redacted(self) -> None:
        # Values shorter than six characters are below the boundary.
        report = redact_text("password=abcde")
        self.assertEqual(report.value, "password=abcde")

    def test_six_character_assignment_value_is_redacted(self) -> None:
        report = redact_text("password=abcdef")
        self.assertEqual(report.value, "password=" + REDACTED)

    def test_shortest_prefixed_token_boundary(self) -> None:
        report = redact_text("gh" + "p_" + "a" * 19)
        self.assertEqual(report.value, "gh" + "p_" + "a" * 19)
        report = redact_text("gh" + "p_" + "a" * 20)
        self.assertEqual(report.value, REDACTED)

    def test_plain_word_bearer_without_token_is_kept(self) -> None:
        report = redact_text("Bearer")
        self.assertEqual(report.value, "Bearer")

    def test_custom_rules_tuple_replaces_defaults(self) -> None:
        rule = RedactionRule("digits", re.compile(r"\d+"), "#")
        report = redact_text(EMAIL + " 42", (rule,))
        self.assertEqual(report.value, EMAIL + " #")
        self.assertEqual(report.counts, (("digits", 1),))

    def test_empty_rules_tuple_leaves_text_unchanged(self) -> None:
        report = redact_text(EMAIL, ())
        self.assertEqual(report.value, EMAIL)
        self.assertEqual(report.counts, ())


class TestRedactTextInvalidInput(unittest.TestCase):
    def test_non_string_text_is_rejected(self) -> None:
        for bad in (None, b"bytes", 12, ["a"], {"a": 1}):
            with self.subTest(bad=type(bad).__name__):
                with self.assertRaises(LogRedactError):
                    redact_text(bad)  # type: ignore[arg-type]

    def test_rules_must_be_tuple_not_list(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_text("x", list(DEFAULT_RULES))  # type: ignore[arg-type]

    def test_rules_must_contain_only_rule_objects(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_text("x", ("not a rule",))  # type: ignore[arg-type]

    def test_rules_must_be_none_or_tuple_not_empty_list_or_zero(self) -> None:
        for bad in ([], 0, "", False):
            with self.subTest(bad=repr(bad)):
                with self.assertRaises(LogRedactError):
                    redact_text("x", bad)  # type: ignore[arg-type]

    def test_duplicate_rule_names_are_rejected(self) -> None:
        rule = RedactionRule("dup", re.compile("a"), "b")
        with self.assertRaises(LogRedactError):
            redact_text("a", (rule, rule))

    def test_reserved_sensitive_key_rule_name_is_rejected(self) -> None:
        rule = RedactionRule("sensitive_key", re.compile("a"), "b")
        with self.assertRaises(LogRedactError):
            redact_text("a", (rule,))


class TestRedactionRuleValidation(unittest.TestCase):
    def test_valid_rule_is_accepted(self) -> None:
        rule = RedactionRule("x", re.compile("y"), "z")
        self.assertEqual(rule.name, "x")

    def test_empty_name_is_rejected(self) -> None:
        with self.assertRaises(LogRedactError):
            RedactionRule("", re.compile("y"), "z")

    def test_non_string_name_is_rejected(self) -> None:
        with self.assertRaises(LogRedactError):
            RedactionRule(3, re.compile("y"), "z")  # type: ignore[arg-type]

    def test_pattern_must_be_compiled(self) -> None:
        with self.assertRaises(LogRedactError):
            RedactionRule("x", "y", "z")  # type: ignore[arg-type]

    def test_replacement_must_be_string(self) -> None:
        with self.assertRaises(LogRedactError):
            RedactionRule("x", re.compile("y"), None)  # type: ignore[arg-type]


class TestRedactRecordHappyPath(unittest.TestCase):
    def test_string_values_are_redacted_recursively(self) -> None:
        record = {
            "msg": "login " + EMAIL,
            "nested": {"header": BEARER},
            "items": ["ok", "mail " + EMAIL],
        }
        report = redact_record(record)
        self.assertEqual(
            report.value,
            {
                "msg": "login " + REDACTED_EMAIL,
                "nested": {"header": "Bearer " + REDACTED},
                "items": ["ok", "mail " + REDACTED_EMAIL],
            },
        )

    def test_sensitive_keys_replace_value_entirely(self) -> None:
        record = {"password": "x", "Api-Key": 12345, "token": ["a", "b"]}
        report = redact_record(record)
        self.assertEqual(
            report.value,
            {"password": REDACTED, "Api-Key": REDACTED, "token": REDACTED},
        )
        self.assertEqual(counts_of(report)["sensitive_key"], 3)

    def test_sensitive_key_with_none_stays_none_and_is_not_counted(self) -> None:
        report = redact_record({"secret": None})
        self.assertEqual(report.value, {"secret": None})
        self.assertEqual(counts_of(report)["sensitive_key"], 0)

    def test_sensitive_key_match_ignores_case_and_surrounding_space(self) -> None:
        report = redact_record({" Authorization ": "Basic abc"})
        self.assertEqual(report.value, {" Authorization ": REDACTED})

    def test_non_sensitive_scalars_pass_through(self) -> None:
        record = {"n": 3, "f": 1.5, "b": True, "z": None, "s": "plain"}
        report = redact_record(record)
        self.assertEqual(report.value, record)
        self.assertEqual(report.total, 0)

    def test_tuples_are_returned_as_lists(self) -> None:
        report = redact_record({"t": (1, EMAIL)})
        self.assertEqual(report.value, {"t": [1, REDACTED_EMAIL]})

    def test_key_order_is_preserved(self) -> None:
        record = {"z": 1, "a": 2, "m": 3}
        self.assertEqual(list(redact_record(record).value), ["z", "a", "m"])

    def test_input_record_is_not_mutated(self) -> None:
        record = {"password": "hunter22", "nested": {"m": EMAIL}}
        snapshot = json.dumps(record, sort_keys=True)
        redact_record(record)
        self.assertEqual(json.dumps(record, sort_keys=True), snapshot)

    def test_same_input_gives_identical_report(self) -> None:
        record = {"a": BEARER, "b": {"c": EMAIL}, "password": "hunter22"}
        self.assertEqual(redact_record(record), redact_record(record))

    def test_counts_are_per_rule_with_sensitive_key_last(self) -> None:
        report = redact_record({"token": "x", "m": EMAIL})
        self.assertEqual(report.counts[-1], ("sensitive_key", 1))
        self.assertEqual(counts_of(report)["email_address"], 1)


class TestRedactRecordEdgeCases(unittest.TestCase):
    def test_empty_record_is_valid(self) -> None:
        report = redact_record({})
        self.assertEqual(report.value, {})
        self.assertEqual(report.total, 0)

    def test_empty_containers_inside_record(self) -> None:
        report = redact_record({"a": [], "b": {}, "c": ()})
        self.assertEqual(report.value, {"a": [], "b": {}, "c": []})

    def test_empty_string_key_is_allowed(self) -> None:
        self.assertEqual(redact_record({"": "ok"}).value, {"": "ok"})

    def test_max_depth_is_accepted(self) -> None:
        record: dict = {}
        node = record
        for _ in range(MAX_DEPTH - 1):
            node["n"] = {}
            node = node["n"]
        report = redact_record(record)
        self.assertEqual(report.value, record)

    def test_depth_beyond_maximum_is_rejected(self) -> None:
        record: dict = {}
        node = record
        for _ in range(MAX_DEPTH + 5):
            node["n"] = {}
            node = node["n"]
        with self.assertRaises(LogRedactError):
            redact_record(record)

    def test_self_referencing_record_is_rejected_by_depth(self) -> None:
        record: dict = {}
        record["self"] = record
        with self.assertRaises(LogRedactError):
            redact_record(record)

    def test_large_integer_is_passed_through_without_overflow(self) -> None:
        big = 10 ** 400
        report = redact_record({"n": big})
        self.assertEqual(report.value, {"n": big})

    def test_default_rules_are_returned_as_tuple_of_rules(self) -> None:
        self.assertIsInstance(DEFAULT_RULES, tuple)
        self.assertTrue(all(isinstance(r, RedactionRule) for r in DEFAULT_RULES))


class TestRedactRecordInvalidInput(unittest.TestCase):
    def test_record_must_be_mapping(self) -> None:
        for bad in (None, [], "text", 3, ("a", 1), b"{}"):
            with self.subTest(bad=type(bad).__name__):
                with self.assertRaises(LogRedactError):
                    redact_record(bad)  # type: ignore[arg-type]

    def test_non_string_key_is_rejected(self) -> None:
        for bad in (1, None, ("a",), 1.5):
            with self.subTest(bad=repr(bad)):
                with self.assertRaises(LogRedactError):
                    redact_record({bad: "v"})  # type: ignore[dict-item]

    def test_non_string_key_rejected_even_when_nested(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_record({"outer": {2: "v"}})

    def test_bytes_value_is_rejected(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_record({"b": b"raw"})

    def test_set_value_is_rejected_without_hashing_error(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_record({"s": {1, 2}})

    def test_list_containing_list_is_handled(self) -> None:
        report = redact_record({"x": [[EMAIL], [1, [2]]]})
        self.assertEqual(report.value, {"x": [[REDACTED_EMAIL], [1, [2]]]})

    def test_nan_float_is_rejected(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_record({"f": float("nan")})

    def test_infinite_float_is_rejected(self) -> None:
        for bad in (float("inf"), float("-inf")):
            with self.subTest(bad=bad):
                with self.assertRaises(LogRedactError):
                    redact_record({"f": bad})

    def test_unsupported_object_is_rejected(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_record({"o": object()})

    def test_custom_class_instance_is_rejected(self) -> None:
        class Thing:
            pass

        with self.assertRaises(LogRedactError):
            redact_record({"o": Thing()})

    def test_invalid_rules_are_rejected(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_record({"a": "b"}, rules=None)  # type: ignore[arg-type]


class TestRedactJsonLineHappyPath(unittest.TestCase):
    def test_line_is_redacted_and_canonicalised(self) -> None:
        line = '{"zeta": 1, "alpha": "mail ' + EMAIL + '", "password": "hunter22"}'
        report = redact_json_line(line)
        self.assertEqual(
            report.value,
            '{"alpha":"mail ' + REDACTED_EMAIL + '","password":"' + REDACTED + '","zeta":1}',
        )

    def test_output_is_valid_json_without_trailing_newline(self) -> None:
        report = redact_json_line('{"a": "b"}\n')
        self.assertEqual(report.value, '{"a":"b"}')
        self.assertEqual(json.loads(report.value), {"a": "b"})

    def test_non_ascii_text_is_kept_unescaped(self) -> None:
        report = redact_json_line('{"m": "héllo"}')
        self.assertEqual(report.value, '{"m":"héllo"}')

    def test_nested_objects_have_sorted_keys(self) -> None:
        report = redact_json_line('{"b": {"d": 1, "c": [2, {"y": 1, "x": 2}]}}')
        self.assertEqual(report.value, '{"b":{"c":[2,{"x":2,"y":1}],"d":1}}')

    def test_counts_reflect_redactions(self) -> None:
        report = redact_json_line('{"authorization": "' + BEARER + '", "m": "' + EMAIL + '"}')
        self.assertEqual(counts_of(report)["sensitive_key"], 1)
        self.assertEqual(counts_of(report)["email_address"], 1)
        self.assertEqual(counts_of(report)["bearer_token"], 0)

    def test_same_line_gives_same_output(self) -> None:
        line = '{"k": "' + BEARER + '"}'
        self.assertEqual(redact_json_line(line), redact_json_line(line))


class TestRedactJsonLineEdgeCases(unittest.TestCase):
    def test_empty_object_line(self) -> None:
        report = redact_json_line("{}")
        self.assertEqual(report.value, "{}")
        self.assertEqual(report.total, 0)

    def test_empty_string_line_is_invalid_json(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_json_line("")

    def test_whitespace_only_line_is_invalid_json(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_json_line("   ")

    def test_huge_integer_literal_is_rejected_cleanly(self) -> None:
        line = '{"n": ' + "9" * 5000 + "}"
        with self.assertRaises(LogRedactError):
            redact_json_line(line)

    def test_very_deep_nesting_is_rejected_cleanly(self) -> None:
        line = "[" * 100000 + "]" * 100000
        with self.assertRaises(LogRedactError):
            redact_json_line(line)


class TestRedactJsonLineInvalidInput(unittest.TestCase):
    def test_line_must_be_string(self) -> None:
        for bad in (None, b"{}", {"a": 1}, ["{}"], 3):
            with self.subTest(bad=type(bad).__name__):
                with self.assertRaises(LogRedactError):
                    redact_json_line(bad)  # type: ignore[arg-type]

    def test_malformed_json_is_rejected(self) -> None:
        for bad in ('{"a": }', "{'a': 1}", '{"a": 1', "not json"):
            with self.subTest(bad=bad):
                with self.assertRaises(LogRedactError):
                    redact_json_line(bad)

    def test_non_object_json_is_rejected(self) -> None:
        for bad in ("[]", '"text"', "12", "null", "true"):
            with self.subTest(bad=bad):
                with self.assertRaises(LogRedactError):
                    redact_json_line(bad)

    def test_nan_constant_in_json_is_rejected(self) -> None:
        for bad in ('{"f": NaN}', '{"f": Infinity}', '{"f": -Infinity}'):
            with self.subTest(bad=bad):
                with self.assertRaises(LogRedactError):
                    redact_json_line(bad)

    def test_error_message_does_not_echo_secret_value(self) -> None:
        secret = "hunter" + "99"
        with self.assertRaises(LogRedactError) as ctx:
            redact_json_line('{"password": "' + secret + '", bad}')
        self.assertNotIn(secret, str(ctx.exception))

    def test_invalid_rules_are_rejected(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_json_line("{}", rules=[])  # type: ignore[arg-type]

    def test_error_type_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            redact_json_line("{")


if __name__ == "__main__":
    unittest.main()
