import dataclasses
import unittest

from repo_ready.vcard_basic_field_parser_a23p1 import (
    VCardContact,
    VCardParseError,
    parse_vcards,
    unfold_lines,
)

SIMPLE_V3 = (
    "BEGIN:VCARD\r\n"
    "VERSION:3.0\r\n"
    "FN:Jane Doe\r\n"
    "ORG:Acme Corp;Sales\r\n"
    "TEL;TYPE=WORK,VOICE:+1-555-0100\r\n"
    "TEL;TYPE=CELL:+1-555-0101\r\n"
    "EMAIL;TYPE=INTERNET:jane@example.com\r\n"
    "NOTE:ignored\r\n"
    "END:VCARD\r\n"
)

SIMPLE_V4 = (
    "BEGIN:VCARD\n"
    "VERSION:4.0\n"
    "FN:John Smith\n"
    "ORG:Initech\n"
    "TEL;VALUE=uri;TYPE=work:tel:+1-555-0200\n"
    "EMAIL:john@example.org\n"
    "END:VCARD\n"
)


class TestUnfoldLines(unittest.TestCase):
    def test_lf_continuation_removes_single_leading_space(self) -> None:
        self.assertEqual(unfold_lines("FN:Jane\n  Doe\nEND:VCARD"), ["FN:Jane Doe", "END:VCARD"])

    def test_crlf_and_cr_endings_are_normalized(self) -> None:
        self.assertEqual(unfold_lines("A:1\r\n B\r\nC:2"), ["A:1B", "C:2"])
        self.assertEqual(unfold_lines("A:1\rB:2"), ["A:1", "B:2"])

    def test_tab_continuation(self) -> None:
        self.assertEqual(unfold_lines("NOTE:abc\n\tdef"), ["NOTE:abcdef"])

    def test_multiple_continuations_join_in_order(self) -> None:
        self.assertEqual(unfold_lines("A:x\n y\n z"), ["A:xyz"])

    def test_fold_inside_word_is_joined_without_space(self) -> None:
        self.assertEqual(unfold_lines("FN:Ja\n ne"), ["FN:Jane"])

    def test_empty_text_gives_one_empty_line(self) -> None:
        self.assertEqual(unfold_lines(""), [""])

    def test_continuation_before_any_line_is_rejected(self) -> None:
        with self.assertRaisesRegex(VCardParseError, "before any content line"):
            unfold_lines(" orphan")

    def test_non_string_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            unfold_lines(b"FN:Jane")  # type: ignore[arg-type]


class TestParseHappyPaths(unittest.TestCase):
    def test_vcard_3_0_fields(self) -> None:
        (contact,) = parse_vcards(SIMPLE_V3)
        self.assertEqual(contact.full_name, "Jane Doe")
        self.assertEqual(contact.organization, ("Acme Corp", "Sales"))
        self.assertEqual(contact.telephones, ("+1-555-0100", "+1-555-0101"))
        self.assertEqual(contact.emails, ("jane@example.com",))

    def test_vcard_4_0_fields_with_lf_and_uri_tel(self) -> None:
        (contact,) = parse_vcards(SIMPLE_V4)
        self.assertEqual(contact.full_name, "John Smith")
        self.assertEqual(contact.organization, ("Initech",))
        self.assertEqual(contact.telephones, ("tel:+1-555-0200",))
        self.assertEqual(contact.emails, ("john@example.org",))

    def test_folded_fn_and_email_are_unfolded(self) -> None:
        text = "BEGIN:VCARD\r\nFN:Jane\r\n  Doe-Smith\r\nEMAIL:jane.doe\r\n @example.com\r\nEND:VCARD\r\n"
        (contact,) = parse_vcards(text)
        self.assertEqual(contact.full_name, "Jane Doe-Smith")
        self.assertEqual(contact.emails, ("jane.doe@example.com",))

    def test_multiple_cards_keep_input_order(self) -> None:
        contacts = parse_vcards(SIMPLE_V3 + "\n\n" + SIMPLE_V4)
        self.assertEqual([c.full_name for c in contacts], ["Jane Doe", "John Smith"])

    def test_card_with_no_recognised_fields_is_empty_contact(self) -> None:
        (contact,) = parse_vcards("BEGIN:VCARD\nVERSION:3.0\nNOTE:x\nEND:VCARD")
        self.assertEqual(contact, VCardContact())
        self.assertIsNone(contact.full_name)
        self.assertEqual(contact.organization, ())
        self.assertEqual(contact.telephones, ())
        self.assertEqual(contact.emails, ())

    def test_no_cards_gives_empty_tuple(self) -> None:
        self.assertEqual(parse_vcards(""), ())
        self.assertEqual(parse_vcards("\n\n   \n"), ())

    def test_lowercase_property_names_and_begin_end_are_accepted(self) -> None:
        (contact,) = parse_vcards("begin:vcard\nfn:Ann\nend:vcard")
        self.assertEqual(contact.full_name, "Ann")

    def test_group_prefix_is_stripped(self) -> None:
        (contact,) = parse_vcards("BEGIN:VCARD\nitem1.EMAIL;TYPE=work:a@b.c\nitem2.TEL:123\nEND:VCARD")
        self.assertEqual(contact.emails, ("a@b.c",))
        self.assertEqual(contact.telephones, ("123",))

    def test_first_fn_and_first_org_win(self) -> None:
        (contact,) = parse_vcards("BEGIN:VCARD\nFN:First\nFN:Second\nORG:A\nORG:B\nEND:VCARD")
        self.assertEqual(contact.full_name, "First")
        self.assertEqual(contact.organization, ("A",))

    def test_colon_inside_quoted_parameter_is_not_the_value_separator(self) -> None:
        (contact,) = parse_vcards('BEGIN:VCARD\nTEL;LABEL="a:b":+1555\nEND:VCARD')
        self.assertEqual(contact.telephones, ("+1555",))

    def test_value_may_contain_colons(self) -> None:
        (contact,) = parse_vcards("BEGIN:VCARD\nTEL:tel:+1-555\nEND:VCARD")
        self.assertEqual(contact.telephones, ("tel:+1-555",))

    def test_surrounding_whitespace_in_values_is_stripped(self) -> None:
        (contact,) = parse_vcards("BEGIN:VCARD\nFN:  Jane  \nEMAIL:  a@b.c \nEND:VCARD")
        self.assertEqual(contact.full_name, "Jane")
        self.assertEqual(contact.emails, ("a@b.c",))

    def test_version_with_surrounding_whitespace_is_accepted(self) -> None:
        (contact,) = parse_vcards("BEGIN:VCARD\nVERSION: 4.0 \nFN:A\nEND:VCARD")
        self.assertEqual(contact.full_name, "A")

    def test_missing_version_is_accepted(self) -> None:
        (contact,) = parse_vcards("BEGIN:VCARD\nFN:A\nEND:VCARD")
        self.assertEqual(contact.full_name, "A")

    def test_parsing_is_deterministic(self) -> None:
        self.assertEqual(parse_vcards(SIMPLE_V3), parse_vcards(SIMPLE_V3))

    def test_contact_is_frozen(self) -> None:
        (contact,) = parse_vcards(SIMPLE_V4)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            contact.full_name = "x"  # type: ignore[misc]


class TestEscapes(unittest.TestCase):
    def test_text_escapes_are_decoded(self) -> None:
        (contact,) = parse_vcards(r"BEGIN:VCARD" "\n" r"FN:Doe\, Jane\; \\ \nLine2" "\n" r"END:VCARD")
        self.assertEqual(contact.full_name, "Doe, Jane; \\ \nLine2")

    def test_uppercase_n_escape_is_newline(self) -> None:
        (contact,) = parse_vcards(r"BEGIN:VCARD" "\n" r"FN:A\NB" "\n" r"END:VCARD")
        self.assertEqual(contact.full_name, "A\nB")

    def test_unknown_escape_is_kept_verbatim(self) -> None:
        (contact,) = parse_vcards(r"BEGIN:VCARD" "\n" r"FN:a\qb" "\n" r"END:VCARD")
        self.assertEqual(contact.full_name, r"a\qb")

    def test_trailing_backslash_is_kept(self) -> None:
        (contact,) = parse_vcards("BEGIN:VCARD\nFN:abc\\\nEND:VCARD")
        self.assertEqual(contact.full_name, "abc\\")

    def test_org_semicolon_escape_does_not_split(self) -> None:
        (contact,) = parse_vcards(r"BEGIN:VCARD" "\n" r"ORG:Acme\; Inc;Dept" "\n" r"END:VCARD")
        self.assertEqual(contact.organization, ("Acme; Inc", "Dept"))

    def test_org_drops_empty_components(self) -> None:
        (contact,) = parse_vcards("BEGIN:VCARD\nORG:;Sales;;\nEND:VCARD")
        self.assertEqual(contact.organization, ("Sales",))

    def test_org_components_are_stripped(self) -> None:
        (contact,) = parse_vcards("BEGIN:VCARD\nORG: Acme ; Sales \nEND:VCARD")
        self.assertEqual(contact.organization, ("Acme", "Sales"))

    def test_empty_org_value_gives_empty_tuple(self) -> None:
        (contact,) = parse_vcards("BEGIN:VCARD\nORG:\nEND:VCARD")
        self.assertEqual(contact.organization, ())


class TestErrorPaths(unittest.TestCase):
    def assertInvalid(self, text: str, pattern: str) -> None:
        with self.assertRaisesRegex(VCardParseError, pattern):
            parse_vcards(text)

    def test_content_outside_card(self) -> None:
        self.assertInvalid("FN:Loose\n", "outside BEGIN:VCARD")

    def test_content_after_card_end(self) -> None:
        self.assertInvalid("BEGIN:VCARD\nFN:A\nEND:VCARD\nFN:B\n", "outside BEGIN:VCARD")

    def test_unterminated_card(self) -> None:
        self.assertInvalid("BEGIN:VCARD\nFN:A\n", "unterminated")

    def test_nested_begin(self) -> None:
        self.assertInvalid("BEGIN:VCARD\nBEGIN:VCARD\nEND:VCARD\n", "nested")

    def test_end_without_begin(self) -> None:
        self.assertInvalid("END:VCARD\n", "END:VCARD without BEGIN")

    def test_unsupported_begin_value(self) -> None:
        self.assertInvalid("BEGIN:VCALENDAR\nEND:VCARD\n", "unsupported BEGIN")

    def test_unsupported_end_value(self) -> None:
        self.assertInvalid("BEGIN:VCARD\nEND:VCALENDAR\n", "unsupported END")

    def test_unsupported_version(self) -> None:
        self.assertInvalid("BEGIN:VCARD\nVERSION:2.1\nEND:VCARD\n", "unsupported vCard VERSION")

    def test_unknown_version_string(self) -> None:
        self.assertInvalid("BEGIN:VCARD\nVERSION:5\nEND:VCARD\n", "unsupported vCard VERSION")

    def test_line_without_colon(self) -> None:
        self.assertInvalid("BEGIN:VCARD\nFN Jane\nEND:VCARD\n", "no ':'")

    def test_invalid_property_name_characters(self) -> None:
        self.assertInvalid("BEGIN:VCARD\nF N:Jane\nEND:VCARD\n", "invalid property name")

    def test_empty_property_name(self) -> None:
        self.assertInvalid("BEGIN:VCARD\n:value\nEND:VCARD\n", "invalid property name")

    def test_empty_fn_value(self) -> None:
        self.assertInvalid("BEGIN:VCARD\nFN:   \nEND:VCARD\n", "empty FN value")

    def test_empty_tel_value(self) -> None:
        self.assertInvalid("BEGIN:VCARD\nTEL:\nEND:VCARD\n", "empty TEL value")

    def test_empty_email_value(self) -> None:
        self.assertInvalid("BEGIN:VCARD\nEMAIL:\nEND:VCARD\n", "empty EMAIL value")

    def test_email_without_at_sign(self) -> None:
        self.assertInvalid("BEGIN:VCARD\nEMAIL:jane.example.com\nEND:VCARD\n", "invalid EMAIL value")

    def test_email_with_whitespace(self) -> None:
        self.assertInvalid("BEGIN:VCARD\nEMAIL:a b@example.com\nEND:VCARD\n", "invalid EMAIL value")

    def test_email_with_two_at_signs(self) -> None:
        self.assertInvalid("BEGIN:VCARD\nEMAIL:a@b@example.com\nEND:VCARD\n", "invalid EMAIL value")

    def test_orphan_continuation_propagates(self) -> None:
        self.assertInvalid(" BEGIN:VCARD\nEND:VCARD\n", "before any content line")

    def test_non_string_input_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_vcards(None)  # type: ignore[arg-type]

    def test_error_is_value_error_subclass(self) -> None:
        self.assertTrue(issubclass(VCardParseError, ValueError))


if __name__ == "__main__":
    unittest.main()
