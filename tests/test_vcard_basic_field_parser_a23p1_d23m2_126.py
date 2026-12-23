import dataclasses
import unittest

from repo_ready.vcard_basic_field_parser_a23p1_d23m2_126 import (
    VCard,
    VCardError,
    parse_vcards,
    unfold_lines,
)

SIMPLE_CARD = (
    "BEGIN:VCARD\n"
    "VERSION:3.0\n"
    "FN:John Doe\n"
    "ORG:Acme;Sales\n"
    "TEL;TYPE=WORK:+1 555 0100\n"
    "EMAIL:john@example.com\n"
    "END:VCARD\n"
)


class TestUnfoldLines(unittest.TestCase):
    def test_space_continuation_is_joined_without_space(self) -> None:
        self.assertEqual(unfold_lines("FN:Jo\r\n hn\r\n"), ["FN:John"])

    def test_tab_continuation_is_joined(self) -> None:
        self.assertEqual(unfold_lines("FN:A\n\tB"), ["FN:AB"])

    def test_only_one_leading_whitespace_is_removed(self) -> None:
        self.assertEqual(unfold_lines("FN:A\n  B"), ["FN:A B"])

    def test_cr_only_and_crlf_line_endings(self) -> None:
        self.assertEqual(unfold_lines("A:1\rB:2\r\nC:3\nD:4"), ["A:1", "B:2", "C:3", "D:4"])

    def test_blank_lines_are_ignored(self) -> None:
        self.assertEqual(unfold_lines("A:1\n\n\r\nB:2\n"), ["A:1", "B:2"])

    def test_empty_string_gives_no_lines(self) -> None:
        self.assertEqual(unfold_lines(""), [])

    def test_continuation_before_any_line_is_rejected(self) -> None:
        with self.assertRaises(VCardError):
            unfold_lines(" FN:x")

    def test_non_string_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            unfold_lines(b"FN:x")  # type: ignore[arg-type]


class TestParseSimpleCards(unittest.TestCase):
    def test_extracts_all_tracked_fields(self) -> None:
        (card,) = parse_vcards(SIMPLE_CARD)
        self.assertEqual(card.fn, ("John Doe",))
        self.assertEqual(card.org, (("Acme", "Sales"),))
        self.assertEqual(card.tel, ("+1 555 0100",))
        self.assertEqual(card.email, ("john@example.com",))

    def test_vcard_4_0_is_accepted(self) -> None:
        (card,) = parse_vcards("BEGIN:VCARD\r\nVERSION:4.0\r\nFN:Ada\r\nEND:VCARD\r\n")
        self.assertEqual(card.fn, ("Ada",))

    def test_missing_version_is_accepted(self) -> None:
        (card,) = parse_vcards("BEGIN:VCARD\nFN:Ada\nEND:VCARD")
        self.assertEqual(card.fn, ("Ada",))

    def test_card_without_tracked_properties_is_empty(self) -> None:
        (card,) = parse_vcards("BEGIN:VCARD\nUID:123\nEND:VCARD")
        self.assertEqual(card, VCard())
        self.assertEqual(card.tel, ())

    def test_multiple_cards_keep_document_order(self) -> None:
        text = (
            "BEGIN:VCARD\nFN:First\nEND:VCARD\n"
            "BEGIN:VCARD\nFN:Second\nEND:VCARD\n"
        )
        cards = parse_vcards(text)
        self.assertEqual([c.fn for c in cards], [("First",), ("Second",)])

    def test_repeated_tel_and_email_keep_all_values(self) -> None:
        text = (
            "BEGIN:VCARD\nTEL:111\nTEL;TYPE=CELL:222\n"
            "EMAIL:a@x.org\nEMAIL:b@x.org\nEND:VCARD"
        )
        (card,) = parse_vcards(text)
        self.assertEqual(card.tel, ("111", "222"))
        self.assertEqual(card.email, ("a@x.org", "b@x.org"))

    def test_property_names_are_case_insensitive(self) -> None:
        (card,) = parse_vcards("begin:vcard\nfn:Jo\nemail:j@x\nend:vcard")
        self.assertEqual(card.fn, ("Jo",))
        self.assertEqual(card.email, ("j@x",))

    def test_group_prefix_and_parameters_are_ignored(self) -> None:
        (card,) = parse_vcards("BEGIN:VCARD\nitem1.EMAIL;TYPE=INTERNET:a@b\nEND:VCARD")
        self.assertEqual(card.email, ("a@b",))

    def test_colon_inside_quoted_parameter_is_not_separator(self) -> None:
        (card,) = parse_vcards('BEGIN:VCARD\nTEL;LABEL="x:y":+1 2\nEND:VCARD')
        self.assertEqual(card.tel, ("+1 2",))

    def test_values_are_stripped(self) -> None:
        (card,) = parse_vcards("BEGIN:VCARD\nTEL:  +44 20  \nEND:VCARD")
        self.assertEqual(card.tel, ("+44 20",))


class TestUnfoldingInCards(unittest.TestCase):
    def test_folded_fn_is_rejoined(self) -> None:
        text = "BEGIN:VCARD\nFN:John\n  Doe\nEND:VCARD"
        (card,) = parse_vcards(text)
        self.assertEqual(card.fn, ("John Doe",))

    def test_folded_email_with_tab_continuation(self) -> None:
        text = "BEGIN:VCARD\nEMAIL:john@exa\n\tmple.com\nEND:VCARD"
        (card,) = parse_vcards(text)
        self.assertEqual(card.email, ("john@example.com",))

    def test_folded_org_keeps_separator(self) -> None:
        text = "BEGIN:VCARD\nORG:Acme;\n Sales\nEND:VCARD"
        (card,) = parse_vcards(text)
        self.assertEqual(card.org, (("Acme", "Sales"),))


class TestEscapes(unittest.TestCase):
    def test_escaped_comma_in_fn(self) -> None:
        (card,) = parse_vcards("BEGIN:VCARD\nFN:Doe\\, Jane\nEND:VCARD")
        self.assertEqual(card.fn, ("Doe, Jane",))

    def test_escaped_newline_in_fn(self) -> None:
        (card,) = parse_vcards("BEGIN:VCARD\nFN:a\\nb\nEND:VCARD")
        self.assertEqual(card.fn, ("a\nb",))

    def test_escaped_backslash_in_fn(self) -> None:
        (card,) = parse_vcards("BEGIN:VCARD\nFN:a\\\\b\nEND:VCARD")
        self.assertEqual(card.fn, ("a\\b",))

    def test_org_escaped_semicolon_is_not_a_separator(self) -> None:
        (card,) = parse_vcards("BEGIN:VCARD\nORG:Acme\\; Inc;R\\,D\nEND:VCARD")
        self.assertEqual(card.org, (("Acme; Inc", "R,D"),))

    def test_org_with_empty_component_is_kept(self) -> None:
        (card,) = parse_vcards("BEGIN:VCARD\nORG:;Sales\nEND:VCARD")
        self.assertEqual(card.org, (("", "Sales"),))

    def test_unknown_escape_is_kept_verbatim(self) -> None:
        (card,) = parse_vcards("BEGIN:VCARD\nFN:a\\qb\nEND:VCARD")
        self.assertEqual(card.fn, ("a\\qb",))


class TestVersionHandling(unittest.TestCase):
    def test_unsupported_version_is_rejected(self) -> None:
        with self.assertRaises(VCardError):
            parse_vcards("BEGIN:VCARD\nVERSION:2.1\nFN:x\nEND:VCARD")

    def test_version_with_whitespace_is_normalised(self) -> None:
        (card,) = parse_vcards("BEGIN:VCARD\nVERSION: 3.0 \nFN:x\nEND:VCARD")
        self.assertEqual(card.fn, ("x",))


class TestErrorPaths(unittest.TestCase):
    def test_empty_input_is_rejected(self) -> None:
        with self.assertRaises(VCardError):
            parse_vcards("")

    def test_blank_input_is_rejected(self) -> None:
        with self.assertRaises(VCardError):
            parse_vcards(" \n\t\r\n")

    def test_no_card_block_is_rejected(self) -> None:
        with self.assertRaises(VCardError):
            parse_vcards("\n\n")

    def test_content_outside_block_is_rejected(self) -> None:
        with self.assertRaises(VCardError):
            parse_vcards("FN:x\nBEGIN:VCARD\nEND:VCARD")

    def test_missing_end_is_rejected(self) -> None:
        with self.assertRaises(VCardError):
            parse_vcards("BEGIN:VCARD\nFN:x\n")

    def test_nested_begin_is_rejected(self) -> None:
        with self.assertRaises(VCardError):
            parse_vcards("BEGIN:VCARD\nBEGIN:VCARD\nEND:VCARD")

    def test_end_must_match_begin(self) -> None:
        with self.assertRaises(VCardError):
            parse_vcards("BEGIN:VCARD\nFN:x\nEND:VEVENT")

    def test_begin_must_name_vcard(self) -> None:
        with self.assertRaises(VCardError):
            parse_vcards("BEGIN:VEVENT\nEND:VEVENT")

    def test_line_without_colon_is_rejected(self) -> None:
        with self.assertRaises(VCardError):
            parse_vcards("BEGIN:VCARD\nNOTAPROPERTY\nEND:VCARD")

    def test_invalid_property_name_is_rejected(self) -> None:
        with self.assertRaises(VCardError):
            parse_vcards("BEGIN:VCARD\nF N:x\nEND:VCARD")

    def test_empty_fn_value_is_rejected(self) -> None:
        with self.assertRaises(VCardError):
            parse_vcards("BEGIN:VCARD\nFN:   \nEND:VCARD")

    def test_empty_email_value_is_rejected(self) -> None:
        with self.assertRaises(VCardError):
            parse_vcards("BEGIN:VCARD\nEMAIL:\nEND:VCARD")

    def test_empty_tel_value_is_rejected(self) -> None:
        with self.assertRaises(VCardError):
            parse_vcards("BEGIN:VCARD\nTEL:\nEND:VCARD")

    def test_org_with_only_separators_is_rejected(self) -> None:
        with self.assertRaises(VCardError):
            parse_vcards("BEGIN:VCARD\nORG:;;\nEND:VCARD")

    def test_non_string_input_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_vcards(None)  # type: ignore[arg-type]

    def test_error_message_does_not_echo_values(self) -> None:
        with self.assertRaises(VCardError) as ctx:
            parse_vcards("BEGIN:VCARD\nEMAIL:secret@example.com\nFN:\nEND:VCARD")
        self.assertNotIn("secret@example.com", str(ctx.exception))


class TestVCardDataclass(unittest.TestCase):
    def test_vcard_is_frozen(self) -> None:
        card = VCard()
        with self.assertRaises(dataclasses.FrozenInstanceError):
            card.fn = ("x",)  # type: ignore[misc]

    def test_defaults_are_empty_tuples(self) -> None:
        card = VCard()
        self.assertEqual((card.fn, card.org, card.tel, card.email), ((), (), (), ()))


if __name__ == "__main__":
    unittest.main()
