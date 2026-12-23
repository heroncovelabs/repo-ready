import dataclasses
import unittest

from repo_ready.vcard_basic_field_parser_n23p1 import (
    VCardContact,
    parse_vcard,
    unfold_lines,
)

CARD_V4 = """\
BEGIN:VCARD
VERSION:4.0
FN:Jane Doe
ORG:Acme Corp;Research
TEL;TYPE=work:+1-555-0100
EMAIL:jane@example.com
END:VCARD
"""

CARD_V3 = "BEGIN:VCARD\r\nVERSION:3.0\r\nFN:John Roe\r\nEND:VCARD\r\n"


class TestUnfoldLines(unittest.TestCase):
    def test_space_and_tab_continuations_are_joined(self) -> None:
        text = "FN:Jo\n hn\nNOTE:a\n\tb\n"
        self.assertEqual(unfold_lines(text), ["FN:John", "NOTE:ab", ""])

    def test_crlf_is_treated_as_line_break(self) -> None:
        self.assertEqual(unfold_lines("A:1\r\n 2\r\nB:3"), ["A:12", "B:3"])

    def test_only_one_whitespace_character_is_removed(self) -> None:
        self.assertEqual(unfold_lines("A:x\n  y"), ["A:x y"])

    def test_blank_lines_are_kept(self) -> None:
        self.assertEqual(unfold_lines("A\n\nB"), ["A", "", "B"])

    def test_empty_text_gives_one_empty_line(self) -> None:
        self.assertEqual(unfold_lines(""), [""])

    def test_leading_continuation_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "line 1"):
            unfold_lines(" orphan")

    def test_tab_continuation_joins_previous_line(self) -> None:
        self.assertEqual(unfold_lines("A:1\n\tbad"), ["A:1bad"])

    def test_non_string_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            unfold_lines(b"A:1")  # type: ignore[arg-type]


class TestParseVCardHappyPaths(unittest.TestCase):
    def test_v4_card_fields(self) -> None:
        (card,) = parse_vcard(CARD_V4)
        self.assertEqual(
            card,
            VCardContact(
                version="4.0",
                full_name="Jane Doe",
                organizations=("Acme Corp, Research",),
                telephones=("+1-555-0100",),
                emails=("jane@example.com",),
            ),
        )

    def test_v3_card_with_crlf(self) -> None:
        (card,) = parse_vcard(CARD_V3)
        self.assertEqual(card.version, "3.0")
        self.assertEqual(card.full_name, "John Roe")
        self.assertEqual(card.organizations, ())
        self.assertEqual(card.telephones, ())
        self.assertEqual(card.emails, ())

    def test_folded_fn_is_unfolded(self) -> None:
        text = "BEGIN:VCARD\nVERSION:4.0\nFN:Jane\n  Doe-Smith\nEND:VCARD"
        (card,) = parse_vcard(text)
        self.assertEqual(card.full_name, "Jane Doe-Smith")

    def test_folded_email_inside_longer_value(self) -> None:
        text = (
            "BEGIN:VCARD\nVERSION:4.0\nEMAIL:jane.doe@exa\n mple.org\nEND:VCARD"
        )
        (card,) = parse_vcard(text)
        self.assertEqual(card.emails, ("jane.doe@example.org",))

    def test_multiple_cards_in_document_order(self) -> None:
        cards = parse_vcard(CARD_V4 + CARD_V3)
        self.assertEqual([c.version for c in cards], ["4.0", "3.0"])
        self.assertEqual([c.full_name for c in cards], ["Jane Doe", "John Roe"])

    def test_multiple_telephones_and_emails_keep_order(self) -> None:
        text = (
            "BEGIN:VCARD\nVERSION:4.0\nFN:A\n"
            "TEL;TYPE=home:111\nTEL;TYPE=cell:222\n"
            "EMAIL:b@x.io\nEMAIL:a@x.io\nEND:VCARD"
        )
        (card,) = parse_vcard(text)
        self.assertEqual(card.telephones, ("111", "222"))
        self.assertEqual(card.emails, ("b@x.io", "a@x.io"))

    def test_multiple_org_properties_are_kept_separately(self) -> None:
        text = (
            "BEGIN:VCARD\nVERSION:3.0\nORG:Acme;Sales;\nORG:Initech\nEND:VCARD"
        )
        (card,) = parse_vcard(text)
        self.assertEqual(card.organizations, ("Acme, Sales", "Initech"))

    def test_first_fn_wins(self) -> None:
        text = "BEGIN:VCARD\nVERSION:4.0\nFN:First\nFN:Second\nEND:VCARD"
        (card,) = parse_vcard(text)
        self.assertEqual(card.full_name, "First")

    def test_group_prefix_and_lowercase_names(self) -> None:
        text = (
            "BEGIN:vcard\nversion:4.0\nitem1.TEL;VALUE=uri:tel:+1234\n"
            "item2.email:x@y.z\nfn:Lower\nEND:vcard"
        )
        (card,) = parse_vcard(text)
        self.assertEqual(card.full_name, "Lower")
        self.assertEqual(card.telephones, ("tel:+1234",))
        self.assertEqual(card.emails, ("x@y.z",))

    def test_untracked_properties_are_ignored(self) -> None:
        text = (
            "BEGIN:VCARD\nVERSION:4.0\nNOTE:secret\nADR:;;Street\n"
            "PHOTO:data\nUID:42\nEND:VCARD"
        )
        (card,) = parse_vcard(text)
        self.assertEqual(
            (card.full_name, card.organizations, card.telephones, card.emails),
            (None, (), (), ()),
        )

    def test_blank_lines_between_properties_are_ignored(self) -> None:
        text = "\n\nBEGIN:VCARD\n\nVERSION:4.0\n\nFN:X\n\nEND:VCARD\n\n"
        (card,) = parse_vcard(text)
        self.assertEqual(card.full_name, "X")

    def test_empty_card_has_no_fields(self) -> None:
        (card,) = parse_vcard("BEGIN:VCARD\nVERSION:3.0\nEND:VCARD")
        self.assertEqual(
            card, VCardContact("3.0", None, (), (), ())
        )


class TestParseVCardValues(unittest.TestCase):
    def _fn(self, value: str) -> str | None:
        text = f"BEGIN:VCARD\nVERSION:4.0\nFN:{value}\nEND:VCARD"
        (card,) = parse_vcard(text)
        return card.full_name

    def test_escapes_are_resolved(self) -> None:
        self.assertEqual(self._fn(r"Doe\, Jane\; \\ x"), "Doe, Jane; \\ x")

    def test_escaped_newline_becomes_line_feed(self) -> None:
        self.assertEqual(self._fn(r"A\nB"), "A\nB")
        self.assertEqual(self._fn(r"A\NB"), "A\nB")

    def test_whitespace_is_stripped(self) -> None:
        self.assertEqual(self._fn("   Jane   "), "Jane")

    def test_empty_and_whitespace_fn_is_none(self) -> None:
        self.assertIsNone(self._fn(""))
        self.assertIsNone(self._fn("   "))

    def test_empty_fn_does_not_block_later_fn(self) -> None:
        text = "BEGIN:VCARD\nVERSION:4.0\nFN:\nFN:Later\nEND:VCARD"
        (card,) = parse_vcard(text)
        self.assertEqual(card.full_name, "Later")

    def test_empty_tel_and_email_are_dropped(self) -> None:
        text = (
            "BEGIN:VCARD\nVERSION:4.0\nTEL:\nTEL:  \nEMAIL:\nEMAIL:a@b.c\n"
            "END:VCARD"
        )
        (card,) = parse_vcard(text)
        self.assertEqual(card.telephones, ())
        self.assertEqual(card.emails, ("a@b.c",))

    def test_org_components_are_filtered_and_joined(self) -> None:
        text = (
            "BEGIN:VCARD\nVERSION:4.0\nORG:;Dept;;Team\\;A\nEND:VCARD"
        )
        (card,) = parse_vcard(text)
        self.assertEqual(card.organizations, ("Dept, Team;A",))

    def test_org_with_only_separators_is_dropped(self) -> None:
        text = "BEGIN:VCARD\nVERSION:4.0\nORG:;;\nEND:VCARD"
        (card,) = parse_vcard(text)
        self.assertEqual(card.organizations, ())

    def test_value_may_contain_colons(self) -> None:
        text = "BEGIN:VCARD\nVERSION:4.0\nTEL:tel:+1-555\nEND:VCARD"
        (card,) = parse_vcard(text)
        self.assertEqual(card.telephones, ("tel:+1-555",))


class TestParseVCardEmptyAndBoundary(unittest.TestCase):
    def test_empty_and_whitespace_input_yields_no_cards(self) -> None:
        for text in ("", "   ", "\n\r\n\t\n"):
            self.assertEqual(parse_vcard(text), ())

    def test_result_is_tuple(self) -> None:
        self.assertIsInstance(parse_vcard(CARD_V4), tuple)

    def test_contact_is_frozen(self) -> None:
        (card,) = parse_vcard(CARD_V4)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            card.full_name = "other"  # type: ignore[misc]

    def test_deterministic(self) -> None:
        self.assertEqual(parse_vcard(CARD_V4), parse_vcard(CARD_V4))


class TestParseVCardErrors(unittest.TestCase):
    def assertRaisesValue(self, text: str, fragment: str) -> None:
        with self.assertRaisesRegex(ValueError, fragment):
            parse_vcard(text)

    def test_non_string_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_vcard(None)  # type: ignore[arg-type]

    def test_missing_end_is_rejected(self) -> None:
        self.assertRaisesValue("BEGIN:VCARD\nVERSION:4.0\nFN:A\n", "END:VCARD")

    def test_end_without_begin_is_rejected(self) -> None:
        self.assertRaisesValue("END:VCARD", "without BEGIN:VCARD at line 1")

    def test_nested_begin_is_rejected(self) -> None:
        self.assertRaisesValue("BEGIN:VCARD\nBEGIN:VCARD\n", "nested")

    def test_property_outside_card_is_rejected(self) -> None:
        self.assertRaisesValue("FN:Orphan\n", "outside")

    def test_missing_version_is_rejected(self) -> None:
        self.assertRaisesValue("BEGIN:VCARD\nFN:A\nEND:VCARD", "no VERSION")

    def test_unsupported_version_is_rejected(self) -> None:
        for version in ("2.1", "4", "4.01", ""):
            text = f"BEGIN:VCARD\nVERSION:{version}\nEND:VCARD"
            self.assertRaisesValue(text, "unsupported vCard version")

    def test_property_without_colon_is_rejected(self) -> None:
        self.assertRaisesValue(
            "BEGIN:VCARD\nVERSION:4.0\nFNJane\nEND:VCARD", "line 3"
        )

    def test_empty_property_name_is_rejected(self) -> None:
        self.assertRaisesValue(
            "BEGIN:VCARD\nVERSION:4.0\n:value\nEND:VCARD", "empty property name"
        )

    def test_orphan_continuation_is_rejected(self) -> None:
        self.assertRaisesValue(" BEGIN:VCARD", "no owner")

    def test_error_messages_do_not_echo_values(self) -> None:
        text = "BEGIN:VCARD\nVERSION:9.9\nEMAIL:secret@example.com\nEND:VCARD"
        with self.assertRaises(ValueError) as ctx:
            parse_vcard(text)
        self.assertNotIn("secret", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
