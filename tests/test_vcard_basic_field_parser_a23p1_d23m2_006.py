import unittest

from repo_ready.vcard_basic_field_parser_a23p1_d23m2_006 import (
    ContactCard,
    parse_vcards,
    unescape_value,
    unfold_lines,
)


class TestUnfoldLines(unittest.TestCase):
    def test_space_continuation_joins_lines(self) -> None:
        self.assertEqual(unfold_lines("FN:Jo\n hn"), ["FN:John"])

    def test_tab_continuation_joins_lines(self) -> None:
        self.assertEqual(unfold_lines("FN:Jo\n\thn"), ["FN:John"])

    def test_crlf_endings_and_blank_lines_dropped(self) -> None:
        self.assertEqual(unfold_lines("A:1\r\n\r\nB:2\r\n"), ["A:1", "B:2"])

    def test_multiple_continuations(self) -> None:
        self.assertEqual(unfold_lines("N:a\n b\n c"), ["N:abc"])

    def test_only_one_leading_whitespace_removed(self) -> None:
        self.assertEqual(unfold_lines("FN:a\n  b"), ["FN:a b"])

    def test_empty_text_gives_no_lines(self) -> None:
        self.assertEqual(unfold_lines(""), [])

    def test_continuation_without_property_raises(self) -> None:
        with self.assertRaises(ValueError):
            unfold_lines(" orphan")

    def test_non_str_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            unfold_lines(b"FN:x")  # type: ignore[arg-type]


class TestUnescapeValue(unittest.TestCase):
    def test_escaped_comma_semicolon_backslash(self) -> None:
        self.assertEqual(unescape_value(r"a\,b\;c\\d"), "a,b;c\\d")

    def test_escaped_newline(self) -> None:
        self.assertEqual(unescape_value(r"x\ny\Nz"), "x\ny\nz")

    def test_trailing_lone_backslash_kept(self) -> None:
        self.assertEqual(unescape_value("end\\"), "end\\")


class TestParseVcards(unittest.TestCase):
    def test_empty_input_gives_empty_list(self) -> None:
        self.assertEqual(parse_vcards(""), [])

    def test_basic_v4_card(self) -> None:
        text = (
            "BEGIN:VCARD\nVERSION:4.0\nFN:Jane Doe\nORG:Acme;Sales\n"
            "TEL;TYPE=work:+1 555 0100\nEMAIL:jane@example.com\nEND:VCARD\n"
        )
        cards = parse_vcards(text)
        self.assertEqual(
            cards,
            [
                ContactCard(
                    fn=("Jane Doe",),
                    org=("Acme, Sales",),
                    tel=("+1 555 0100",),
                    email=("jane@example.com",),
                    version="4.0",
                )
            ],
        )

    def test_v3_card_without_version_field_value(self) -> None:
        cards = parse_vcards("BEGIN:VCARD\nVERSION:3.0\nFN:Bob\nEND:VCARD")
        self.assertEqual(cards[0].version, "3.0")
        self.assertEqual(cards[0].fn, ("Bob",))

    def test_card_without_version_has_none(self) -> None:
        cards = parse_vcards("BEGIN:VCARD\nFN:Bob\nEND:VCARD")
        self.assertIsNone(cards[0].version)

    def test_folded_fn_is_unfolded(self) -> None:
        text = "BEGIN:VCARD\nFN:Mary\n  Ann\nEND:VCARD"
        self.assertEqual(parse_vcards(text)[0].fn, ("Mary Ann",))

    def test_folded_email_with_tab(self) -> None:
        text = "BEGIN:VCARD\nEMAIL:a@ex\n\tample.org\nEND:VCARD"
        self.assertEqual(parse_vcards(text)[0].email, ("a@example.org",))

    def test_multiple_cards_in_order(self) -> None:
        text = (
            "BEGIN:VCARD\nFN:One\nEND:VCARD\n"
            "BEGIN:VCARD\nFN:Two\nEND:VCARD\n"
        )
        cards = parse_vcards(text)
        self.assertEqual([c.fn for c in cards], [("One",), ("Two",)])

    def test_repeated_tel_and_email_kept_in_order(self) -> None:
        text = (
            "BEGIN:VCARD\nTEL;TYPE=home:111\nTEL;TYPE=cell:222\n"
            "EMAIL:a@x.com\nEMAIL:b@x.com\nEND:VCARD"
        )
        card = parse_vcards(text)[0]
        self.assertEqual(card.tel, ("111", "222"))
        self.assertEqual(card.email, ("a@x.com", "b@x.com"))

    def test_group_prefix_ignored(self) -> None:
        text = "BEGIN:VCARD\nitem1.TEL:555\nitem2.EMAIL:z@z.z\nEND:VCARD"
        card = parse_vcards(text)[0]
        self.assertEqual(card.tel, ("555",))
        self.assertEqual(card.email, ("z@z.z",))

    def test_lowercase_property_names_accepted(self) -> None:
        text = "begin:vcard\nfn:Lower\nend:vcard"
        self.assertEqual(parse_vcards(text)[0].fn, ("Lower",))

    def test_quoted_parameter_with_colon(self) -> None:
        text = 'BEGIN:VCARD\nTEL;LABEL="a:b":777\nEND:VCARD'
        self.assertEqual(parse_vcards(text)[0].tel, ("777",))

    def test_org_drops_empty_components(self) -> None:
        text = "BEGIN:VCARD\nORG:Acme;;Research;\nEND:VCARD"
        self.assertEqual(parse_vcards(text)[0].org, ("Acme, Research",))

    def test_org_single_component(self) -> None:
        text = "BEGIN:VCARD\nORG:Solo Corp\nEND:VCARD"
        self.assertEqual(parse_vcards(text)[0].org, ("Solo Corp",))

    def test_org_escaped_semicolon_kept_inside_component(self) -> None:
        text = "BEGIN:VCARD\nORG:A\\;B;C\nEND:VCARD"
        self.assertEqual(parse_vcards(text)[0].org, ("A;B, C",))

    def test_fn_unescapes_comma(self) -> None:
        text = "BEGIN:VCARD\nFN:Doe\\, Jane\nEND:VCARD"
        self.assertEqual(parse_vcards(text)[0].fn, ("Doe, Jane",))

    def test_value_is_stripped(self) -> None:
        text = "BEGIN:VCARD\nFN:  Padded  \nEND:VCARD"
        self.assertEqual(parse_vcards(text)[0].fn, ("Padded",))

    def test_unrelated_properties_ignored(self) -> None:
        text = "BEGIN:VCARD\nNOTE:hello\nURL:http://x\nFN:Only\nEND:VCARD"
        card = parse_vcards(text)[0]
        self.assertEqual(card, ContactCard(fn=("Only",)))

    def test_missing_fields_are_empty_tuples(self) -> None:
        card = parse_vcards("BEGIN:VCARD\nEND:VCARD")[0]
        self.assertEqual(card.fn, ())
        self.assertEqual(card.org, ())
        self.assertEqual(card.tel, ())
        self.assertEqual(card.email, ())

    def test_non_str_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_vcards(None)  # type: ignore[arg-type]

    def test_unterminated_card_raises(self) -> None:
        with self.assertRaises(ValueError):
            parse_vcards("BEGIN:VCARD\nFN:x")

    def test_end_without_begin_raises(self) -> None:
        with self.assertRaises(ValueError):
            parse_vcards("END:VCARD")

    def test_nested_begin_raises(self) -> None:
        with self.assertRaises(ValueError):
            parse_vcards("BEGIN:VCARD\nBEGIN:VCARD\nEND:VCARD")

    def test_property_outside_card_raises(self) -> None:
        with self.assertRaises(ValueError):
            parse_vcards("FN:Loose")

    def test_unsupported_version_raises(self) -> None:
        with self.assertRaises(ValueError):
            parse_vcards("BEGIN:VCARD\nVERSION:2.1\nEND:VCARD")

    def test_empty_fn_raises(self) -> None:
        with self.assertRaises(ValueError):
            parse_vcards("BEGIN:VCARD\nFN:   \nEND:VCARD")

    def test_empty_email_raises(self) -> None:
        with self.assertRaises(ValueError):
            parse_vcards("BEGIN:VCARD\nEMAIL:\nEND:VCARD")

    def test_org_all_empty_components_raises(self) -> None:
        with self.assertRaises(ValueError):
            parse_vcards("BEGIN:VCARD\nORG:;;\nEND:VCARD")

    def test_line_without_colon_raises(self) -> None:
        with self.assertRaises(ValueError):
            parse_vcards("BEGIN:VCARD\nFNJane\nEND:VCARD")

    def test_begin_with_wrong_value_raises(self) -> None:
        with self.assertRaises(ValueError):
            parse_vcards("BEGIN:VCARDX\nEND:VCARD")


if __name__ == "__main__":
    unittest.main()
