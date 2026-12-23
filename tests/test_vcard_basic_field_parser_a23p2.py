import unittest

from repo_ready.vcard_basic_field_parser_a23p2 import (
    VCardParseError,
    parse_vcards,
    unfold_lines,
)

BASIC = (
    "BEGIN:VCARD\r\nVERSION:4.0\r\nFN:Ada Lovelace\r\n"
    "ORG:Analytical\\, Inc;Research\r\n"
    "TEL;TYPE=work:+1-555-0100\r\nEMAIL:ada@example.com\r\n"
    "NOTE:ignored\r\nEND:VCARD\r\n"
)


class TestVCard(unittest.TestCase):
    def test_basic(self) -> None:
        (c,) = parse_vcards(BASIC)
        self.assertEqual(c.version, "4.0")
        self.assertEqual(c.formatted_names, ("Ada Lovelace",))
        self.assertEqual(c.organizations, (("Analytical, Inc", "Research"),))
        self.assertEqual(c.telephones, ("+1-555-0100",))
        self.assertEqual(c.emails, ("ada@example.com",))

    def test_unfold(self) -> None:
        self.assertEqual(unfold_lines("A:b\n c\n\td\nE:f"), ["A:bcd", "E:f"])

    def test_folded_fn_v3(self) -> None:
        t = "BEGIN:VCARD\nVERSION:3.0\nFN:Ada Love\n lace\nEND:VCARD"
        self.assertEqual(parse_vcards(t)[0].formatted_names, ("Ada Lovelace",))

    def test_multiple_and_groups_case(self) -> None:
        t = (
            "begin:vcard\nversion:3.0\nitem1.tel:1\nTEL:2\nfn:A\nend:vcard\n"
            "BEGIN:VCARD\nVERSION:4.0\nEND:VCARD\n"
        )
        a, b = parse_vcards(t)
        self.assertEqual(a.telephones, ("1", "2"))
        self.assertEqual(b.emails, ())

    def test_quoted_param_colon(self) -> None:
        t = 'BEGIN:VCARD\nVERSION:4.0\nTEL;X="a:b":123\nEND:VCARD'
        self.assertEqual(parse_vcards(t)[0].telephones, ("123",))

    def test_escapes(self) -> None:
        t = "BEGIN:VCARD\nVERSION:4.0\nFN:a\\nb\\\\c\nEND:VCARD"
        self.assertEqual(parse_vcards(t)[0].formatted_names, ("a\nb\\c",))

    def test_errors(self) -> None:
        bad = [
            "",
            "FN:x",
            " continuation",
            "BEGIN:VCARD\nVERSION:2.1\nEND:VCARD",
            "BEGIN:VCARD\nFN:x\nEND:VCARD",
            "BEGIN:VCARD\nVERSION:4.0\nFN:x",
            "BEGIN:VCARD\nVERSION:4.0\nEND:VCARD\nFN:x",
            "BEGIN:VCARD\nVERSION:4.0\nVERSION:4.0\nEND:VCARD",
            "BEGIN:VCARD\nVERSION:4.0\nBEGIN:VCARD\nEND:VCARD",
            "BEGIN:VCARD\nVERSION:4.0\nnocolon\nEND:VCARD",
            "BEGIN:VCARD\nVERSION:4.0\nbad name:x\nEND:VCARD",
            "BEGIN:VCARD\nVERSION:4.0\nEND:OTHER",
            "BEGIN:VCARD\nVERSION:4.0\nFN:x\nVERSION:3.0\nEND:VCARD",
        ]
        for text in bad:
            with self.subTest(text=text), self.assertRaises(VCardParseError):
                parse_vcards(text)

    def test_non_string(self) -> None:
        with self.assertRaises(VCardParseError):
            parse_vcards(None)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
