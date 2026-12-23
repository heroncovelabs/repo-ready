import unittest

from repo_ready.vcard_basic_field_parser_m23p1 import (
    VCardParseError,
    VCardProperty,
    parse_vcard,
    parse_vcards,
    unfold_lines,
)

BASIC = (
    "BEGIN:VCARD\r\nVERSION:4.0\r\nFN:Ann Lee\r\n"
    "ORG:Acme\\, Inc;Research\r\n"
    "TEL;TYPE=work,voice:+1-555-0100\r\n"
    "EMAIL;type=\"home\":ann@example.com\r\n"
    "NOTE:ignored\r\nEND:VCARD\r\n"
)


class TestVCard(unittest.TestCase):
    def test_basic(self) -> None:
        c = parse_vcard(BASIC)
        self.assertEqual(c.version, "4.0")
        self.assertEqual(c.formatted_name, "Ann Lee")
        self.assertEqual(c.organizations, (("Acme, Inc", "Research"),))
        self.assertEqual(c.telephones, (VCardProperty("+1-555-0100", ("WORK", "VOICE")),))
        self.assertEqual(c.emails, (VCardProperty("ann@example.com", ("HOME",)),))

    def test_unfold(self) -> None:
        self.assertEqual(unfold_lines("A:1\n 2\n\t3\n\nB:x"), ["A:123", "B:x"])
        c = parse_vcard("BEGIN:VCARD\nVERSION:3.0\nFN:Ann\n  Lee\nEND:VCARD")
        self.assertEqual(c.formatted_name, "Ann Lee")

    def test_multiple_and_groups(self) -> None:
        t = "BEGIN:VCARD\nVERSION:3.0\nFN:A\nEND:VCARD\nBEGIN:VCARD\nVERSION:4.0\nitem1.FN:B\nTEL:1\nTEL:2\nEND:VCARD\n"
        cards = parse_vcards(t)
        self.assertEqual([c.formatted_name for c in cards], ["A", "B"])
        self.assertEqual([p.value for p in cards[1].telephones], ["1", "2"])
        self.assertEqual(cards[0].telephones, ())

    def test_escapes_and_quoted_params(self) -> None:
        c = parse_vcard('BEGIN:VCARD\nVERSION:4.0\nFN:A\\nB\\;C\nTEL;TYPE="a:b":9\nEND:VCARD')
        self.assertEqual(c.formatted_name, "A\nB;C")
        self.assertEqual(c.telephones[0].value, "9")

    def test_deterministic(self) -> None:
        self.assertEqual(parse_vcards(BASIC), parse_vcards(BASIC))

    def test_errors(self) -> None:
        bad = [
            "",
            "FN:x",
            "BEGIN:VCARD\nVERSION:4.0\nFN:x",
            "BEGIN:VCARD\nVERSION:2.1\nFN:x\nEND:VCARD",
            "BEGIN:VCARD\nFN:x\nVERSION:4.0\nEND:VCARD",
            "BEGIN:VCARD\nVERSION:4.0\nEND:VCARD",
            "BEGIN:VCARD\nVERSION:4.0\nFN:a\nFN:b\nEND:VCARD",
            "BEGIN:VCARD\nVERSION:4.0\nFN:a\nbogus\nEND:VCARD",
            "BEGIN:VCARD\nVERSION:4.0\nFN:a\nTEL;TYPE:1\nEND:VCARD",
            "BEGIN:VCARD\nVERSION:4.0\nFN:a\n:x\nEND:VCARD",
            "BEGIN:VCARD\nBEGIN:VCARD\nEND:VCARD",
            "END:VCARD",
            " folded:first\nBEGIN:VCARD",
        ]
        for text in bad:
            with self.subTest(text=text):
                with self.assertRaises(VCardParseError):
                    parse_vcards(text)

    def test_non_string_and_single(self) -> None:
        with self.assertRaises(VCardParseError):
            parse_vcards(b"x")  # type: ignore[arg-type]
        two = "BEGIN:VCARD\nVERSION:4.0\nFN:a\nEND:VCARD\n" * 2
        with self.assertRaises(VCardParseError):
            parse_vcard(two)


if __name__ == "__main__":
    unittest.main()
