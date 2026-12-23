import unittest

from repo_ready.vcard_basic_field_parser_a23p2_d23m2_115 import (
    VCardParseError,
    parse_vcard,
    parse_vcards,
    unfold,
)

BASIC = (
    "BEGIN:VCARD\r\nVERSION:4.0\r\nFN:Jane Doe\r\n"
    "ORG:Acme\\, Inc.;R&D\r\nTEL;TYPE=work:+1-555-0100\r\n"
    "EMAIL;TYPE=\"a;b\":jane@example.com\r\nEND:VCARD\r\n"
)


class TestVCard(unittest.TestCase):
    def test_basic(self) -> None:
        c = parse_vcard(BASIC)
        self.assertEqual(c.version, "4.0")
        self.assertEqual(c.fn, ("Jane Doe",))
        self.assertEqual(c.org, (("Acme, Inc.", "R&D"),))
        self.assertEqual(c.tel[0].value, "+1-555-0100")
        self.assertEqual(c.tel[0].params, (("TYPE", "work"),))
        self.assertEqual(c.email[0].params, (("TYPE", "a;b"),))

    def test_unfold(self) -> None:
        self.assertEqual(unfold("A:ab\r\n cd\n\tef\nB:1"), ["A:abcdef", "B:1"])
        c = parse_vcard("BEGIN:VCARD\nVERSION:3.0\nFN:Jane\n  Doe\nEND:VCARD")
        self.assertEqual(c.fn, ("Jane Doe",))

    def test_case_group_and_ignored(self) -> None:
        c = parse_vcard("begin:vcard\nversion:3.0\nitem1.fn:X\nNOTE:z\nEND:VCARD")
        self.assertEqual(c.fn, ("X",))
        self.assertEqual(c.tel, ())

    def test_multiple(self) -> None:
        t = "BEGIN:VCARD\nVERSION:3.0\nFN:A\nEND:VCARD\nBEGIN:VCARD\nVERSION:4.0\nFN:B\nEND:VCARD\n"
        self.assertEqual([c.fn[0] for c in parse_vcards(t)], ["A", "B"])
        with self.assertRaises(VCardParseError):
            parse_vcard(t)

    def test_deterministic(self) -> None:
        self.assertEqual(parse_vcard(BASIC), parse_vcard(BASIC))

    def test_errors(self) -> None:
        bad = [
            "",
            "FN:x",
            " continued\nBEGIN:VCARD",
            "BEGIN:VCARD\nVERSION:2.1\nFN:x\nEND:VCARD",
            "BEGIN:VCARD\nFN:x\nEND:VCARD",
            "BEGIN:VCARD\nVERSION:4.0\nEND:VCARD",
            "BEGIN:VCARD\nVERSION:4.0\nFN:x",
            "BEGIN:VCARD\nBEGIN:VCARD\n",
            "BEGIN:VCARD\nVERSION:4.0\nVERSION:4.0\nFN:x\nEND:VCARD",
            "BEGIN:VCARD\nVERSION:4.0\nnocolon\nEND:VCARD",
            "BEGIN:VCARD\nVERSION:4.0\nFN:x\nTEL;bad:1\nEND:VCARD",
            "BEGIN:VCARD\nVERSION:4.0\nFN:x\nTEL;TYPE=\"a:1\nEND:VCARD",
            "BEGIN:VCARD\nVERSION:4.0\nFN:x\n:v\nEND:VCARD",
            "BEGIN:OTHER\nEND:OTHER",
        ]
        for text in bad:
            with self.subTest(text=text), self.assertRaises(VCardParseError):
                parse_vcards(text)
        with self.assertRaises(VCardParseError):
            parse_vcards(None)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
