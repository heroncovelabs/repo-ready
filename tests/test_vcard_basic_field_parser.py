import dataclasses
import unittest

from repo_ready.vcard_basic_field_parser import VCard, parse_vcards

BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"


def card(*lines: str, version: str = "4.0") -> str:
    body = ["BEGIN:VCARD", f"VERSION:{version}", *lines, "END:VCARD"]
    return "\r\n".join(body) + "\r\n"


def only(*lines: str, version: str = "4.0") -> VCard:
    (result,) = parse_vcards(card(*lines, version=version))
    return result


class TestFields(unittest.TestCase):
    def test_vcard_3(self) -> None:
        result = only(
            "N:Doe;Jane;;;",
            "FN:Jane Doe",
            "ORG:Example Inc.;Research",
            "TEL;TYPE=WORK,VOICE:+1-555-0100",
            "EMAIL;TYPE=INTERNET:jane@example.com",
            version="3.0",
        )
        self.assertEqual(
            result,
            VCard(
                version="3.0",
                fn=("Jane Doe",),
                org=(("Example Inc.", "Research"),),
                tel=("+1-555-0100",),
                email=("jane@example.com",),
            ),
        )

    def test_vcard_4_uri_and_quoted_parameters(self) -> None:
        result = only(
            'TEL;VALUE=uri;TYPE="voice,home":tel:+1-555-0101;ext=102',
            'EMAIL;X-LABEL="a:b;c":jane@example.com',
        )
        self.assertEqual(result.tel, ("tel:+1-555-0101;ext=102",))
        self.assertEqual(result.email, ("jane@example.com",))

    def test_repeated_values_keep_document_order(self) -> None:
        result = only("EMAIL:z@example.com", "EMAIL:a@example.com")
        self.assertEqual(result.email, ("z@example.com", "a@example.com"))

    def test_names_are_case_insensitive_and_groups_allowed(self) -> None:
        text = (
            "begin:vcard\nversion:3.0\nfn:A\nitem1.Email:a@example.com\nend:vcard\n"
        )
        (result,) = parse_vcards(text)
        self.assertEqual((result.fn, result.email), (("A",), ("a@example.com",)))

    def test_missing_empty_and_other_properties(self) -> None:
        result = only("FN:", "ORG:;", "NOTE:hello", "X-FN:no")
        self.assertEqual(result, VCard("4.0", (), (), (), ()))

    def test_escapes(self) -> None:
        result = only(
            r"FN:Doe\, Jane\; PhD\nLine\NTwo \\n \q",
            r"ORG:A\;B;;C\\;D",
        )
        self.assertEqual(result.fn, ("Doe, Jane; PhD\nLine\nTwo \\n \\q",))
        self.assertEqual(result.org, (("A;B", "", "C\\", "D"),))

    def test_multiple_cards_blank_lines_and_bom(self) -> None:
        text = BOM + card("FN:A") + "\r\n" + card("FN:B", version="3.0")
        self.assertEqual([c.fn for c in parse_vcards(text)], [("A",), ("B",)])

    def test_empty_input(self) -> None:
        for data in ("", "\r\n\r\n", BOM, b""):
            self.assertEqual(parse_vcards(data), ())

    def test_result_is_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            only().version = "3.0"  # type: ignore[misc]


class TestUnfolding(unittest.TestCase):
    def test_space_and_tab_folds_for_each_line_ending(self) -> None:
        lines = ["BEGIN:VCARD", "VERSION:4.0", "FN:Ja", " ne D", "\toe", "END:VCARD"]
        for newline in ("\r\n", "\n", "\r"):
            (result,) = parse_vcards(newline.join(lines))
            self.assertEqual(result.fn, ("Jane Doe",))

    def test_only_one_whitespace_character_is_removed(self) -> None:
        self.assertEqual(only("FN:Jane", "  Doe").fn, ("Jane Doe",))

    def test_folds_inside_name_parameter_and_escape(self) -> None:
        result = only(
            "EMA",
            " IL;TY",
            " PE=work:a@exa",
            " mple.com",
            "FN:A\\",
            " ,B",
        )
        self.assertEqual(result.email, ("a@example.com",))
        self.assertEqual(result.fn, ("A,B",))

    def test_unicode_line_separator_is_not_a_break(self) -> None:
        self.assertEqual(only("FN:A\u2028B").fn, ("A\u2028B",))

    def test_bytes_fold_inside_multi_octet_character(self) -> None:
        encoded = "é".encode("utf-8")
        data = (
            b"BEGIN:VCARD\r\nVERSION:4.0\r\nFN:Ren"
            + encoded[:1]
            + b"\r\n "
            + encoded[1:]
            + b"\r\nEND:VCARD\r\n"
        )
        self.assertEqual(parse_vcards(data)[0].fn, ("René",))


class TestErrors(unittest.TestCase):
    def assert_error(self, data: str | bytes, pattern: str) -> None:
        with self.assertRaisesRegex(ValueError, pattern) as ctx:
            parse_vcards(data)
        self.assertNotIn("secret", str(ctx.exception))

    def test_structure(self) -> None:
        self.assert_error("FN:secret\n", "outside a vCard at line 1")
        self.assert_error("BEGIN:VCARD\nVERSION:4.0\n", "unterminated")
        self.assert_error("BEGIN:VCARD\nBEGIN:VCARD\n", "unexpected BEGIN at line 2")
        self.assert_error("BEGIN:VCARD\nEND:secret\n", "unexpected END at line 2")
        self.assert_error(" secret\n", "continuation")

    def test_malformed_line_reports_first_physical_line(self) -> None:
        self.assert_error(card("FN:a", " b", "secret", " more"), "at line 5$")

    def test_version(self) -> None:
        self.assert_error(card(version="2.1"), "VERSION")
        self.assert_error(card("VERSION:4.0"), "VERSION")
        self.assert_error("BEGIN:VCARD\nFN:secret\nEND:VCARD\n", "VERSION")

    def test_invalid_utf8(self) -> None:
        self.assert_error(b"BEGIN:VCARD\nFN:secret\xff\n", "invalid UTF-8 at line 2")

    def test_wrong_type(self) -> None:
        with self.assertRaises(TypeError):
            parse_vcards(None)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
