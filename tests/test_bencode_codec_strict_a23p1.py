import unittest

from repo_ready.bencode_codec_strict_a23p1 import (
    DEFAULT_MAX_DEPTH,
    BencodeError,
    decode,
    encode,
)


class TestEncode(unittest.TestCase):
    def test_integers(self) -> None:
        self.assertEqual(encode(0), b"i0e")
        self.assertEqual(encode(42), b"i42e")
        self.assertEqual(encode(-7), b"i-7e")
        self.assertEqual(encode(2**64), b"i18446744073709551616e")

    def test_byte_strings(self) -> None:
        self.assertEqual(encode(b""), b"0:")
        self.assertEqual(encode(b"spam"), b"4:spam")
        self.assertEqual(encode(bytearray(b"ab")), b"2:ab")
        self.assertEqual(encode(b"\x00\xff:e"), b"4:\x00\xff:e")

    def test_lists_and_tuples(self) -> None:
        self.assertEqual(encode([]), b"le")
        self.assertEqual(encode([b"spam", 1]), b"l4:spami1ee")
        self.assertEqual(encode((1, (2,))), b"li1eli2eee")

    def test_dict_keys_sorted_by_raw_bytes(self) -> None:
        value = {b"zeta": 1, b"Zeta": 2, b"a": [], b"\xff": b"", b"ab": {}}
        self.assertEqual(
            encode(value), b"d4:Zetai2e1:ale2:abde4:zetai1e1:\xff0:e"
        )

    def test_dict_output_independent_of_insertion_order(self) -> None:
        first = {b"b": 1, b"a": 2}
        second = {b"a": 2, b"b": 1}
        self.assertEqual(encode(first), encode(second))
        self.assertEqual(encode(first), b"d1:ai2e1:bi1ee")

    def test_nested_structure(self) -> None:
        value = {b"info": {b"length": 10, b"name": b"f"}, b"list": [[], {}]}
        self.assertEqual(
            encode(value), b"d4:infod6:lengthi10e4:name1:fe4:listlledeee"
        )

    def test_rejects_unsupported_types(self) -> None:
        for value in ("text", 1.5, None, True, False, {1, 2}, object()):
            with self.subTest(value=value):
                with self.assertRaises(BencodeError):
                    encode(value)

    def test_rejects_non_bytes_dict_keys(self) -> None:
        for value in ({"a": 1}, {1: 1}, {(b"a",): 1}):
            with self.subTest(value=value):
                with self.assertRaisesRegex(BencodeError, "keys must be bytes"):
                    encode(value)

    def test_rejects_unsupported_nested_values(self) -> None:
        with self.assertRaises(BencodeError):
            encode([1, [b"ok", "bad"]])
        with self.assertRaises(BencodeError):
            encode({b"k": None})

    def test_depth_limit(self) -> None:
        self.assertEqual(encode([[]], max_depth=2), b"llee")
        with self.assertRaisesRegex(BencodeError, "depth"):
            encode([[]], max_depth=1)
        self.assertEqual(encode(5, max_depth=0), b"i5e")
        with self.assertRaisesRegex(BencodeError, "depth"):
            encode({}, max_depth=0)

    def test_cyclic_structure_fails_cleanly(self) -> None:
        cyclic: list[object] = []
        cyclic.append(cyclic)
        with self.assertRaisesRegex(BencodeError, "depth"):
            encode(cyclic)

    def test_invalid_max_depth(self) -> None:
        for bad in (-1, True, 1.0):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    encode(1, max_depth=bad)  # type: ignore[arg-type]


class TestDecode(unittest.TestCase):
    def test_integers(self) -> None:
        self.assertEqual(decode(b"i0e"), 0)
        self.assertEqual(decode(b"i42e"), 42)
        self.assertEqual(decode(b"i-7e"), -7)
        self.assertEqual(decode(b"i18446744073709551616e"), 2**64)

    def test_byte_strings(self) -> None:
        self.assertEqual(decode(b"0:"), b"")
        self.assertEqual(decode(b"4:spam"), b"spam")
        self.assertEqual(decode(b"4:\x00\xff:e"), b"\x00\xff:e")
        self.assertEqual(decode(b"10:0123456789"), b"0123456789")

    def test_containers(self) -> None:
        self.assertEqual(decode(b"le"), [])
        self.assertEqual(decode(b"de"), {})
        self.assertEqual(decode(b"l4:spami1ee"), [b"spam", 1])
        self.assertEqual(
            decode(b"d4:infod6:lengthi10e4:name1:fe4:listlledeee"),
            {b"info": {b"length": 10, b"name": b"f"}, b"list": [[], {}]},
        )

    def test_accepts_bytes_like_input(self) -> None:
        self.assertEqual(decode(bytearray(b"i1e")), 1)
        self.assertEqual(decode(memoryview(b"1:x")), b"x")

    def test_rejects_non_bytes_input(self) -> None:
        for bad in ("i1e", 1, None, [b"i1e"]):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    decode(bad)  # type: ignore[arg-type]

    def test_rejects_non_canonical_integers(self) -> None:
        cases = {
            b"i03e": "leading zero",
            b"i-03e": "leading zero",
            b"i00e": "leading zero",
            b"i-0e": "negative zero",
            b"ie": "invalid number",
            b"i-e": "invalid number",
            b"i+1e": "invalid number",
            b"i 1e": "invalid number",
            b"i1 e": "invalid number",
            b"i1_0e": "invalid number",
            b"i--1e": "invalid number",
            b"i1.0e": "invalid number",
            b"i\xd9\xa1e": "invalid number",
        }
        for data, message in cases.items():
            with self.subTest(data=data):
                with self.assertRaisesRegex(BencodeError, message):
                    decode(data)

    def test_rejects_non_canonical_string_lengths(self) -> None:
        cases = {
            b"01:a": "leading zero",
            b"00:": "leading zero",
            b"-1:a": "invalid token",
            b"1a:x": "invalid number",
            b"5:abc": "truncated",
            b"3abc": "missing ':'",
        }
        for data, message in cases.items():
            with self.subTest(data=data):
                with self.assertRaisesRegex(BencodeError, message):
                    decode(data)

    def test_rejects_unsorted_dict_keys(self) -> None:
        with self.assertRaisesRegex(BencodeError, "unsorted"):
            decode(b"d1:bi1e1:ai2ee")
        with self.assertRaisesRegex(BencodeError, "unsorted"):
            decode(b"d2:abi1e1:ai2ee")
        with self.assertRaisesRegex(BencodeError, "unsorted"):
            decode(b"d1:ai1e1:Bi2ee")

    def test_rejects_duplicate_dict_keys(self) -> None:
        with self.assertRaisesRegex(BencodeError, "duplicate"):
            decode(b"d1:ai1e1:ai2ee")

    def test_rejects_non_string_dict_keys(self) -> None:
        for data in (b"di1ei2ee", b"dlei1ee", b"ddei1ee"):
            with self.subTest(data=data):
                with self.assertRaisesRegex(BencodeError, "not a byte string"):
                    decode(data)

    def test_rejects_dict_key_without_value(self) -> None:
        with self.assertRaisesRegex(BencodeError, "invalid token"):
            decode(b"d1:ae")
        with self.assertRaisesRegex(BencodeError, "unexpected end"):
            decode(b"d1:a")

    def test_rejects_truncated_input(self) -> None:
        cases = {
            b"": "unexpected end",
            b"i": "unterminated integer",
            b"i12": "unterminated integer",
            b"l": "unterminated list",
            b"li1e": "unterminated list",
            b"d": "unterminated dictionary",
            b"d1:ai1e": "unterminated dictionary",
            b"4:spa": "truncated",
            b"4": "missing ':'",
        }
        for data, message in cases.items():
            with self.subTest(data=data):
                with self.assertRaisesRegex(BencodeError, message):
                    decode(data)

    def test_rejects_trailing_data(self) -> None:
        for data in (b"i1ei2e", b"lee", b"4:spamx", b"de\n"):
            with self.subTest(data=data):
                with self.assertRaisesRegex(BencodeError, "trailing data"):
                    decode(data)

    def test_rejects_invalid_tokens(self) -> None:
        for data in (b"x", b"e", b"lxe", b" i1e", b"I1e"):
            with self.subTest(data=data):
                with self.assertRaisesRegex(BencodeError, "invalid token"):
                    decode(data)

    def test_depth_limit(self) -> None:
        self.assertEqual(decode(b"llee", max_depth=2), [[]])
        with self.assertRaisesRegex(BencodeError, "depth"):
            decode(b"llee", max_depth=1)
        self.assertEqual(decode(b"i5e", max_depth=0), 5)
        with self.assertRaisesRegex(BencodeError, "depth"):
            decode(b"de", max_depth=0)

    def test_deeply_nested_input_fails_cleanly(self) -> None:
        depth = DEFAULT_MAX_DEPTH + 1
        with self.assertRaisesRegex(BencodeError, "depth"):
            decode(b"l" * depth + b"e" * depth)
        hostile = b"l" * 100_000
        with self.assertRaisesRegex(BencodeError, "depth"):
            decode(hostile)

    def test_invalid_max_depth(self) -> None:
        with self.assertRaises(ValueError):
            decode(b"i1e", max_depth=-1)

    def test_errors_are_value_errors(self) -> None:
        self.assertTrue(issubclass(BencodeError, ValueError))


class TestRoundTrip(unittest.TestCase):
    def test_value_round_trip(self) -> None:
        values: list[object] = [
            0,
            -1,
            10**30,
            b"",
            b"\x00" * 3,
            [],
            {},
            [1, [2, [3, {b"k": b"v"}]]],
            {b"announce": b"http://tracker", b"info": {b"pieces": b"\x01" * 20}},
        ]
        for value in values:
            with self.subTest(value=value):
                self.assertEqual(decode(encode(value)), value)

    def test_canonical_bytes_round_trip(self) -> None:
        samples = [
            b"i-42e",
            b"0:",
            b"l4:spam4:eggse",
            b"d3:cow3:moo4:spam4:eggse",
            b"d4:spaml1:a1:bee",
            b"d1:ad1:bd1:cleeee",
        ]
        for data in samples:
            with self.subTest(data=data):
                self.assertEqual(encode(decode(data)), data)

    def test_tuple_decodes_as_list(self) -> None:
        self.assertEqual(decode(encode((1, b"a"))), [1, b"a"])


if __name__ == "__main__":
    unittest.main()
