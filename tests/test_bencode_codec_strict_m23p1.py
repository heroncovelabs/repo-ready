import unittest

from repo_ready.bencode_codec_strict_m23p1 import (
    DEFAULT_MAX_DEPTH,
    BencodeDecodeError,
    BencodeEncodeError,
    BencodeError,
    decode,
    encode,
)


class EncodeTestCase(unittest.TestCase):
    def test_integers(self) -> None:
        self.assertEqual(encode(0), b"i0e")
        self.assertEqual(encode(42), b"i42e")
        self.assertEqual(encode(-7), b"i-7e")
        self.assertEqual(encode(2**80), b"i1208925819614629174706176e")

    def test_byte_strings(self) -> None:
        self.assertEqual(encode(b""), b"0:")
        self.assertEqual(encode(b"spam"), b"4:spam")
        self.assertEqual(encode(bytearray(b"ab")), b"2:ab")
        self.assertEqual(encode(b"\x00\xff:e"), b"4:\x00\xff:e")

    def test_lists_and_tuples(self) -> None:
        self.assertEqual(encode([]), b"le")
        self.assertEqual(encode([b"spam", 1, [b"x"]]), b"l4:spami1el1:xee")
        self.assertEqual(encode((1, 2)), b"li1ei2ee")

    def test_dict_keys_are_sorted_by_raw_bytes(self) -> None:
        value = {b"zeta": 1, b"Zeta": 2, b"a": [], b"\xff": b"", b"ab": {}}
        self.assertEqual(encode(value), b"d4:Zetai2e1:ale2:abde4:zetai1e1:\xff0:e")

    def test_empty_dict(self) -> None:
        self.assertEqual(encode({}), b"de")

    def test_output_is_independent_of_insertion_order(self) -> None:
        first = {b"b": 1, b"a": 2, b"c": 3}
        second = {b"c": 3, b"a": 2, b"b": 1}
        self.assertEqual(encode(first), encode(second))
        self.assertEqual(encode(first), b"d1:ai2e1:bi1e1:ci3ee")

    def test_rejects_unsupported_types(self) -> None:
        for value in ("text", 1.5, None, {1, 2}, object()):
            with self.subTest(value=value):
                with self.assertRaises(BencodeEncodeError):
                    encode(value)

    def test_rejects_bool(self) -> None:
        for value in (True, False, [True], {b"k": False}):
            with self.subTest(value=value):
                with self.assertRaises(BencodeEncodeError):
                    encode(value)

    def test_rejects_integer_beyond_int_conversion_limit(self) -> None:
        with self.assertRaises(BencodeEncodeError):
            encode(10**5000)

    def test_rejects_non_bytes_dict_keys(self) -> None:
        for value in ({"key": 1}, {1: b"x"}, {(b"k",): 1}, {b"ok": 1, "bad": 2}):
            with self.subTest(value=value):
                with self.assertRaises(BencodeEncodeError):
                    encode(value)

    def test_rejects_nested_unsupported_value(self) -> None:
        with self.assertRaises(BencodeEncodeError):
            encode([1, [b"ok", "not bytes"]])

    def test_max_depth(self) -> None:
        self.assertEqual(encode([[[]]], max_depth=3), b"llleee")
        with self.assertRaises(BencodeEncodeError):
            encode([[[]]], max_depth=2)
        self.assertEqual(encode(5, max_depth=1), b"i5e")

    def test_self_referencing_container_is_rejected(self) -> None:
        cyclic: list[object] = []
        cyclic.append(cyclic)
        with self.assertRaises(BencodeEncodeError):
            encode(cyclic)

    def test_invalid_max_depth(self) -> None:
        for max_depth in (0, -1, True, 1.5):
            with self.subTest(max_depth=max_depth):
                with self.assertRaises(ValueError):
                    encode(1, max_depth=max_depth)  # type: ignore[arg-type]


class DecodeTestCase(unittest.TestCase):
    def test_integers(self) -> None:
        self.assertEqual(decode(b"i0e"), 0)
        self.assertEqual(decode(b"i42e"), 42)
        self.assertEqual(decode(b"i-7e"), -7)
        self.assertEqual(decode(b"i1208925819614629174706176e"), 2**80)

    def test_byte_strings(self) -> None:
        self.assertEqual(decode(b"0:"), b"")
        self.assertEqual(decode(b"4:spam"), b"spam")
        self.assertEqual(decode(b"4:\x00\xff:e"), b"\x00\xff:e")

    def test_lists(self) -> None:
        self.assertEqual(decode(b"le"), [])
        self.assertEqual(decode(b"l4:spami1el1:xee"), [b"spam", 1, [b"x"]])

    def test_dicts(self) -> None:
        self.assertEqual(decode(b"de"), {})
        self.assertEqual(
            decode(b"d3:cow3:moo4:spaml1:a1:bee"),
            {b"cow": b"moo", b"spam": [b"a", b"b"]},
        )

    def test_accepts_bytes_like_input(self) -> None:
        self.assertEqual(decode(bytearray(b"i1e")), 1)
        self.assertEqual(decode(memoryview(b"3:abc")), b"abc")

    def test_decoded_types(self) -> None:
        value = decode(b"d1:ali1eee")
        self.assertIsInstance(value, dict)
        assert isinstance(value, dict)
        self.assertIsInstance(value[b"a"], list)

    def test_round_trip(self) -> None:
        documents = [
            b"i0e",
            b"0:",
            b"le",
            b"de",
            b"d8:announce16:http://tracker/a4:infod6:lengthi1024e4:name5:a.txtee",
            b"lli-1eeld0:0:ee3:xyze",
        ]
        for data in documents:
            with self.subTest(data=data):
                self.assertEqual(encode(decode(data)), data)

    def test_empty_key_sorts_first(self) -> None:
        self.assertEqual(decode(b"d0:i1e1:ai2ee"), {b"": 1, b"a": 2})

    def test_rejects_non_bytes_input(self) -> None:
        for data in ("i1e", 1, None, [b"i1e"]):
            with self.subTest(data=data):
                with self.assertRaises(TypeError):
                    decode(data)  # type: ignore[arg-type]

    def test_rejects_non_canonical_integers(self) -> None:
        for data in (b"i-0e", b"i00e", b"i01e", b"i-01e"):
            with self.subTest(data=data):
                with self.assertRaises(BencodeDecodeError):
                    decode(data)

    def test_rejects_malformed_integers(self) -> None:
        for data in (b"ie", b"i-e", b"i+1e", b"i1.0e", b"i 1e", b"i1", b"i--1e", b"ixe", b"i\xd9\xa1e"):
            with self.subTest(data=data):
                with self.assertRaises(BencodeDecodeError):
                    decode(data)

    def test_rejects_non_canonical_string_lengths(self) -> None:
        for data in (b"01:a", b"00:", b"-1:a"):
            with self.subTest(data=data):
                with self.assertRaises(BencodeDecodeError):
                    decode(data)

    def test_rejects_truncated_input(self) -> None:
        for data in (b"", b"5:abc", b"4", b"l", b"li1e", b"d", b"d1:a", b"d1:ai1e", b"1:"):
            with self.subTest(data=data):
                with self.assertRaises(BencodeDecodeError):
                    decode(data)

    def test_rejects_huge_declared_length(self) -> None:
        with self.assertRaises(BencodeDecodeError) as ctx:
            decode(b"99999999999999999999:abc")
        self.assertEqual(ctx.exception.position, 21)

    def test_rejects_numbers_beyond_int_conversion_limit(self) -> None:
        digits = b"1" * 5000
        for data in (b"i" + digits + b"e", digits + b":abc"):
            with self.subTest(data=data[:8]):
                with self.assertRaises(BencodeDecodeError) as ctx:
                    decode(data)
                self.assertIn("too long", str(ctx.exception))

    def test_rejects_invalid_type_markers(self) -> None:
        for data in (b"x", b"e", b"-1", b" i1e", b"lxe"):
            with self.subTest(data=data):
                with self.assertRaises(BencodeDecodeError):
                    decode(data)

    def test_rejects_trailing_data(self) -> None:
        for data in (b"i1ei2e", b"lee", b"4:spamx", b"de\n"):
            with self.subTest(data=data):
                with self.assertRaises(BencodeDecodeError) as ctx:
                    decode(data)
                self.assertIn("trailing data", str(ctx.exception))

    def test_rejects_non_string_dict_keys(self) -> None:
        for data in (b"di1ei2ee", b"dle1:ae", b"ddei1ee"):
            with self.subTest(data=data):
                with self.assertRaises(BencodeDecodeError) as ctx:
                    decode(data)
                self.assertEqual(ctx.exception.position, 1)

    def test_rejects_unsorted_keys(self) -> None:
        with self.assertRaises(BencodeDecodeError) as ctx:
            decode(b"d1:bi1e1:ai2ee")
        self.assertIn("out of order", str(ctx.exception))
        self.assertEqual(ctx.exception.position, 7)

    def test_rejects_keys_sorted_as_text_not_bytes(self) -> None:
        with self.assertRaises(BencodeDecodeError):
            decode(b"d1:ai1e1:Bi2ee")

    def test_rejects_duplicate_keys(self) -> None:
        with self.assertRaises(BencodeDecodeError) as ctx:
            decode(b"d1:ai1e1:ai2ee")
        self.assertIn("duplicate", str(ctx.exception))

    def test_rejects_missing_dict_value(self) -> None:
        with self.assertRaises(BencodeDecodeError):
            decode(b"d1:ae")

    def test_max_depth(self) -> None:
        self.assertEqual(decode(b"llleee", max_depth=3), [[[]]])
        with self.assertRaises(BencodeDecodeError):
            decode(b"llleee", max_depth=2)
        with self.assertRaises(BencodeDecodeError):
            decode(b"d1:ad1:adeee", max_depth=2)

    def test_default_max_depth_guards_deep_nesting(self) -> None:
        ok = b"l" * DEFAULT_MAX_DEPTH + b"e" * DEFAULT_MAX_DEPTH
        self.assertEqual(encode(decode(ok)), ok)
        too_deep = b"l" * (DEFAULT_MAX_DEPTH + 1) + b"e" * (DEFAULT_MAX_DEPTH + 1)
        with self.assertRaises(BencodeDecodeError) as ctx:
            decode(too_deep)
        self.assertEqual(ctx.exception.position, DEFAULT_MAX_DEPTH)

    def test_invalid_max_depth(self) -> None:
        with self.assertRaises(ValueError):
            decode(b"i1e", max_depth=0)

    def test_error_hierarchy_and_position(self) -> None:
        with self.assertRaises(BencodeDecodeError) as ctx:
            decode(b"li1ei01ee")
        self.assertIsInstance(ctx.exception, BencodeError)
        self.assertIsInstance(ctx.exception, ValueError)
        self.assertEqual(ctx.exception.position, 5)
        self.assertIn("at byte 5", str(ctx.exception))
        self.assertTrue(issubclass(BencodeEncodeError, BencodeError))


if __name__ == "__main__":
    unittest.main()
