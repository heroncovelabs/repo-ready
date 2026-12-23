import unittest

from repo_ready.http_cache_control_parser_a23p1 import (
    CacheControl,
    CacheControlError,
    parse_cache_control,
)


class TestParse(unittest.TestCase):
    def test_all_directives(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=120, no-store, public")
        self.assertEqual(cc, CacheControl(60, 120, True, False, True))

    def test_private(self) -> None:
        self.assertTrue(parse_cache_control("private").private)

    def test_case_and_whitespace(self) -> None:
        cc = parse_cache_control("  Max-Age = 5 ,NO-STORE\t")
        self.assertEqual(cc.max_age, 5)
        self.assertTrue(cc.no_store)

    def test_quoted_value(self) -> None:
        self.assertEqual(parse_cache_control('max-age="30"').max_age, 30)

    def test_zero_and_defaults(self) -> None:
        cc = parse_cache_control("max-age=0")
        self.assertEqual(cc.max_age, 0)
        self.assertIsNone(cc.s_maxage)
        self.assertFalse(cc.no_store)

    def test_to_dict_deterministic(self) -> None:
        d = parse_cache_control("public, max-age=1").to_dict()
        self.assertEqual(
            list(d),
            ["max_age", "s_maxage", "no_store", "private", "public"],
        )
        self.assertEqual(d["max_age"], 1)

    def test_large_value(self) -> None:
        self.assertEqual(parse_cache_control("max-age=99999999999").max_age, 99999999999)


class TestErrors(unittest.TestCase):
    def assert_bad(self, header: object) -> None:
        with self.assertRaises(CacheControlError):
            parse_cache_control(header)  # type: ignore[arg-type]

    def test_bad_inputs(self) -> None:
        for h in [
            "",
            "   ",
            None,
            5,
            "max-age",
            "max-age=",
            "max-age=-1",
            "max-age=1.5",
            "max-age=abc",
            "max-age=1 2",
            "max-age=\u0661",
            'max-age="5',
            "s-maxage=",
            "no-store=1",
            "public=",
            "private=x",
            "no-cache",
            "max-age=1,",
            ",max-age=1",
            "max-age=1,,public",
            "max-age=1, max-age=2",
            "NO-STORE, no-store",
            "public, private",
            "bad name",
            "=5",
        ]:
            with self.subTest(h=h):
                self.assert_bad(h)

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(CacheControlError, ValueError))


if __name__ == "__main__":
    unittest.main()
