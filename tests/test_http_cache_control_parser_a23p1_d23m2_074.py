import unittest

from repo_ready.http_cache_control_parser_a23p1_d23m2_074 import (
    CacheControl,
    CacheControlError,
    parse_cache_control,
)


class TestParse(unittest.TestCase):
    def test_all(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=120, no-store, private, public")
        self.assertEqual(cc, CacheControl(60, 120, True, True, True))

    def test_defaults_and_case(self) -> None:
        self.assertEqual(parse_cache_control("PUBLIC"), CacheControl(public=True))
        self.assertEqual(parse_cache_control(" Max-Age = 0 "), CacheControl(max_age=0))

    def test_quoted_value(self) -> None:
        self.assertEqual(parse_cache_control('max-age="5"').max_age, 5)

    def test_deterministic(self) -> None:
        h = "no-store,max-age=1"
        self.assertEqual(parse_cache_control(h), parse_cache_control(h))

    def test_invalid(self) -> None:
        for h in [
            "", "   ", "max-age", "max-age=", "max-age=-1", "max-age=1.5",
            "max-age=abc", "max-age=\u0661", "s-maxage=x", "no-store=1",
            "private=a", "max-age=1,,public", "public,", "max-age=1, max-age=2",
            "max-age=1, MAX-AGE=2", "bogus", 'max-age="5', 'max-age="5x"',
        ]:
            with self.subTest(h=h):
                with self.assertRaises(CacheControlError):
                    parse_cache_control(h)

    def test_non_string(self) -> None:
        with self.assertRaises(CacheControlError):
            parse_cache_control(None)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
