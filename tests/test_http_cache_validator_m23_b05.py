import unittest

from repo_ready.http_cache_validator_m23_b05 import (
    BYPASS,
    REVALIDATE,
    SERVE_STALE,
    STORE_FRESH,
    current_age,
    decide_cache_action,
    freshness_lifetime,
    parse_cache_control,
)


class TestParse(unittest.TestCase):
    def test_case_insensitive(self) -> None:
        cc = parse_cache_control("Max-Age=60, S-MaxAge=10, PUBLIC, Immutable")
        self.assertEqual((cc.max_age, cc.s_maxage), (60, 10))
        self.assertTrue(cc.public and cc.immutable)

    def test_malformed(self) -> None:
        for h in ("max-age=-5", "max-age=abc", "max-age=", "max-age", "s-maxage=1.5"):
            cc = parse_cache_control(h)
            self.assertTrue(cc.errors, h)
            self.assertIsNone(cc.max_age)
            self.assertIsNone(cc.s_maxage)

    def test_none_and_unknown(self) -> None:
        self.assertEqual(parse_cache_control(None), parse_cache_control(""))
        self.assertEqual(parse_cache_control("foo").unknown, ("foo",))


class TestDecide(unittest.TestCase):
    def test_s_maxage_override(self) -> None:
        h = "max-age=10, s-maxage=100"
        cc = parse_cache_control(h)
        self.assertEqual(freshness_lifetime(cc, True), 100)
        self.assertEqual(freshness_lifetime(cc, False), 10)
        self.assertEqual(decide_cache_action(h, resident_time_s=50), STORE_FRESH)
        self.assertEqual(
            decide_cache_action(h, shared=False, resident_time_s=50), REVALIDATE
        )

    def test_no_store_precedence(self) -> None:
        self.assertEqual(decide_cache_action("max-age=100, no-store"), BYPASS)
        self.assertEqual(decide_cache_action("max-age=100", "no-store"), BYPASS)

    def test_private_shared(self) -> None:
        self.assertEqual(decide_cache_action("private, max-age=9"), BYPASS)
        self.assertEqual(
            decide_cache_action("private, max-age=9", shared=False), STORE_FRESH
        )

    def test_no_cache(self) -> None:
        self.assertEqual(decide_cache_action("max-age=100, no-cache"), REVALIDATE)

    def test_swr(self) -> None:
        h = "max-age=10, stale-while-revalidate=20"
        self.assertEqual(decide_cache_action(h, resident_time_s=15), SERVE_STALE)
        self.assertEqual(decide_cache_action(h, resident_time_s=30), REVALIDATE)

    def test_malformed_safe(self) -> None:
        self.assertEqual(decide_cache_action("max-age=-1"), REVALIDATE)
        self.assertEqual(decide_cache_action("max-age=abc, s-maxage=5"), REVALIDATE)
        self.assertEqual(current_age("-3", 4), 4)
        self.assertEqual(current_age("x"), 0)
        self.assertEqual(current_age("7", 3), 10)


if __name__ == "__main__":
    unittest.main()
