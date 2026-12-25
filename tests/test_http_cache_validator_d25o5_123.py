import unittest

from repo_ready import http_cache_validator_d25o5_123 as mod
from repo_ready.http_cache_validator_d25o5_123 import (
    ACTIONS,
    CacheControl,
    current_age,
    decide,
    freshness_lifetime,
    parse_age,
    parse_cache_control,
)


class TestModuleSurface(unittest.TestCase):
    def test_exports(self) -> None:
        for name in mod.__all__:
            self.assertTrue(hasattr(mod, name), name)

    def test_actions(self) -> None:
        self.assertEqual(ACTIONS, ("store_fresh", "serve_stale", "revalidate", "bypass"))


class TestParseCacheControl(unittest.TestCase):
    def test_none_and_blank_yield_defaults(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control("  ,  "), CacheControl())

    def test_case_insensitive_names(self) -> None:
        cc = parse_cache_control("MAX-AGE=60, S-Maxage=120, No-Cache, NO-STORE, Private")
        self.assertEqual(cc.max_age, 60)
        self.assertEqual(cc.s_maxage, 120)
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.no_store)
        self.assertTrue(cc.private)
        self.assertFalse(cc.public)

    def test_all_directives(self) -> None:
        cc = parse_cache_control(
            "public, max-age=5, stale-while-revalidate=30, stale-if-error=40, "
            "immutable, must-revalidate, proxy-revalidate"
        )
        self.assertTrue(cc.public)
        self.assertTrue(cc.immutable)
        self.assertTrue(cc.must_revalidate)
        self.assertTrue(cc.proxy_revalidate)
        self.assertEqual(cc.stale_while_revalidate, 30)
        self.assertEqual(cc.stale_if_error, 40)

    def test_quoted_delta_seconds(self) -> None:
        self.assertEqual(parse_cache_control('max-age="90"').max_age, 90)

    def test_zero_is_valid(self) -> None:
        self.assertEqual(parse_cache_control("max-age=0").max_age, 0)

    def test_unknown_directives_recorded(self) -> None:
        cc = parse_cache_control("Foo, bar=1, max-age=3")
        self.assertEqual(cc.unknown, ("bar", "foo"))
        self.assertEqual(cc.max_age, 3)
        self.assertEqual(cc.invalid, ())

    def test_negative_max_age_is_invalid(self) -> None:
        cc = parse_cache_control("max-age=-1")
        self.assertIsNone(cc.max_age)
        self.assertEqual(cc.invalid, ("max-age",))

    def test_non_integer_delta_is_invalid(self) -> None:
        for header in ["max-age=1.5", "max-age=abc", "max-age=", "max-age", "max-age=1e3", "max-age=\u0661"]:
            with self.subTest(header=header):
                cc = parse_cache_control(header)
                self.assertIsNone(cc.max_age)
                self.assertEqual(cc.invalid, ("max-age",))

    def test_invalid_stale_while_revalidate(self) -> None:
        cc = parse_cache_control("stale-while-revalidate=-5")
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertEqual(cc.invalid, ("stale-while-revalidate",))

    def test_conflicting_duplicates_are_invalid(self) -> None:
        cc = parse_cache_control("max-age=10, max-age=20")
        self.assertIsNone(cc.max_age)
        self.assertEqual(cc.invalid, ("max-age",))

    def test_repeated_equal_duplicates_are_fine(self) -> None:
        cc = parse_cache_control("max-age=10, max-age=10")
        self.assertEqual(cc.max_age, 10)
        self.assertEqual(cc.invalid, ())

    def test_flag_with_value_is_invalid(self) -> None:
        cc = parse_cache_control("no-store=1, no-cache=")
        self.assertFalse(cc.no_store)
        self.assertFalse(cc.no_cache)
        self.assertEqual(cc.invalid, ("no-cache", "no-store"))

    def test_non_string_header_raises(self) -> None:
        with self.assertRaises(TypeError):
            parse_cache_control(60)  # type: ignore[arg-type]


class TestParseAge(unittest.TestCase):
    def test_valid(self) -> None:
        self.assertEqual(parse_age("0"), 0)
        self.assertEqual(parse_age(" 42 "), 42)

    def test_malformed_returns_none(self) -> None:
        for value in [None, "", "-3", "2.0", "ten", "1 2"]:
            with self.subTest(value=value):
                self.assertIsNone(parse_age(value))


class TestCurrentAge(unittest.TestCase):
    def test_resident_time_added(self) -> None:
        self.assertEqual(current_age(now=110, response_time=100, request_time=100), 10)

    def test_age_header_used_when_larger(self) -> None:
        # apparent age 0, corrected age value 30 + delay 2 = 32, resident 3
        self.assertEqual(
            current_age(now=105, response_time=102, request_time=100, date_value=102, age_value=30), 35
        )

    def test_date_skew_uses_apparent_age(self) -> None:
        # Date is 50 s before response arrival: apparent age 50, plus resident 0.
        self.assertEqual(current_age(now=100, response_time=100, request_time=100, date_value=50), 50)

    def test_invalid_order_raises(self) -> None:
        with self.assertRaises(ValueError):
            current_age(now=100, response_time=90, request_time=95)
        with self.assertRaises(ValueError):
            current_age(now=90, response_time=100, request_time=90)

    def test_negative_values_raise(self) -> None:
        with self.assertRaises(ValueError):
            current_age(now=10, response_time=10, request_time=10, age_value=-1)

    def test_bool_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            current_age(now=True, response_time=0, request_time=0)  # type: ignore[arg-type]


class TestFreshnessLifetime(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(cc, shared=True), 600)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_s_maxage_alone_for_private_is_zero(self) -> None:
        cc = parse_cache_control("s-maxage=600")
        self.assertEqual(freshness_lifetime(cc, shared=False), 0)
        self.assertEqual(freshness_lifetime(cc, shared=True), 600)

    def test_no_directive_is_zero(self) -> None:
        self.assertEqual(freshness_lifetime(CacheControl(), shared=True), 0)


class TestDecide(unittest.TestCase):
    def test_fresh_is_store_fresh(self) -> None:
        d = decide(parse_cache_control("max-age=60"), shared=False, age=10)
        self.assertEqual((d.action, d.freshness_lifetime, d.age), ("store_fresh", 60, 10))

    def test_exactly_at_lifetime_is_stale(self) -> None:
        d = decide(parse_cache_control("max-age=60"), shared=False, age=60)
        self.assertEqual(d.action, "revalidate")

    def test_s_maxage_makes_shared_cache_fresh(self) -> None:
        response = parse_cache_control("max-age=10, s-maxage=100")
        self.assertEqual(decide(response, shared=True, age=50).action, "store_fresh")
        self.assertEqual(decide(response, shared=False, age=50).action, "revalidate")

    def test_no_store_precedence(self) -> None:
        response = parse_cache_control("no-store, max-age=600, stale-while-revalidate=600")
        self.assertEqual(decide(response, shared=False, age=1).action, "bypass")
        request = parse_cache_control("no-store")
        self.assertEqual(decide(parse_cache_control("max-age=600"), shared=False, age=1, request=request).action, "bypass")

    def test_no_store_beats_no_cache(self) -> None:
        d = decide(parse_cache_control("no-store, no-cache"), shared=False, age=0)
        self.assertEqual(d.action, "bypass")
        self.assertEqual(d.reason, "no-store")

    def test_private_bypassed_by_shared_only(self) -> None:
        response = parse_cache_control("private, max-age=60")
        self.assertEqual(decide(response, shared=True, age=0).action, "bypass")
        self.assertEqual(decide(response, shared=False, age=0).action, "store_fresh")

    def test_no_cache_forces_revalidate(self) -> None:
        d = decide(parse_cache_control("no-cache, max-age=600"), shared=False, age=0)
        self.assertEqual(d.action, "revalidate")
        self.assertEqual(d.reason, "no-cache")

    def test_request_no_cache_forces_revalidate(self) -> None:
        d = decide(parse_cache_control("max-age=600"), shared=False, age=0, request=parse_cache_control("no-cache"))
        self.assertEqual(d.action, "revalidate")

    def test_request_max_age_caps_lifetime(self) -> None:
        response = parse_cache_control("max-age=600")
        request = parse_cache_control("max-age=5")
        d = decide(response, shared=False, age=10, request=request)
        self.assertEqual((d.action, d.freshness_lifetime), ("revalidate", 5))
        d = decide(response, shared=False, age=3, request=request)
        self.assertEqual(d.action, "store_fresh")

    def test_stale_while_revalidate_serves_stale(self) -> None:
        response = parse_cache_control("max-age=60, stale-while-revalidate=30")
        self.assertEqual(decide(response, shared=False, age=70).action, "serve_stale")
        self.assertEqual(decide(response, shared=False, age=89).action, "serve_stale")

    def test_stale_while_revalidate_window_boundary(self) -> None:
        response = parse_cache_control("max-age=60, stale-while-revalidate=30")
        self.assertEqual(decide(response, shared=False, age=90).action, "revalidate")

    def test_must_revalidate_blocks_stale_serving(self) -> None:
        response = parse_cache_control("max-age=60, stale-while-revalidate=30, must-revalidate")
        self.assertEqual(decide(response, shared=False, age=70).action, "revalidate")

    def test_proxy_revalidate_blocks_only_shared(self) -> None:
        response = parse_cache_control("max-age=60, stale-while-revalidate=30, proxy-revalidate")
        self.assertEqual(decide(response, shared=True, age=70).action, "revalidate")
        self.assertEqual(decide(response, shared=False, age=70).action, "serve_stale")

    def test_zero_window_never_serves_stale(self) -> None:
        response = parse_cache_control("max-age=60, stale-while-revalidate=0")
        self.assertEqual(decide(response, shared=False, age=60).action, "revalidate")

    def test_no_freshness_info_revalidates(self) -> None:
        d = decide(parse_cache_control(None), shared=True, age=0)
        self.assertEqual((d.action, d.freshness_lifetime), ("revalidate", 0))

    def test_malformed_max_age_is_not_fresh(self) -> None:
        d = decide(parse_cache_control("max-age=-1"), shared=False, age=0)
        self.assertEqual(d.action, "revalidate")

    def test_negative_age_raises(self) -> None:
        with self.assertRaises(ValueError):
            decide(CacheControl(), shared=False, age=-1)


if __name__ == "__main__":
    unittest.main()
