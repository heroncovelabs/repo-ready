import unittest
from dataclasses import FrozenInstanceError

from repo_ready import http_cache_validator_d26o8b_123 as mod
from repo_ready.http_cache_validator_d26o8b_123 import (
    ACTIONS,
    BYPASS,
    REVALIDATE,
    SERVE_STALE,
    STORE_FRESH,
    CacheControl,
    current_age,
    decide,
    freshness_lifetime,
    parse_age,
    parse_cache_control,
)


class TestParsing(unittest.TestCase):
    def test_none_and_blank_give_defaults(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(""), CacheControl())
        self.assertEqual(parse_cache_control("  ,  "), CacheControl())

    def test_non_string_raises(self) -> None:
        with self.assertRaises(TypeError):
            parse_cache_control(123)  # type: ignore[arg-type]

    def test_case_insensitive_names(self) -> None:
        parsed = parse_cache_control("MAX-AGE=60, No-Cache, PUBLIC, Immutable")
        self.assertEqual(parsed.max_age, 60)
        self.assertTrue(parsed.no_cache)
        self.assertTrue(parsed.public)
        self.assertTrue(parsed.immutable)
        self.assertFalse(parsed.private)

    def test_all_directives(self) -> None:
        parsed = parse_cache_control(
            "max-age=1, s-maxage=2, stale-while-revalidate=3, no-store, must-revalidate, "
            "proxy-revalidate, private, no-transform, only-if-cached"
        )
        self.assertEqual((parsed.max_age, parsed.s_maxage, parsed.stale_while_revalidate), (1, 2, 3))
        self.assertTrue(parsed.no_store)
        self.assertTrue(parsed.must_revalidate)
        self.assertTrue(parsed.proxy_revalidate)
        self.assertTrue(parsed.private)
        self.assertTrue(parsed.no_transform)
        self.assertTrue(parsed.only_if_cached)
        self.assertEqual(parsed.invalid, ())

    def test_quoted_field_list_is_tolerated(self) -> None:
        parsed = parse_cache_control('no-cache="Set-Cookie, Age", max-age=10')
        self.assertTrue(parsed.no_cache)
        self.assertEqual(parsed.max_age, 10)

    def test_unknown_directives_ignored(self) -> None:
        parsed = parse_cache_control("x-custom, foo=bar, max-age=5")
        self.assertEqual(parsed.max_age, 5)
        self.assertEqual(parsed.invalid, ())

    def test_zero_is_valid_delta(self) -> None:
        self.assertEqual(parse_cache_control("max-age=0").max_age, 0)

    def test_large_delta_is_clamped(self) -> None:
        self.assertEqual(parse_cache_control("max-age=99999999999999").max_age, 2**31 - 1)

    def test_malformed_deltas_are_ignored_and_recorded(self) -> None:
        for header, name in [
            ("max-age=-1", "max-age"),
            ("max-age=1.5", "max-age"),
            ("max-age=abc", "max-age"),
            ("max-age=", "max-age"),
            ("max-age", "max-age"),
            ('max-age="10"', "max-age"),
            ("s-maxage=+5", "s-maxage"),
            ("stale-while-revalidate=-3", "stale-while-revalidate"),
        ]:
            with self.subTest(header=header):
                parsed = parse_cache_control(header)
                self.assertEqual(parsed.invalid, (name,))
                self.assertIsNone(parsed.max_age)
                self.assertIsNone(parsed.s_maxage)
                self.assertIsNone(parsed.stale_while_revalidate)

    def test_first_valid_duplicate_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=10, max-age=20").max_age, 10)
        parsed = parse_cache_control("max-age=bad, max-age=20")
        self.assertEqual(parsed.max_age, 20)
        self.assertEqual(parsed.invalid, ("max-age",))

    def test_parsed_is_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            parse_cache_control("no-store").no_store = False  # type: ignore[misc]


class TestParseAge(unittest.TestCase):
    def test_valid(self) -> None:
        self.assertEqual(parse_age("0"), 0)
        self.assertEqual(parse_age(" 120 "), 120)

    def test_absent_and_malformed_are_none(self) -> None:
        for value in [None, "", "-1", "1.0", "ten", "+3", "1e3"]:
            with self.subTest(value=value):
                self.assertIsNone(parse_age(value))

    def test_non_string_raises(self) -> None:
        with self.assertRaises(TypeError):
            parse_age(5)  # type: ignore[arg-type]


class TestFreshnessLifetime(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared_cache(self) -> None:
        response = parse_cache_control("max-age=60, s-maxage=300")
        self.assertEqual(freshness_lifetime(response, shared=True), 300)
        self.assertEqual(freshness_lifetime(response, shared=False), 60)

    def test_s_maxage_alone_ignored_by_private_cache(self) -> None:
        response = parse_cache_control("s-maxage=300")
        self.assertEqual(freshness_lifetime(response, shared=False), 0)
        self.assertEqual(freshness_lifetime(response, shared=True), 300)

    def test_zero_when_no_directive(self) -> None:
        self.assertEqual(freshness_lifetime(CacheControl(), shared=True), 0)

    def test_type_error(self) -> None:
        with self.assertRaises(TypeError):
            freshness_lifetime("max-age=1")  # type: ignore[arg-type]


class TestCurrentAge(unittest.TestCase):
    def test_no_headers_resident_time_only(self) -> None:
        age = current_age(request_time=100, response_time=100, now=130)
        self.assertEqual(age, 30.0)

    def test_age_header_adds_transit_delay(self) -> None:
        # Age 10 plus 2s of response delay plus 5s resident time.
        age = current_age(request_time=100, response_time=102, now=107, age=10)
        self.assertEqual(age, 17.0)

    def test_apparent_age_from_date_wins_when_larger(self) -> None:
        # Date says the response was 50s old on arrival; Age says 3.
        age = current_age(request_time=100, response_time=100, now=100, date=50, age=3)
        self.assertEqual(age, 50.0)

    def test_date_in_future_gives_zero_apparent_age(self) -> None:
        age = current_age(request_time=100, response_time=100, now=101, date=200)
        self.assertEqual(age, 1.0)

    def test_invalid_inputs(self) -> None:
        with self.assertRaises(ValueError):
            current_age(request_time=100, response_time=99, now=100)
        with self.assertRaises(ValueError):
            current_age(request_time=100, response_time=100, now=99)
        with self.assertRaises(ValueError):
            current_age(request_time=100, response_time=100, now=float("nan"))
        with self.assertRaises(ValueError):
            current_age(request_time=100, response_time=100, now=100, age=-1)
        with self.assertRaises(TypeError):
            current_age(request_time=100, response_time=100, now=100, age=1.5)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            current_age(request_time=True, response_time=100, now=100)


class TestDecide(unittest.TestCase):
    def test_actions_constant(self) -> None:
        self.assertEqual(ACTIONS, ("store_fresh", "revalidate", "serve_stale", "bypass"))

    def test_fresh_response_is_stored(self) -> None:
        result = decide(parse_cache_control("max-age=60"), age=10)
        self.assertEqual((result.action, result.reason), (STORE_FRESH, "fresh"))
        self.assertEqual(result.freshness_lifetime, 60)
        self.assertEqual(result.current_age, 10)

    def test_age_equal_to_lifetime_is_stale(self) -> None:
        result = decide(parse_cache_control("max-age=60"), age=60)
        self.assertEqual(result.action, REVALIDATE)
        self.assertEqual(result.reason, "stale")

    def test_no_lifetime_means_revalidate(self) -> None:
        self.assertEqual(decide(CacheControl(), age=0).action, REVALIDATE)

    def test_s_maxage_override_in_shared_cache(self) -> None:
        response = parse_cache_control("max-age=5, s-maxage=100")
        self.assertEqual(decide(response, age=50, shared=True).action, STORE_FRESH)
        self.assertEqual(decide(response, age=50, shared=False).action, REVALIDATE)

    def test_no_store_takes_precedence(self) -> None:
        response = parse_cache_control("no-store, max-age=600, no-cache")
        result = decide(response, age=0)
        self.assertEqual((result.action, result.reason), (BYPASS, "no_store"))

    def test_request_no_store_takes_precedence(self) -> None:
        result = decide(parse_cache_control("max-age=600"), age=0, request=parse_cache_control("no-store"))
        self.assertEqual(result.action, BYPASS)

    def test_private_bypassed_by_shared_cache_only(self) -> None:
        response = parse_cache_control("private, max-age=60")
        self.assertEqual(decide(response, age=1, shared=True).action, BYPASS)
        self.assertEqual(decide(response, age=1, shared=False).action, STORE_FRESH)

    def test_no_cache_forces_revalidation(self) -> None:
        result = decide(parse_cache_control("no-cache, max-age=600"), age=1)
        self.assertEqual((result.action, result.reason), (REVALIDATE, "no_cache"))

    def test_request_no_cache_forces_revalidation(self) -> None:
        result = decide(parse_cache_control("max-age=600"), age=1, request=parse_cache_control("no-cache"))
        self.assertEqual(result.action, REVALIDATE)

    def test_request_max_age_limits_freshness(self) -> None:
        response = parse_cache_control("max-age=600")
        request = parse_cache_control("max-age=5")
        self.assertEqual(decide(response, age=4, request=request).action, STORE_FRESH)
        self.assertEqual(decide(response, age=6, request=request).action, REVALIDATE)

    def test_stale_while_revalidate_serves_stale(self) -> None:
        response = parse_cache_control("max-age=60, stale-while-revalidate=30")
        self.assertEqual(decide(response, age=60).action, SERVE_STALE)
        self.assertEqual(decide(response, age=90).action, SERVE_STALE)
        result = decide(response, age=91)
        self.assertEqual((result.action, result.reason), (REVALIDATE, "stale"))

    def test_stale_while_revalidate_blocked_by_must_revalidate(self) -> None:
        response = parse_cache_control("max-age=60, stale-while-revalidate=30, must-revalidate")
        result = decide(response, age=70)
        self.assertEqual((result.action, result.reason), (REVALIDATE, "must_revalidate"))

    def test_proxy_revalidate_only_blocks_shared_cache(self) -> None:
        response = parse_cache_control("max-age=60, stale-while-revalidate=30, proxy-revalidate")
        self.assertEqual(decide(response, age=70, shared=True).action, REVALIDATE)
        self.assertEqual(decide(response, age=70, shared=False).action, SERVE_STALE)

    def test_request_max_age_blocks_serving_stale(self) -> None:
        response = parse_cache_control("max-age=60, stale-while-revalidate=300")
        request = parse_cache_control("max-age=10")
        self.assertEqual(decide(response, age=70, request=request).action, REVALIDATE)

    def test_negative_age_rejected(self) -> None:
        with self.assertRaises(ValueError):
            decide(CacheControl(), age=-1)

    def test_non_finite_age_rejected(self) -> None:
        with self.assertRaises(ValueError):
            decide(CacheControl(), age=float("inf"))

    def test_bad_types_rejected(self) -> None:
        with self.assertRaises(TypeError):
            decide("max-age=1", age=0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            decide(CacheControl(), age="0")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            decide(CacheControl(), age=0, request="no-cache")  # type: ignore[arg-type]


class TestMalformedEndToEnd(unittest.TestCase):
    def test_malformed_max_age_is_not_fresh(self) -> None:
        response = parse_cache_control("max-age=-5")
        self.assertEqual(decide(response, age=0).action, REVALIDATE)

    def test_malformed_age_header_is_treated_as_absent(self) -> None:
        age = parse_age("-7")
        self.assertIsNone(age)
        self.assertEqual(current_age(request_time=0, response_time=0, now=4, age=age), 4.0)


class TestModuleSurface(unittest.TestCase):
    def test_exports(self) -> None:
        for name in mod.__all__:
            self.assertTrue(hasattr(mod, name), name)


if __name__ == "__main__":
    unittest.main()
