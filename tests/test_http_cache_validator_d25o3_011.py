import unittest

from repo_ready import http_cache_validator_d25o3_011 as cache
from repo_ready.http_cache_validator_d25o3_011 import (
    ACTIONS,
    MAX_DELTA_SECONDS,
    CacheControl,
    current_age,
    decide,
    freshness_lifetime,
    parse_age,
    parse_cache_control,
)


class TestModuleSurface(unittest.TestCase):
    def test_exports(self) -> None:
        for name in cache.__all__:
            self.assertTrue(hasattr(cache, name), name)

    def test_actions(self) -> None:
        self.assertEqual(ACTIONS, ("store_fresh", "revalidate", "serve_stale", "bypass"))


class TestParsing(unittest.TestCase):
    def test_empty_and_none(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(""), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_non_string_raises(self) -> None:
        with self.assertRaises(TypeError):
            parse_cache_control(b"max-age=1")  # type: ignore[arg-type]

    def test_case_insensitive_directives(self) -> None:
        parsed = parse_cache_control("MAX-AGE=60, S-Maxage=120, No-Cache, NO-STORE, Immutable, PRIVATE")
        self.assertEqual(parsed.max_age, 60)
        self.assertEqual(parsed.s_maxage, 120)
        self.assertTrue(parsed.no_cache)
        self.assertTrue(parsed.no_store)
        self.assertTrue(parsed.immutable)
        self.assertTrue(parsed.private)
        self.assertFalse(parsed.public)
        self.assertEqual(parsed.malformed, ())
        self.assertEqual(parsed.unknown, ())

    def test_public_and_stale_while_revalidate(self) -> None:
        parsed = parse_cache_control("public, max-age=10, stale-while-revalidate=30")
        self.assertTrue(parsed.public)
        self.assertEqual(parsed.stale_while_revalidate, 30)

    def test_no_cache_and_private_field_lists(self) -> None:
        parsed = parse_cache_control('no-cache="Set-Cookie, X-Token", private="Authorization"')
        self.assertTrue(parsed.no_cache)
        self.assertEqual(parsed.no_cache_fields, ("set-cookie", "x-token"))
        self.assertTrue(parsed.private)
        self.assertEqual(parsed.private_fields, ("authorization",))

    def test_unknown_directives_are_kept(self) -> None:
        parsed = parse_cache_control("Foo-Bar, max-age=5, x-custom=1")
        self.assertEqual(parsed.unknown, ("foo-bar", "x-custom"))
        self.assertEqual(parsed.max_age, 5)

    def test_zero_max_age_is_valid(self) -> None:
        self.assertEqual(parse_cache_control("max-age=0").max_age, 0)

    def test_large_delta_is_clamped(self) -> None:
        self.assertEqual(parse_cache_control("max-age=99999999999999").max_age, MAX_DELTA_SECONDS)

    def test_quoted_delta_is_accepted(self) -> None:
        self.assertEqual(parse_cache_control('max-age="30"').max_age, 30)


class TestMalformedHeaders(unittest.TestCase):
    def test_negative_delta_is_malformed(self) -> None:
        parsed = parse_cache_control("max-age=-1, s-maxage=10")
        self.assertIsNone(parsed.max_age)
        self.assertEqual(parsed.s_maxage, 10)
        self.assertEqual(parsed.malformed, ("max-age=-1",))

    def test_non_integer_delta_is_malformed(self) -> None:
        for header in ["max-age=1.5", "max-age=abc", "max-age=", "max-age=+5", "max-age"]:
            with self.subTest(header=header):
                parsed = parse_cache_control(header)
                self.assertIsNone(parsed.max_age)
                self.assertEqual(len(parsed.malformed), 1)

    def test_conflicting_duplicate_delta_is_malformed(self) -> None:
        parsed = parse_cache_control("max-age=10, max-age=20")
        self.assertIsNone(parsed.max_age)
        self.assertEqual(parsed.malformed, ("max-age=20",))

    def test_identical_duplicate_delta_is_accepted(self) -> None:
        parsed = parse_cache_control("max-age=10, max-age=10")
        self.assertEqual(parsed.max_age, 10)
        self.assertEqual(parsed.malformed, ())

    def test_flag_with_value_is_malformed(self) -> None:
        parsed = parse_cache_control("no-store=yes")
        self.assertFalse(parsed.no_store)
        self.assertEqual(parsed.malformed, ("no-store=yes",))

    def test_empty_field_list_is_malformed(self) -> None:
        parsed = parse_cache_control('no-cache=""')
        self.assertEqual(parsed.no_cache_fields, ())
        self.assertEqual(parsed.malformed, ('no-cache=""',))

    def test_invalid_token_name_is_malformed(self) -> None:
        parsed = parse_cache_control("bad name, max-age=3")
        self.assertEqual(parsed.malformed, ("bad name",))
        self.assertEqual(parsed.max_age, 3)

    def test_parse_age(self) -> None:
        self.assertEqual(parse_age("0"), 0)
        self.assertEqual(parse_age(" 42 "), 42)
        self.assertIsNone(parse_age(None))
        self.assertIsNone(parse_age("-5"))
        self.assertIsNone(parse_age("2.5"))
        self.assertIsNone(parse_age(""))
        self.assertIsNone(parse_age("ten"))
        self.assertEqual(parse_age("99999999999999"), MAX_DELTA_SECONDS)


class TestFreshnessLifetime(unittest.TestCase):
    def test_s_maxage_overrides_max_age_in_shared_cache(self) -> None:
        response = parse_cache_control("max-age=60, s-maxage=120")
        self.assertEqual(freshness_lifetime(response, shared=True), 120)

    def test_private_cache_ignores_s_maxage(self) -> None:
        response = parse_cache_control("max-age=60, s-maxage=120")
        self.assertEqual(freshness_lifetime(response, shared=False), 60)

    def test_s_maxage_alone_in_private_cache_is_zero(self) -> None:
        response = parse_cache_control("s-maxage=120")
        self.assertEqual(freshness_lifetime(response), 0)

    def test_expires_fallback(self) -> None:
        self.assertEqual(freshness_lifetime(CacheControl(), expires_minus_date=300), 300)
        self.assertEqual(freshness_lifetime(CacheControl(), expires_minus_date=-10), 0)

    def test_max_age_beats_expires(self) -> None:
        response = parse_cache_control("max-age=5")
        self.assertEqual(freshness_lifetime(response, expires_minus_date=300), 5)

    def test_no_explicit_lifetime_is_zero(self) -> None:
        self.assertEqual(freshness_lifetime(CacheControl()), 0)

    def test_expires_minus_date_must_be_number(self) -> None:
        with self.assertRaises(TypeError):
            freshness_lifetime(CacheControl(), expires_minus_date="300")  # type: ignore[arg-type]


class TestCurrentAge(unittest.TestCase):
    def test_age_from_resident_time_and_apparent_age(self) -> None:
        # apparent age 10, response delay 2, resident time 10 -> 20
        age = current_age(date_value=1000, request_time=1008, response_time=1010, now=1020)
        self.assertEqual(age, 20)

    def test_age_header_wins_when_larger(self) -> None:
        # corrected age value 50 + 2 = 52 > apparent 10; resident 10 -> 62
        age = current_age(date_value=1000, request_time=1008, response_time=1010, now=1020, age_value=50)
        self.assertEqual(age, 62)

    def test_malformed_age_header_is_ignored(self) -> None:
        age = current_age(
            date_value=1000, request_time=1008, response_time=1010, now=1020, age_value=parse_age("-5")
        )
        self.assertEqual(age, 20)

    def test_clock_skew_gives_zero_apparent_age(self) -> None:
        # Date is after response time: apparent age clamps to 0.
        age = current_age(date_value=1020, request_time=1000, response_time=1000, now=1000)
        self.assertEqual(age, 0)

    def test_rejects_negative_and_out_of_order_times(self) -> None:
        with self.assertRaises(ValueError):
            current_age(date_value=-1, request_time=0, response_time=0, now=0)
        with self.assertRaises(ValueError):
            current_age(date_value=0, request_time=10, response_time=5, now=10)
        with self.assertRaises(ValueError):
            current_age(date_value=0, request_time=0, response_time=10, now=5)
        with self.assertRaises(TypeError):
            current_age(date_value=True, request_time=0, response_time=0, now=0)


class TestDecide(unittest.TestCase):
    def test_fresh_response_is_stored_fresh(self) -> None:
        decision = decide(parse_cache_control("max-age=60"), age=5, lifetime=60)
        self.assertEqual((decision.action, decision.reason), ("store_fresh", "fresh"))

    def test_exactly_at_lifetime_is_stale(self) -> None:
        decision = decide(parse_cache_control("max-age=60"), age=60, lifetime=60)
        self.assertEqual(decision.action, "revalidate")

    def test_no_store_takes_precedence(self) -> None:
        response = parse_cache_control("no-store, max-age=100, s-maxage=100")
        self.assertEqual(decide(response, age=0, lifetime=100).action, "bypass")
        request = parse_cache_control("no-store")
        self.assertEqual(decide(CacheControl(max_age=100), request, age=0, lifetime=100).action, "bypass")

    def test_no_store_beats_stale_while_revalidate(self) -> None:
        response = parse_cache_control("no-store, stale-while-revalidate=60")
        self.assertEqual(decide(response, age=10, lifetime=5).action, "bypass")

    def test_private_response_bypasses_shared_cache_only(self) -> None:
        response = parse_cache_control("private, max-age=60")
        self.assertEqual(decide(response, shared=True, age=0, lifetime=60).action, "bypass")
        self.assertEqual(decide(response, shared=False, age=0, lifetime=60).action, "store_fresh")

    def test_no_cache_forces_revalidation(self) -> None:
        response = parse_cache_control("no-cache, max-age=60")
        self.assertEqual(decide(response, age=0, lifetime=60).action, "revalidate")

    def test_request_no_cache_forces_revalidation(self) -> None:
        request = parse_cache_control("no-cache")
        decision = decide(CacheControl(max_age=60), request, age=0, lifetime=60)
        self.assertEqual(decision.action, "revalidate")

    def test_request_max_age_zero_forces_revalidation(self) -> None:
        request = parse_cache_control("max-age=0")
        decision = decide(CacheControl(max_age=60), request, age=1, lifetime=60)
        self.assertEqual((decision.action, decision.reason), ("revalidate", "request max-age exceeded"))

    def test_request_min_fresh(self) -> None:
        request = parse_cache_control("min-fresh=30")
        self.assertEqual(decide(CacheControl(max_age=60), request, age=20, lifetime=60).action, "store_fresh")
        self.assertEqual(decide(CacheControl(max_age=60), request, age=40, lifetime=60).action, "revalidate")

    def test_stale_while_revalidate_serves_stale(self) -> None:
        response = parse_cache_control("max-age=10, stale-while-revalidate=30")
        self.assertEqual(decide(response, age=15, lifetime=10).action, "serve_stale")
        self.assertEqual(decide(response, age=40, lifetime=10).action, "serve_stale")

    def test_stale_beyond_stale_while_revalidate_revalidates(self) -> None:
        response = parse_cache_control("max-age=10, stale-while-revalidate=30")
        decision = decide(response, age=45, lifetime=10)
        self.assertEqual((decision.action, decision.reason), ("revalidate", "stale"))

    def test_must_revalidate_blocks_stale_while_revalidate(self) -> None:
        response = parse_cache_control("max-age=10, stale-while-revalidate=30, must-revalidate")
        self.assertEqual(decide(response, age=15, lifetime=10).action, "revalidate")

    def test_proxy_revalidate_only_in_shared_cache(self) -> None:
        response = parse_cache_control("max-age=10, stale-while-revalidate=30, proxy-revalidate")
        self.assertEqual(decide(response, shared=True, age=15, lifetime=10).action, "revalidate")
        self.assertEqual(decide(response, shared=False, age=15, lifetime=10).action, "serve_stale")

    def test_request_max_stale_allows_stale(self) -> None:
        request = parse_cache_control("max-stale=5")
        self.assertEqual(decide(CacheControl(max_age=10), request, age=14, lifetime=10).action, "serve_stale")
        self.assertEqual(decide(CacheControl(max_age=10), request, age=16, lifetime=10).action, "revalidate")

    def test_s_maxage_drives_shared_decision(self) -> None:
        response = parse_cache_control("max-age=10, s-maxage=100")
        lifetime = freshness_lifetime(response, shared=True)
        self.assertEqual(decide(response, shared=True, age=50, lifetime=lifetime).action, "store_fresh")
        lifetime = freshness_lifetime(response, shared=False)
        self.assertEqual(decide(response, shared=False, age=50, lifetime=lifetime).action, "revalidate")

    def test_invalid_numeric_inputs_raise(self) -> None:
        with self.assertRaises(ValueError):
            decide(CacheControl(), age=-1, lifetime=10)
        with self.assertRaises(ValueError):
            decide(CacheControl(), age=1, lifetime=-10)
        with self.assertRaises(TypeError):
            decide(CacheControl(), age="1", lifetime=10)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
