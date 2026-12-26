import unittest

from repo_ready import http_cache_validator_d26o7c_186 as mod
from repo_ready.http_cache_validator_d26o7c_186 import (
    ACTIONS,
    CacheControl,
    current_age,
    decide,
    freshness_lifetime,
    parse_cache_control,
)


class TestParsing(unittest.TestCase):
    def test_exports(self) -> None:
        for name in mod.__all__:
            self.assertTrue(hasattr(mod, name), name)

    def test_actions_constant(self) -> None:
        self.assertEqual(ACTIONS, ("store_fresh", "revalidate", "serve_stale", "bypass"))

    def test_none_and_empty_give_defaults(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(""), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_case_insensitive_directives(self) -> None:
        parsed = parse_cache_control("MAX-AGE=60, S-Maxage=120, No-Cache, NO-STORE, Public")
        self.assertEqual(parsed.max_age, 60)
        self.assertEqual(parsed.s_maxage, 120)
        self.assertTrue(parsed.no_cache)
        self.assertTrue(parsed.no_store)
        self.assertTrue(parsed.public)
        self.assertFalse(parsed.private)

    def test_stale_while_revalidate_and_immutable(self) -> None:
        parsed = parse_cache_control("max-age=10, stale-while-revalidate=30, IMMUTABLE")
        self.assertEqual(parsed.stale_while_revalidate, 30)
        self.assertTrue(parsed.immutable)

    def test_private_with_field_list(self) -> None:
        parsed = parse_cache_control('private="Set-Cookie, X-Token"')
        self.assertTrue(parsed.private)
        self.assertEqual(parsed.private_fields, ("set-cookie", "x-token"))

    def test_quoted_delta_seconds_are_accepted(self) -> None:
        self.assertEqual(parse_cache_control('max-age="15"').max_age, 15)

    def test_negative_and_non_integer_ages_are_ignored(self) -> None:
        for header in ["max-age=-1", "max-age=1.5", "max-age=", "max-age=abc", "max-age=+5", "s-maxage=-3"]:
            with self.subTest(header=header):
                parsed = parse_cache_control(header)
                self.assertIsNone(parsed.max_age)
                self.assertIsNone(parsed.s_maxage)

    def test_first_valid_duplicate_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=-1, max-age=20").max_age, 20)
        self.assertEqual(parse_cache_control("max-age=5, max-age=20").max_age, 5)

    def test_unknown_directives_are_recorded(self) -> None:
        self.assertEqual(parse_cache_control("x-custom, foo=1, x-custom").unknown, ("x-custom", "foo"))

    def test_non_string_raises(self) -> None:
        with self.assertRaises(TypeError):
            parse_cache_control(60)  # type: ignore[arg-type]


class TestFreshnessLifetime(unittest.TestCase):
    def test_max_age_applies_to_both_caches(self) -> None:
        response = parse_cache_control("max-age=100")
        self.assertEqual(freshness_lifetime(response, shared=True), 100)
        self.assertEqual(freshness_lifetime(response, shared=False), 100)

    def test_s_maxage_overrides_max_age_for_shared_only(self) -> None:
        response = parse_cache_control("max-age=100, s-maxage=30")
        self.assertEqual(freshness_lifetime(response, shared=True), 30)
        self.assertEqual(freshness_lifetime(response, shared=False), 100)

    def test_expires_used_when_no_max_age(self) -> None:
        self.assertEqual(freshness_lifetime(CacheControl(), shared=True, expires_delta=50), 50)
        self.assertEqual(freshness_lifetime(CacheControl(), shared=True, expires_delta=-5), 0)

    def test_nothing_known_is_zero(self) -> None:
        self.assertEqual(freshness_lifetime(CacheControl(), shared=False), 0)

    def test_bad_inputs_raise(self) -> None:
        with self.assertRaises(TypeError):
            freshness_lifetime({}, shared=True)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            freshness_lifetime(CacheControl(), shared=True, expires_delta=1.5)  # type: ignore[arg-type]


class TestCurrentAge(unittest.TestCase):
    def test_age_header_and_residence_time(self) -> None:
        # Apparent age 0 (Date equals response time), Age header 10, no delay,
        # resident for 5 seconds: 10 + 5.
        age = current_age(request_time=100, response_time=100, now=105, date=100, age_header="10")
        self.assertEqual(age, 15)

    def test_apparent_age_wins_over_small_age_header(self) -> None:
        age = current_age(request_time=100, response_time=100, now=100, date=90, age_header="2")
        self.assertEqual(age, 10)

    def test_malformed_age_header_is_ignored(self) -> None:
        for header in ["-4", "1.5", "", "soon"]:
            with self.subTest(header=header):
                self.assertEqual(
                    current_age(request_time=0, response_time=0, now=3, date=0, age_header=header), 3
                )

    def test_missing_date_uses_response_time(self) -> None:
        # Date missing -> apparent age 0; response delay 50 s is added to the
        # corrected age; resident time 10 s.  Total 60.
        self.assertEqual(current_age(request_time=0, response_time=50, now=60), 60)

    def test_negative_times_raise(self) -> None:
        with self.assertRaises(ValueError):
            current_age(request_time=-1, response_time=0, now=0)
        with self.assertRaises(TypeError):
            current_age(request_time=0, response_time=0, now="0")  # type: ignore[arg-type]


class TestDecide(unittest.TestCase):
    def test_fresh_response_is_stored(self) -> None:
        response = parse_cache_control("max-age=60")
        decision = decide(response, shared=True, age=10)
        self.assertEqual(
            (decision.action, decision.freshness_lifetime, decision.current_age, decision.reason),
            ("store_fresh", 60, 10, "fresh"),
        )

    def test_s_maxage_makes_shared_cache_stale_sooner(self) -> None:
        response = parse_cache_control("max-age=600, s-maxage=20")
        self.assertEqual(decide(response, shared=True, age=30).action, "revalidate")
        self.assertEqual(decide(response, shared=False, age=30).action, "store_fresh")

    def test_no_store_takes_precedence(self) -> None:
        response = parse_cache_control("no-store, max-age=600, stale-while-revalidate=600")
        decision = decide(response, shared=False, age=0)
        self.assertEqual((decision.action, decision.reason), ("bypass", "no-store"))
        request = parse_cache_control("no-store")
        self.assertEqual(decide(CacheControl(max_age=60), shared=False, age=0, request=request).action, "bypass")

    def test_private_response_bypasses_shared_cache_only(self) -> None:
        response = parse_cache_control("private, max-age=60")
        self.assertEqual(decide(response, shared=True, age=0).action, "bypass")
        self.assertEqual(decide(response, shared=False, age=0).action, "store_fresh")

    def test_no_cache_forces_revalidation(self) -> None:
        response = parse_cache_control("no-cache, max-age=60")
        self.assertEqual(decide(response, shared=False, age=0).reason, "response-no-cache")
        request = parse_cache_control("no-cache")
        self.assertEqual(decide(CacheControl(max_age=60), shared=False, age=0, request=request).action, "revalidate")

    def test_request_max_age_limits_reuse(self) -> None:
        request = parse_cache_control("max-age=5")
        response = CacheControl(max_age=60)
        self.assertEqual(decide(response, shared=False, age=5, request=request).action, "store_fresh")
        self.assertEqual(decide(response, shared=False, age=6, request=request).reason, "request-max-age-exceeded")

    def test_stale_while_revalidate_serves_stale_within_window(self) -> None:
        response = parse_cache_control("max-age=10, stale-while-revalidate=30")
        self.assertEqual(decide(response, shared=True, age=35).action, "serve_stale")
        self.assertEqual(decide(response, shared=True, age=40).action, "serve_stale")

    def test_stale_while_revalidate_window_boundary(self) -> None:
        response = parse_cache_control("max-age=10, stale-while-revalidate=30")
        decision = decide(response, shared=True, age=41)
        self.assertEqual((decision.action, decision.reason), ("revalidate", "stale"))

    def test_must_revalidate_blocks_serve_stale(self) -> None:
        response = parse_cache_control("max-age=10, stale-while-revalidate=30, must-revalidate")
        self.assertEqual(decide(response, shared=False, age=15).action, "revalidate")

    def test_proxy_revalidate_blocks_serve_stale_only_when_shared(self) -> None:
        response = parse_cache_control("max-age=10, stale-while-revalidate=30, proxy-revalidate")
        self.assertEqual(decide(response, shared=True, age=15).action, "revalidate")
        self.assertEqual(decide(response, shared=False, age=15).action, "serve_stale")

    def test_stale_without_directive_revalidates(self) -> None:
        response = parse_cache_control("max-age=10")
        self.assertEqual(decide(response, shared=False, age=11).action, "revalidate")

    def test_zero_lifetime_is_never_fresh(self) -> None:
        self.assertEqual(decide(CacheControl(), shared=False, age=0).action, "revalidate")

    def test_negative_age_raises(self) -> None:
        with self.assertRaises(ValueError):
            decide(CacheControl(max_age=10), shared=False, age=-1)
        with self.assertRaises(TypeError):
            decide(CacheControl(max_age=10), shared=False, age=True)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
