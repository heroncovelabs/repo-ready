import unittest

from repo_ready import http_cache_validator_d25o2_135 as cv
from repo_ready.http_cache_validator_d25o2_135 import (
    ACTIONS,
    CacheControl,
    current_age,
    decide,
    freshness_lifetime,
    parse_age,
    parse_cache_control,
)


class TestParsing(unittest.TestCase):
    def test_module_exports(self) -> None:
        for name in cv.__all__:
            self.assertTrue(hasattr(cv, name), name)

    def test_actions_constant(self) -> None:
        self.assertEqual(ACTIONS, ("store_fresh", "serve_stale", "revalidate", "bypass"))

    def test_none_and_empty_give_no_directives(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(""), CacheControl())
        self.assertEqual(parse_cache_control("  ,  "), CacheControl())

    def test_case_insensitive_directives(self) -> None:
        parsed = parse_cache_control("MAX-AGE=60, S-MaxAge=120, No-Cache, NO-STORE, Immutable, Private")
        self.assertEqual(parsed.max_age, 60)
        self.assertEqual(parsed.s_maxage, 120)
        self.assertTrue(parsed.no_cache)
        self.assertTrue(parsed.no_store)
        self.assertTrue(parsed.immutable)
        self.assertTrue(parsed.private)
        self.assertFalse(parsed.public)

    def test_public_and_stale_while_revalidate(self) -> None:
        parsed = parse_cache_control("public, max-age=10, stale-while-revalidate=30")
        self.assertTrue(parsed.public)
        self.assertEqual(parsed.stale_while_revalidate, 30)
        self.assertEqual(parsed.invalid, ())

    def test_quoted_argument_accepted(self) -> None:
        self.assertEqual(parse_cache_control('max-age="15"').max_age, 15)

    def test_quoted_field_list_does_not_split(self) -> None:
        parsed = parse_cache_control('no-cache="Set-Cookie, X-Foo", max-age=5')
        self.assertTrue(parsed.no_cache)
        self.assertEqual(parsed.max_age, 5)

    def test_unknown_directives_ignored(self) -> None:
        parsed = parse_cache_control("community=\"UCI\", max-age=3, foo")
        self.assertEqual(parsed.max_age, 3)
        self.assertEqual(parsed.invalid, ())

    def test_zero_is_valid(self) -> None:
        self.assertEqual(parse_cache_control("max-age=0").max_age, 0)

    def test_negative_max_age_is_invalid(self) -> None:
        parsed = parse_cache_control("max-age=-5")
        self.assertIsNone(parsed.max_age)
        self.assertEqual(parsed.invalid, ("max-age",))

    def test_non_integer_delta_is_invalid(self) -> None:
        for value in ["1.5", "abc", "", "1e3", "+3", "10s"]:
            with self.subTest(value=value):
                parsed = parse_cache_control(f"max-age={value}")
                self.assertIsNone(parsed.max_age)
                self.assertEqual(parsed.invalid, ("max-age",))

    def test_delta_without_argument_is_invalid(self) -> None:
        parsed = parse_cache_control("s-maxage")
        self.assertIsNone(parsed.s_maxage)
        self.assertEqual(parsed.invalid, ("s-maxage",))

    def test_flag_with_argument_is_invalid(self) -> None:
        parsed = parse_cache_control("no-store=yes")
        self.assertFalse(parsed.no_store)
        self.assertEqual(parsed.invalid, ("no-store",))

    def test_malformed_header_does_not_crash(self) -> None:
        parsed = parse_cache_control("max-age=, =5, ,,max-age=abc, stale-while-revalidate=-1")
        self.assertIsNone(parsed.max_age)
        self.assertIsNone(parsed.stale_while_revalidate)
        self.assertEqual(parsed.invalid, ("max-age", "max-age", "stale-while-revalidate"))

    def test_conflicting_duplicates_are_invalid(self) -> None:
        parsed = parse_cache_control("max-age=10, max-age=20")
        self.assertIsNone(parsed.max_age)
        self.assertEqual(parsed.invalid, ("max-age",))

    def test_repeated_equal_duplicates_are_kept(self) -> None:
        parsed = parse_cache_control("max-age=10, max-age=10")
        self.assertEqual(parsed.max_age, 10)
        self.assertEqual(parsed.invalid, ())

    def test_non_string_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_cache_control(b"max-age=1")  # type: ignore[arg-type]

    def test_parse_age(self) -> None:
        self.assertIsNone(parse_age(None))
        self.assertEqual(parse_age("0"), 0)
        self.assertEqual(parse_age(" 42 "), 42)
        self.assertIsNone(parse_age("-1"))
        self.assertIsNone(parse_age("2.5"))
        self.assertIsNone(parse_age(""))
        with self.assertRaises(TypeError):
            parse_age(7)  # type: ignore[arg-type]


class TestFreshnessLifetime(unittest.TestCase):
    def test_shared_prefers_s_maxage(self) -> None:
        response = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(response, shared=True), 600)

    def test_private_ignores_s_maxage(self) -> None:
        response = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(response, shared=False), 60)

    def test_s_maxage_alone_only_for_shared(self) -> None:
        response = parse_cache_control("s-maxage=30")
        self.assertEqual(freshness_lifetime(response, shared=True), 30)
        self.assertEqual(freshness_lifetime(response, shared=False), 0)

    def test_no_freshness_directive_is_zero(self) -> None:
        self.assertEqual(freshness_lifetime(CacheControl(), shared=True), 0)

    def test_rejects_non_cache_control(self) -> None:
        with self.assertRaises(TypeError):
            freshness_lifetime("max-age=1", shared=True)  # type: ignore[arg-type]


class TestCurrentAge(unittest.TestCase):
    def test_resident_time_adds_to_age(self) -> None:
        # Date=1000, request=1000, response=1000 -> apparent age 0; now 1030 -> age 30.
        self.assertEqual(
            current_age(date=1000, request_time=1000, response_time=1000, now=1030), 30.0
        )

    def test_age_header_counts(self) -> None:
        # corrected_age_value = 100 + (1000-1000) = 100; resident 0 -> 100.
        self.assertEqual(
            current_age(date=1000, request_time=1000, response_time=1000, now=1000, age_value=100), 100.0
        )

    def test_clock_skew_uses_apparent_age_floor(self) -> None:
        # Date is 50s before response: apparent age 50 beats Age=10.
        self.assertEqual(
            current_age(date=950, request_time=1000, response_time=1000, now=1000, age_value=10), 50.0
        )

    def test_transit_time_is_added(self) -> None:
        # Apparent age 0, Age=5 plus 2s transit = 7; resident 3 -> 10.
        self.assertEqual(
            current_age(date=1000, request_time=1000, response_time=1002, now=1005, age_value=5), 10.0
        )

    def test_invalid_ordering_rejected(self) -> None:
        with self.assertRaises(ValueError):
            current_age(date=0, request_time=5, response_time=4, now=10)
        with self.assertRaises(ValueError):
            current_age(date=0, request_time=0, response_time=11, now=10)

    def test_invalid_inputs_rejected(self) -> None:
        with self.assertRaises(ValueError):
            current_age(date=float("nan"), request_time=0, response_time=0, now=0)
        with self.assertRaises(TypeError):
            current_age(date="0", request_time=0, response_time=0, now=0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            current_age(date=0, request_time=0, response_time=0, now=0, age_value=True)
        with self.assertRaises(ValueError):
            current_age(date=0, request_time=0, response_time=0, now=0, age_value=-1)


class TestDecide(unittest.TestCase):
    def test_fresh_is_store_fresh(self) -> None:
        result = decide(CacheControl(), parse_cache_control("max-age=60"), age=10, shared=False)
        self.assertEqual((result.action, result.freshness_lifetime, result.current_age), ("store_fresh", 60, 10))

    def test_age_equal_to_lifetime_is_stale(self) -> None:
        result = decide(CacheControl(), parse_cache_control("max-age=60"), age=60, shared=False)
        self.assertEqual(result.action, "revalidate")

    def test_s_maxage_override_for_shared_cache(self) -> None:
        response = parse_cache_control("max-age=5, s-maxage=100")
        shared = decide(CacheControl(), response, age=50, shared=True)
        private = decide(CacheControl(), response, age=50, shared=False)
        self.assertEqual((shared.action, shared.freshness_lifetime), ("store_fresh", 100))
        self.assertEqual((private.action, private.freshness_lifetime), ("revalidate", 5))

    def test_no_store_precedence_over_freshness(self) -> None:
        response = parse_cache_control("max-age=600, no-store")
        result = decide(CacheControl(), response, age=0, shared=False)
        self.assertEqual(result.action, "bypass")
        self.assertEqual(result.reason, "no-store")

    def test_request_no_store_bypasses(self) -> None:
        result = decide(parse_cache_control("no-store"), parse_cache_control("max-age=600"), age=0, shared=True)
        self.assertEqual(result.action, "bypass")

    def test_no_store_precedence_over_private_check(self) -> None:
        result = decide(CacheControl(), parse_cache_control("private, no-store"), age=0, shared=True)
        self.assertEqual(result.reason, "no-store")

    def test_private_response_bypasses_shared_cache_only(self) -> None:
        response = parse_cache_control("private, max-age=60")
        self.assertEqual(decide(CacheControl(), response, age=0, shared=True).action, "bypass")
        self.assertEqual(decide(CacheControl(), response, age=0, shared=False).action, "store_fresh")

    def test_no_cache_forces_revalidate_even_when_fresh(self) -> None:
        result = decide(CacheControl(), parse_cache_control("no-cache, max-age=60"), age=0, shared=False)
        self.assertEqual((result.action, result.reason), ("revalidate", "response no-cache"))

    def test_request_no_cache_forces_revalidate(self) -> None:
        result = decide(parse_cache_control("no-cache"), parse_cache_control("max-age=60"), age=0, shared=False)
        self.assertEqual((result.action, result.reason), ("revalidate", "request no-cache"))

    def test_stale_while_revalidate_serves_stale(self) -> None:
        # lifetime 60, age 70: staleness 10 <= swr 30.
        response = parse_cache_control("max-age=60, stale-while-revalidate=30")
        result = decide(CacheControl(), response, age=70, shared=False)
        self.assertEqual((result.action, result.current_age), ("serve_stale", 70))

    def test_stale_while_revalidate_boundary_and_expiry(self) -> None:
        response = parse_cache_control("max-age=60, stale-while-revalidate=30")
        self.assertEqual(decide(CacheControl(), response, age=90, shared=False).action, "serve_stale")
        self.assertEqual(decide(CacheControl(), response, age=90.5, shared=False).action, "revalidate")

    def test_must_revalidate_blocks_serve_stale(self) -> None:
        response = parse_cache_control("max-age=60, stale-while-revalidate=30, must-revalidate")
        self.assertEqual(decide(CacheControl(), response, age=70, shared=False).action, "revalidate")

    def test_proxy_revalidate_only_applies_to_shared(self) -> None:
        response = parse_cache_control("max-age=60, stale-while-revalidate=30, proxy-revalidate")
        self.assertEqual(decide(CacheControl(), response, age=70, shared=True).action, "revalidate")
        self.assertEqual(decide(CacheControl(), response, age=70, shared=False).action, "serve_stale")

    def test_stale_without_swr_revalidates(self) -> None:
        result = decide(CacheControl(), parse_cache_control("max-age=10"), age=11, shared=False)
        self.assertEqual((result.action, result.reason), ("revalidate", "stale"))

    def test_no_lifetime_means_revalidate(self) -> None:
        self.assertEqual(decide(CacheControl(), CacheControl(), age=0, shared=True).action, "revalidate")

    def test_invalid_age_rejected(self) -> None:
        with self.assertRaises(ValueError):
            decide(CacheControl(), CacheControl(), age=-1, shared=True)
        with self.assertRaises(ValueError):
            decide(CacheControl(), CacheControl(), age=float("inf"), shared=True)
        with self.assertRaises(TypeError):
            decide("max-age=1", CacheControl(), age=0, shared=True)  # type: ignore[arg-type]

    def test_malformed_max_age_gives_no_lifetime(self) -> None:
        response = parse_cache_control("max-age=-5")
        self.assertEqual(decide(CacheControl(), response, age=0, shared=False).action, "revalidate")


if __name__ == "__main__":
    unittest.main()
