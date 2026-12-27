import unittest

from repo_ready import http_cache_validator_d27o9b_011 as hcv
from repo_ready.http_cache_validator_d27o9b_011 import (
    ACTIONS,
    CacheDirectives,
    computeCurrentAge,
    computeFreshnessLifetime,
    decideCacheAction,
    parseCacheControl,
)


class TestSurface(unittest.TestCase):
    def test_exports(self) -> None:
        for name in hcv.__all__:
            self.assertTrue(hasattr(hcv, name), name)

    def test_aliases_and_actions(self) -> None:
        self.assertIs(hcv.parse_cache_control, parseCacheControl)
        self.assertIs(hcv.decide_cache_action, decideCacheAction)
        self.assertEqual(ACTIONS, ("store_fresh", "revalidate", "serve_stale", "bypass"))


class TestParsing(unittest.TestCase):
    def test_none_and_empty(self) -> None:
        self.assertEqual(parseCacheControl(None), CacheDirectives())
        self.assertEqual(parseCacheControl(""), CacheDirectives())
        self.assertEqual(parseCacheControl(" , ,"), CacheDirectives())

    def test_case_insensitive_names(self) -> None:
        d = parseCacheControl("MAX-AGE=60, S-MaxAge=120, NO-STORE, Public")
        self.assertEqual((d.max_age, d.s_maxage, d.no_store, d.public), (60, 120, True, True))

    def test_flags(self) -> None:
        d = parseCacheControl("immutable, must-revalidate, proxy-revalidate, only-if-cached, no-transform")
        self.assertTrue(d.immutable and d.must_revalidate and d.proxy_revalidate)
        self.assertTrue(d.only_if_cached and d.no_transform)
        self.assertEqual(d.malformed, ())

    def test_stale_while_revalidate_and_if_error(self) -> None:
        d = parseCacheControl("max-age=10, stale-while-revalidate=30, stale-if-error=300")
        self.assertEqual((d.stale_while_revalidate, d.stale_if_error), (30, 300))

    def test_empty_delta_value_is_malformed_not_zero(self) -> None:
        d = parseCacheControl("max-age=, s-maxage=")
        self.assertIsNone(d.max_age)
        self.assertIsNone(d.s_maxage)
        self.assertEqual(len(d.malformed), 2)

    def test_private_and_no_cache_with_fields(self) -> None:
        d = parseCacheControl('no-cache="Set-Cookie, X-Foo", private="Authorization"')
        self.assertTrue(d.no_cache and d.private)
        self.assertEqual(d.no_cache_fields, ("set-cookie", "x-foo"))
        self.assertEqual(d.private_fields, ("authorization",))

    def test_bare_no_cache_and_private(self) -> None:
        d = parseCacheControl("no-cache, private")
        self.assertTrue(d.no_cache and d.private)
        self.assertEqual(d.no_cache_fields, ())
        self.assertEqual(d.private_fields, ())

    def test_quoted_comma_does_not_split(self) -> None:
        d = parseCacheControl('private="a,b", max-age=5')
        self.assertEqual(d.private_fields, ("a", "b"))
        self.assertEqual(d.max_age, 5)

    def test_zero_max_age_is_valid(self) -> None:
        self.assertEqual(parseCacheControl("max-age=0").max_age, 0)

    def test_quoted_delta_seconds(self) -> None:
        self.assertEqual(parseCacheControl('max-age="42"').max_age, 42)

    def test_duplicate_delta_keeps_first(self) -> None:
        self.assertEqual(parseCacheControl("max-age=5, max-age=9").max_age, 5)

    def test_malformed_negative_and_non_integer_ages_are_ignored(self) -> None:
        for header in ["max-age=-1", "max-age=1.5", "max-age=abc", "max-age=", "max-age", "s-maxage=+3",
                       "stale-while-revalidate=-2"]:
            with self.subTest(header=header):
                d = parseCacheControl(header)
                self.assertIsNone(d.max_age)
                self.assertIsNone(d.s_maxage)
                self.assertIsNone(d.stale_while_revalidate)
                self.assertEqual(len(d.malformed), 1)

    def test_malformed_does_not_crash_on_bad_tokens(self) -> None:
        d = parseCacheControl("max-age=10, @@bogus, no-store=yes")
        self.assertEqual(d.max_age, 10)
        self.assertTrue(d.no_store is False)
        self.assertEqual(len(d.malformed), 2)

    def test_unterminated_quote_raises(self) -> None:
        with self.assertRaises(ValueError):
            parseCacheControl('private="open')

    def test_non_string_raises(self) -> None:
        with self.assertRaises(TypeError):
            parseCacheControl(42)  # type: ignore[arg-type]


class TestFreshnessLifetime(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared(self) -> None:
        d = parseCacheControl("max-age=60, s-maxage=600")
        self.assertEqual(computeFreshnessLifetime(d, shared=True), 600)
        self.assertEqual(computeFreshnessLifetime(d, shared=False), 60)

    def test_s_maxage_only_for_shared(self) -> None:
        d = parseCacheControl("s-maxage=30")
        self.assertEqual(computeFreshnessLifetime(d, shared=True), 30)
        self.assertEqual(computeFreshnessLifetime(d, shared=False), 0)

    def test_zero_s_maxage_overrides_max_age(self) -> None:
        d = parseCacheControl("max-age=100, s-maxage=0")
        self.assertEqual(computeFreshnessLifetime(d, shared=True), 0)

    def test_no_lifetime(self) -> None:
        self.assertEqual(computeFreshnessLifetime(CacheDirectives(), shared=True), 0)

    def test_wrong_type_raises(self) -> None:
        with self.assertRaises(TypeError):
            computeFreshnessLifetime({"max_age": 1}, shared=True)  # type: ignore[arg-type]


class TestCurrentAge(unittest.TestCase):
    def test_simple_resident_age(self) -> None:
        # Date=1000, response at 1000, request at 1000, now 1030 -> age 30
        self.assertEqual(computeCurrentAge(None, 1000, 1000, 1000, 1030), 30)

    def test_age_header_used_when_larger_than_apparent(self) -> None:
        # apparent age 0; Age header 50 -> corrected initial age 50; resident 10
        self.assertEqual(computeCurrentAge("50", 1000, 1000, 1000, 1010), 60)

    def test_negative_age_header_treated_as_zero(self) -> None:
        self.assertEqual(computeCurrentAge("-5", 1000, 1000, 1000, 1010), 10)

    def test_non_integer_age_header_treated_as_zero(self) -> None:
        self.assertEqual(computeCurrentAge("abc", 1000, 1000, 1000, 1010), 10)

    def test_negative_integer_age_header_treated_as_zero(self) -> None:
        self.assertEqual(computeCurrentAge(-7, 1000, 1000, 1000, 1010), 10)

    def test_apparent_age_dominates(self) -> None:
        # response_time 1100, Date 1000 -> apparent 100
        self.assertEqual(computeCurrentAge("5", 1000, 1100, 1100, 1100), 100)

    def test_response_delay_counted(self) -> None:
        # request 1000, response 1004: delay 4; Age 0 -> initial max(0, 4)=4; resident 0
        self.assertEqual(computeCurrentAge("0", 1004, 1004, 1000, 1004), 4)

    def test_invalid_ordering_raises(self) -> None:
        with self.assertRaises(ValueError):
            computeCurrentAge(None, 0, 5, 10, 20)
        with self.assertRaises(ValueError):
            computeCurrentAge(None, 0, 10, 0, 5)

    def test_non_integer_timestamp_raises(self) -> None:
        with self.assertRaises(TypeError):
            computeCurrentAge(None, 1.0, 1000, 1000, 1000)  # type: ignore[arg-type]


class TestDecisions(unittest.TestCase):
    def test_fresh_is_store_fresh(self) -> None:
        d = decideCacheAction(parseCacheControl("max-age=60"), shared=False, current_age=10)
        self.assertEqual((d.action, d.freshness_lifetime, d.current_age, d.reason), ("store_fresh", 60, 10, "fresh"))

    def test_exactly_expired_revalidates(self) -> None:
        d = decideCacheAction(parseCacheControl("max-age=60"), shared=False, current_age=60)
        self.assertEqual(d.action, "revalidate")

    def test_s_maxage_override_shared_vs_private(self) -> None:
        response = parseCacheControl("max-age=10, s-maxage=100")
        shared = decideCacheAction(response, shared=True, current_age=50)
        private = decideCacheAction(response, shared=False, current_age=50)
        self.assertEqual(shared.action, "store_fresh")
        self.assertEqual(shared.freshness_lifetime, 100)
        self.assertEqual(private.action, "revalidate")
        self.assertEqual(private.freshness_lifetime, 10)

    def test_no_store_precedence(self) -> None:
        response = parseCacheControl("max-age=600, no-store")
        d = decideCacheAction(response, shared=False, current_age=0)
        self.assertEqual(d.action, "bypass")
        self.assertEqual(d.reason, "no-store")

    def test_request_no_store_wins_over_fresh_response(self) -> None:
        d = decideCacheAction(parseCacheControl("max-age=600"), shared=True, current_age=0,
                              request=parseCacheControl("no-store"))
        self.assertEqual(d.action, "bypass")

    def test_no_store_precedes_no_cache(self) -> None:
        d = decideCacheAction(parseCacheControl("no-store, no-cache"), shared=False, current_age=0)
        self.assertEqual(d.action, "bypass")

    def test_no_cache_forces_revalidation_even_when_fresh(self) -> None:
        d = decideCacheAction(parseCacheControl("max-age=600, no-cache"), shared=False, current_age=1)
        self.assertEqual((d.action, d.reason), ("revalidate", "no-cache"))

    def test_request_no_cache_forces_revalidation(self) -> None:
        d = decideCacheAction(parseCacheControl("max-age=600"), shared=False, current_age=1,
                              request=parseCacheControl("no-cache"))
        self.assertEqual(d.action, "revalidate")

    def test_stale_while_revalidate_serves_stale_inside_window(self) -> None:
        response = parseCacheControl("max-age=60, stale-while-revalidate=30")
        self.assertEqual(decideCacheAction(response, shared=False, current_age=70).action, "serve_stale")
        self.assertEqual(decideCacheAction(response, shared=False, current_age=89).action, "serve_stale")

    def test_stale_while_revalidate_window_boundary(self) -> None:
        response = parseCacheControl("max-age=60, stale-while-revalidate=30")
        d = decideCacheAction(response, shared=False, current_age=90)
        self.assertEqual((d.action, d.reason), ("revalidate", "stale"))

    def test_stale_without_swr_revalidates(self) -> None:
        d = decideCacheAction(parseCacheControl("max-age=60"), shared=False, current_age=100)
        self.assertEqual(d.action, "revalidate")

    def test_shared_cache_bypasses_private(self) -> None:
        d = decideCacheAction(parseCacheControl("private, max-age=60"), shared=True, current_age=0)
        self.assertEqual(d.action, "bypass")
        private_cache = decideCacheAction(parseCacheControl("private, max-age=60"), shared=False, current_age=0)
        self.assertEqual(private_cache.action, "store_fresh")

    def test_unauthorized_request_bypasses_non_public_in_shared_cache(self) -> None:
        d = decideCacheAction(parseCacheControl("max-age=60"), shared=True, current_age=0, authorized=False)
        self.assertEqual(d.action, "bypass")
        public = decideCacheAction(parseCacheControl("max-age=60, public"), shared=True, current_age=0,
                                   authorized=False)
        self.assertEqual(public.action, "store_fresh")

    def test_shared_private_with_s_maxage_bypasses(self) -> None:
        # private takes precedence over the s-maxage lifetime in a shared cache
        response = parseCacheControl("private, s-maxage=600")
        self.assertEqual(decideCacheAction(response, shared=True, current_age=0).action, "bypass")
        self.assertEqual(decideCacheAction(response, shared=False, current_age=0).action, "revalidate")

    def test_zero_max_age_is_never_fresh(self) -> None:
        d = decideCacheAction(parseCacheControl("max-age=0"), shared=False, current_age=0)
        self.assertEqual(d.action, "revalidate")

    def test_invalid_inputs_raise(self) -> None:
        with self.assertRaises(ValueError):
            decideCacheAction(CacheDirectives(), shared=False, current_age=-1)
        with self.assertRaises(TypeError):
            decideCacheAction(CacheDirectives(), shared=False, current_age=1.5)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            decideCacheAction({}, shared=False, current_age=0)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
