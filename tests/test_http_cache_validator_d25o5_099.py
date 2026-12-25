import unittest

from repo_ready import http_cache_validator_d25o5_099 as mod
from repo_ready.http_cache_validator_d25o5_099 import (
    ACTIONS,
    BYPASS,
    REVALIDATE,
    SERVE_STALE,
    STORE_FRESH,
    CacheControl,
    currentAge,
    decide,
    freshnessLifetime,
    parseAgeHeader,
    parseCacheControl,
)


class TestModuleSurface(unittest.TestCase):
    def test_exports(self) -> None:
        for name in mod.__all__:
            self.assertTrue(hasattr(mod, name), name)

    def test_actions(self) -> None:
        self.assertEqual(ACTIONS, ("store_fresh", "serve_stale", "revalidate", "bypass"))


class TestParseDirectives(unittest.TestCase):
    def test_basic_directives(self) -> None:
        cc = parseCacheControl("public, max-age=60, s-maxage=120")
        self.assertEqual(cc.max_age, 60)
        self.assertEqual(cc.s_maxage, 120)
        self.assertTrue(cc.public)
        self.assertFalse(cc.private)
        self.assertEqual(cc.malformed, ())

    def test_case_insensitive_names(self) -> None:
        cc = parseCacheControl("MAX-AGE=5, No-Store, IMMUTABLE, Stale-While-Revalidate=30")
        self.assertEqual(cc.max_age, 5)
        self.assertTrue(cc.no_store)
        self.assertTrue(cc.immutable)
        self.assertEqual(cc.stale_while_revalidate, 30)

    def test_private_and_no_cache_fields(self) -> None:
        cc = parseCacheControl('private="Set-Cookie, X-Auth", no-cache="Age"')
        self.assertTrue(cc.private)
        self.assertEqual(cc.private_fields, ("set-cookie", "x-auth"))
        self.assertTrue(cc.no_cache)
        self.assertEqual(cc.no_cache_fields, ("age",))

    def test_bare_no_cache_has_no_fields(self) -> None:
        cc = parseCacheControl("no-cache")
        self.assertTrue(cc.no_cache)
        self.assertEqual(cc.no_cache_fields, ())

    def test_flags(self) -> None:
        cc = parseCacheControl("no-transform, must-revalidate, proxy-revalidate")
        self.assertTrue(cc.no_transform)
        self.assertTrue(cc.must_revalidate)
        self.assertTrue(cc.proxy_revalidate)

    def test_none_and_empty_give_defaults(self) -> None:
        self.assertEqual(parseCacheControl(None), CacheControl())
        self.assertEqual(parseCacheControl(""), CacheControl())
        self.assertEqual(parseCacheControl(" , ,"), CacheControl())

    def test_unknown_extension_ignored(self) -> None:
        cc = parseCacheControl("x-custom=1, max-age=3")
        self.assertEqual(cc.max_age, 3)
        self.assertEqual(cc.malformed, ())

    def test_non_string_raises(self) -> None:
        with self.assertRaises(TypeError):
            parseCacheControl(60)  # type: ignore[arg-type]


class TestMalformedDirectives(unittest.TestCase):
    def test_negative_max_age_ignored(self) -> None:
        cc = parseCacheControl("max-age=-1")
        self.assertIsNone(cc.max_age)
        self.assertEqual(cc.malformed, ("max-age",))

    def test_non_integer_max_age_ignored(self) -> None:
        cc = parseCacheControl("max-age=1.5")
        self.assertIsNone(cc.max_age)
        self.assertEqual(cc.malformed, ("max-age",))

    def test_empty_and_missing_value(self) -> None:
        cc = parseCacheControl("s-maxage=, max-age")
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.max_age)
        self.assertEqual(cc.malformed, ("s-maxage", "max-age"))

    def test_quoted_delta_is_malformed(self) -> None:
        cc = parseCacheControl('max-age="60"')
        self.assertIsNone(cc.max_age)
        self.assertEqual(cc.malformed, ("max-age",))

    def test_stale_while_revalidate_negative_ignored(self) -> None:
        cc = parseCacheControl("stale-while-revalidate=-30")
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertEqual(cc.malformed, ("stale-while-revalidate",))

    def test_conflicting_repeats_are_malformed(self) -> None:
        cc = parseCacheControl("max-age=10, max-age=20")
        self.assertIsNone(cc.max_age)
        self.assertEqual(cc.malformed, ("max-age",))

    def test_identical_repeats_are_accepted(self) -> None:
        cc = parseCacheControl("max-age=10, max-age=10")
        self.assertEqual(cc.max_age, 10)
        self.assertEqual(cc.malformed, ())

    def test_invalid_token_name_recorded(self) -> None:
        cc = parseCacheControl("bad name=1, no-store")
        self.assertTrue(cc.no_store)
        self.assertEqual(cc.malformed, ("bad name=1",))

    def test_parse_age_header(self) -> None:
        self.assertEqual(parseAgeHeader("42"), 42)
        self.assertEqual(parseAgeHeader(" 0 "), 0)
        self.assertIsNone(parseAgeHeader("-5"))
        self.assertIsNone(parseAgeHeader("2.0"))
        self.assertIsNone(parseAgeHeader(""))
        self.assertIsNone(parseAgeHeader(None))

    def test_parse_age_header_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parseAgeHeader(5)  # type: ignore[arg-type]


class TestFreshnessLifetime(unittest.TestCase):
    def test_shared_uses_s_maxage(self) -> None:
        cc = parseCacheControl("max-age=60, s-maxage=120")
        self.assertEqual(freshnessLifetime(cc, shared=True), 120)

    def test_private_ignores_s_maxage(self) -> None:
        cc = parseCacheControl("max-age=60, s-maxage=120")
        self.assertEqual(freshnessLifetime(cc, shared=False), 60)

    def test_s_maxage_alone_gives_zero_for_private(self) -> None:
        cc = parseCacheControl("s-maxage=120")
        self.assertEqual(freshnessLifetime(cc), 0)
        self.assertEqual(freshnessLifetime(cc, shared=True), 120)

    def test_no_directive_gives_zero(self) -> None:
        self.assertEqual(freshnessLifetime(CacheControl()), 0)

    def test_zero_max_age(self) -> None:
        self.assertEqual(freshnessLifetime(parseCacheControl("max-age=0")), 0)

    def test_type_error(self) -> None:
        with self.assertRaises(TypeError):
            freshnessLifetime({})  # type: ignore[arg-type]


class TestCurrentAge(unittest.TestCase):
    def test_age_header_plus_resident_time(self) -> None:
        self.assertEqual(currentAge("5", None, response_time=100, now=110), 15)

    def test_date_apparent_age_wins_when_larger(self) -> None:
        self.assertEqual(currentAge(None, 90, response_time=100, now=110), 20)

    def test_malformed_age_treated_as_absent(self) -> None:
        self.assertEqual(currentAge("-5", None, response_time=100, now=100), 0)
        self.assertEqual(currentAge("abc", None, response_time=100, now=103), 3)

    def test_same_instant_is_zero(self) -> None:
        self.assertEqual(currentAge(None, None, response_time=50, now=50), 0)

    def test_now_before_response_rejected(self) -> None:
        with self.assertRaises(ValueError):
            currentAge(None, None, response_time=100, now=99)

    def test_negative_or_bad_types_rejected(self) -> None:
        with self.assertRaises(ValueError):
            currentAge(None, None, response_time=-1, now=0)
        with self.assertRaises(TypeError):
            currentAge(None, None, response_time=1.0, now=2)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            currentAge(-3, None, response_time=0, now=0)
        with self.assertRaises(ValueError):
            currentAge(None, -1, response_time=0, now=0)


class TestDecide(unittest.TestCase):
    def test_fresh_is_stored(self) -> None:
        result = decide(parseCacheControl("max-age=60"), lifetime=60, age=10)
        self.assertEqual((result.action, result.reason), (STORE_FRESH, "fresh"))

    def test_age_equal_to_lifetime_is_stale(self) -> None:
        result = decide(parseCacheControl("max-age=60"), lifetime=60, age=60)
        self.assertEqual(result.action, REVALIDATE)

    def test_no_store_precedence_over_everything(self) -> None:
        response = parseCacheControl("no-store, max-age=60, stale-while-revalidate=100")
        self.assertEqual(decide(response, lifetime=60, age=0).action, BYPASS)
        self.assertEqual(decide(response, lifetime=60, age=70).action, BYPASS)

    def test_request_no_store_bypasses(self) -> None:
        response = parseCacheControl("max-age=60")
        request = parseCacheControl("no-store")
        self.assertEqual(decide(response, request, lifetime=60, age=0).action, BYPASS)

    def test_private_response_bypasses_shared_cache_only(self) -> None:
        response = parseCacheControl("private, max-age=60")
        self.assertEqual(decide(response, lifetime=60, age=0, shared=True).action, BYPASS)
        self.assertEqual(decide(response, lifetime=60, age=0, shared=False).action, STORE_FRESH)

    def test_no_cache_forces_revalidation(self) -> None:
        response = parseCacheControl("no-cache, max-age=60")
        self.assertEqual(decide(response, lifetime=60, age=0).action, REVALIDATE)
        request = parseCacheControl("no-cache")
        plain = parseCacheControl("max-age=60")
        self.assertEqual(decide(plain, request, lifetime=60, age=0).action, REVALIDATE)

    def test_stale_while_revalidate_serves_stale(self) -> None:
        response = parseCacheControl("max-age=60, stale-while-revalidate=30")
        self.assertEqual(decide(response, lifetime=60, age=70).action, SERVE_STALE)

    def test_stale_while_revalidate_window_boundary(self) -> None:
        response = parseCacheControl("max-age=60, stale-while-revalidate=30")
        # overshoot 29 is inside the window, overshoot 30 is outside it
        self.assertEqual(decide(response, lifetime=60, age=89).action, SERVE_STALE)
        self.assertEqual(decide(response, lifetime=60, age=90).action, REVALIDATE)

    def test_stale_without_window_revalidates(self) -> None:
        response = parseCacheControl("max-age=60")
        self.assertEqual(decide(response, lifetime=60, age=61).action, REVALIDATE)

    def test_must_revalidate_blocks_stale_serving(self) -> None:
        response = parseCacheControl("max-age=60, stale-while-revalidate=30, must-revalidate")
        self.assertEqual(decide(response, lifetime=60, age=70).action, REVALIDATE)

    def test_proxy_revalidate_only_for_shared(self) -> None:
        response = parseCacheControl("max-age=60, stale-while-revalidate=30, proxy-revalidate")
        self.assertEqual(decide(response, lifetime=60, age=70, shared=True).action, REVALIDATE)
        self.assertEqual(decide(response, lifetime=60, age=70, shared=False).action, SERVE_STALE)

    def test_request_max_age_caps_lifetime(self) -> None:
        response = parseCacheControl("max-age=600")
        request = parseCacheControl("max-age=5")
        self.assertEqual(decide(response, request, lifetime=600, age=10).action, REVALIDATE)
        self.assertEqual(decide(response, request, lifetime=600, age=2).action, STORE_FRESH)

    def test_invalid_inputs_rejected(self) -> None:
        response = parseCacheControl("max-age=60")
        with self.assertRaises(TypeError):
            decide({}, lifetime=60, age=0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            decide(response, {}, lifetime=60, age=0)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            decide(response, lifetime=-1, age=0)
        with self.assertRaises(ValueError):
            decide(response, lifetime=60, age=-1)


class TestEndToEnd(unittest.TestCase):
    def test_shared_cache_fresh_from_s_maxage(self) -> None:
        response = parseCacheControl("max-age=10, s-maxage=300")
        lifetime = freshnessLifetime(response, shared=True)
        age = currentAge("100", None, response_time=0, now=0)
        self.assertEqual(decide(response, lifetime=lifetime, age=age, shared=True).action, STORE_FRESH)

    def test_private_cache_same_response_is_stale(self) -> None:
        response = parseCacheControl("max-age=10, s-maxage=300")
        lifetime = freshnessLifetime(response, shared=False)
        age = currentAge("100", None, response_time=0, now=0)
        self.assertEqual(decide(response, lifetime=lifetime, age=age, shared=False).action, REVALIDATE)

    def test_malformed_age_does_not_change_decision(self) -> None:
        response = parseCacheControl("max-age=60")
        lifetime = freshnessLifetime(response)
        age = currentAge("-99", None, response_time=0, now=5)
        self.assertEqual(decide(response, lifetime=lifetime, age=age).action, STORE_FRESH)


if __name__ == "__main__":
    unittest.main()
