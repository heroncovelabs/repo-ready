import unittest
from dataclasses import FrozenInstanceError

from repo_ready import http_cache_validator_d25o6b_023 as mod
from repo_ready.http_cache_validator_d25o6b_023 import (
    ACTIONS,
    CacheControl,
    CacheDecision,
    currentAge,
    decideCacheAction,
    freshnessLifetime,
    parseAgeHeader,
    parseCacheControl,
)

NO_DIRECTIVES = CacheControl()


class TestModuleSurface(unittest.TestCase):
    def test_exports(self) -> None:
        for name in mod.__all__:
            self.assertTrue(hasattr(mod, name), name)

    def test_snake_case_aliases(self) -> None:
        self.assertIs(mod.parse_cache_control, parseCacheControl)
        self.assertIs(mod.parse_age_header, parseAgeHeader)
        self.assertIs(mod.decide_cache_action, decideCacheAction)
        self.assertIs(mod.current_age, currentAge)
        self.assertIs(mod.freshness_lifetime, freshnessLifetime)

    def test_actions(self) -> None:
        self.assertEqual(ACTIONS, ("store_fresh", "serve_stale", "revalidate", "bypass"))


class TestParseCacheControl(unittest.TestCase):
    def test_none_and_empty_have_no_directives(self) -> None:
        self.assertEqual(parseCacheControl(None), NO_DIRECTIVES)
        self.assertEqual(parseCacheControl(""), NO_DIRECTIVES)
        self.assertEqual(parseCacheControl(" , ,"), NO_DIRECTIVES)

    def test_directive_names_are_case_insensitive(self) -> None:
        cc = parseCacheControl("Max-Age=60, S-MAXAGE=120, NO-STORE, Public, IMMUTABLE")
        self.assertEqual(cc.max_age, 60)
        self.assertEqual(cc.s_maxage, 120)
        self.assertTrue(cc.no_store)
        self.assertTrue(cc.public)
        self.assertTrue(cc.immutable)
        self.assertFalse(cc.private)

    def test_stale_while_revalidate_and_stale_if_error(self) -> None:
        cc = parseCacheControl("max-age=60, stale-while-revalidate=30, stale-if-error=300")
        self.assertEqual(cc.stale_while_revalidate, 30)
        self.assertEqual(cc.stale_if_error, 300)

    def test_request_directives(self) -> None:
        cc = parseCacheControl("max-age=0, min-fresh=10, only-if-cached, no-transform")
        self.assertEqual(cc.max_age, 0)
        self.assertEqual(cc.min_fresh, 10)
        self.assertTrue(cc.only_if_cached)
        self.assertTrue(cc.no_transform)

    def test_no_cache_and_private_with_field_lists(self) -> None:
        cc = parseCacheControl('no-cache="Set-Cookie, X-Token", private="Authorization"')
        self.assertTrue(cc.no_cache is False)
        self.assertEqual(cc.no_cache_fields, ("set-cookie", "x-token"))
        self.assertFalse(cc.private)
        self.assertEqual(cc.private_fields, ("authorization",))

    def test_plain_no_cache_and_private(self) -> None:
        cc = parseCacheControl("no-cache, private")
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.private)

    def test_unknown_directives_are_recorded(self) -> None:
        cc = parseCacheControl("max-age=5, x-custom, Foo=bar")
        self.assertEqual(cc.unknown, ("x-custom", "foo"))
        self.assertEqual(cc.malformed, ())

    def test_quoted_comma_does_not_split(self) -> None:
        cc = parseCacheControl('no-cache="a,b", max-age=7')
        self.assertEqual(cc.no_cache_fields, ("a", "b"))
        self.assertEqual(cc.max_age, 7)

    def test_negative_delta_is_malformed(self) -> None:
        cc = parseCacheControl("max-age=-1, s-maxage=-5")
        self.assertIsNone(cc.max_age)
        self.assertIsNone(cc.s_maxage)
        self.assertEqual(cc.malformed, ("max-age", "s-maxage"))

    def test_fractional_and_non_numeric_delta_is_malformed(self) -> None:
        cc = parseCacheControl("max-age=1.5, stale-while-revalidate=abc, min-fresh=")
        self.assertIsNone(cc.max_age)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertIsNone(cc.min_fresh)
        self.assertEqual(cc.malformed, ("max-age", "stale-while-revalidate", "min-fresh"))

    def test_delta_without_argument_is_malformed(self) -> None:
        cc = parseCacheControl("max-age, s-maxage=10")
        self.assertIsNone(cc.max_age)
        self.assertEqual(cc.s_maxage, 10)
        self.assertEqual(cc.malformed, ("max-age",))

    def test_huge_delta_is_clamped(self) -> None:
        cc = parseCacheControl("max-age=99999999999999999999")
        self.assertEqual(cc.max_age, mod.MAX_DELTA_SECONDS)

    def test_non_string_raises(self) -> None:
        with self.assertRaises(TypeError):
            parseCacheControl(60)  # type: ignore[arg-type]

    def test_record_is_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            parseCacheControl("no-store").no_store = False  # type: ignore[misc]


class TestParseAgeHeader(unittest.TestCase):
    def test_valid_values(self) -> None:
        self.assertEqual(parseAgeHeader("0"), 0)
        self.assertEqual(parseAgeHeader(" 42 "), 42)

    def test_malformed_values_return_none(self) -> None:
        for value in [None, "", "-1", "1.5", "abc", "1e3", "+5"]:
            with self.subTest(value=value):
                self.assertIsNone(parseAgeHeader(value))


class TestFreshnessLifetime(unittest.TestCase):
    def test_s_maxage_overrides_max_age_in_shared_cache(self) -> None:
        cc = parseCacheControl("max-age=60, s-maxage=120")
        self.assertEqual(freshnessLifetime(cc, shared=True), 120)

    def test_private_cache_ignores_s_maxage(self) -> None:
        cc = parseCacheControl("max-age=60, s-maxage=120")
        self.assertEqual(freshnessLifetime(cc, shared=False), 60)

    def test_s_maxage_alone_in_private_cache_gives_zero(self) -> None:
        self.assertEqual(freshnessLifetime(parseCacheControl("s-maxage=90"), shared=False), 0)

    def test_expires_used_only_without_max_age(self) -> None:
        self.assertEqual(freshnessLifetime(NO_DIRECTIVES, shared=True, expires_lifetime=300), 300)
        cc = parseCacheControl("max-age=10")
        self.assertEqual(freshnessLifetime(cc, shared=True, expires_lifetime=300), 10)

    def test_no_source_is_zero(self) -> None:
        self.assertEqual(freshnessLifetime(NO_DIRECTIVES, shared=True), 0)

    def test_zero_max_age_is_zero(self) -> None:
        self.assertEqual(freshnessLifetime(parseCacheControl("max-age=0"), shared=False), 0)

    def test_invalid_arguments_raise(self) -> None:
        with self.assertRaises(TypeError):
            freshnessLifetime({"max_age": 1}, shared=True)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            freshnessLifetime(NO_DIRECTIVES, shared=1)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            freshnessLifetime(NO_DIRECTIVES, shared=True, expires_lifetime=-1)


class TestCurrentAge(unittest.TestCase):
    def test_worked_example(self) -> None:
        # apparent = 102-100 = 2; corrected = 5 + (102-100) = 7; resident = 110-102 = 8
        age = currentAge(request_time=100, response_time=102, now=110, date_value=100, age_value=5)
        self.assertEqual(age, 15)

    def test_no_age_or_date_headers(self) -> None:
        self.assertEqual(currentAge(request_time=10, response_time=10, now=25), 15)

    def test_date_skew_gives_non_negative_apparent_age(self) -> None:
        # Date is later than response_time: apparent age clamps to 0, but the
        # response delay (5 - 0 = 5) still counts as corrected age.
        self.assertEqual(currentAge(request_time=0, response_time=5, now=5, date_value=50), 5)

    def test_invalid_ordering_raises(self) -> None:
        with self.assertRaises(ValueError):
            currentAge(request_time=10, response_time=5, now=20)
        with self.assertRaises(ValueError):
            currentAge(request_time=0, response_time=10, now=5)

    def test_negative_age_value_raises(self) -> None:
        with self.assertRaises(ValueError):
            currentAge(request_time=0, response_time=0, now=0, age_value=-1)

    def test_non_int_raises(self) -> None:
        with self.assertRaises(TypeError):
            currentAge(request_time=0.5, response_time=1, now=2)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            currentAge(request_time=True, response_time=1, now=2)  # type: ignore[arg-type]


class TestDecideCacheAction(unittest.TestCase):
    def decide(self, request: str, response: str, *, shared: bool = True, freshness: int = 60,
               age: int = 0, has_validator: bool = False) -> CacheDecision:
        return decideCacheAction(
            parseCacheControl(request),
            parseCacheControl(response),
            shared=shared,
            freshness=freshness,
            age=age,
            has_validator=has_validator,
        )

    def test_fresh_response_is_stored(self) -> None:
        decision = self.decide("", "max-age=60", age=30)
        self.assertEqual(decision, CacheDecision("store_fresh", "fresh"))

    def test_expired_without_validator_is_bypass(self) -> None:
        decision = self.decide("", "max-age=60", age=60)
        self.assertEqual(decision.action, "bypass")

    def test_expired_with_validator_is_revalidate(self) -> None:
        decision = self.decide("", "max-age=60", age=60, has_validator=True)
        self.assertEqual(decision.action, "revalidate")

    def test_no_store_takes_precedence_over_fresh(self) -> None:
        self.assertEqual(self.decide("", "max-age=60, no-store", age=1, has_validator=True).action, "bypass")
        self.assertEqual(self.decide("no-store", "max-age=60", age=1, has_validator=True).action, "bypass")

    def test_no_store_precedence_over_no_cache(self) -> None:
        self.assertEqual(self.decide("", "no-cache, no-store").action, "bypass")

    def test_private_response_in_shared_cache_is_bypassed(self) -> None:
        self.assertEqual(self.decide("", "max-age=60, private", shared=True).action, "bypass")

    def test_private_response_in_private_cache_is_stored(self) -> None:
        self.assertEqual(self.decide("", "max-age=60, private", shared=False).action, "store_fresh")

    def test_no_cache_forces_revalidation(self) -> None:
        self.assertEqual(self.decide("", "max-age=60, no-cache").action, "revalidate")
        self.assertEqual(self.decide("no-cache", "max-age=60").action, "revalidate")

    def test_s_maxage_sets_freshness_for_shared_cache(self) -> None:
        cc_request, cc_response = CacheControl(), parseCacheControl("s-maxage=120, max-age=10")
        freshness = freshnessLifetime(cc_response, shared=True)
        decision = decideCacheAction(cc_request, cc_response, shared=True, freshness=freshness, age=100)
        self.assertEqual(decision.action, "store_fresh")
        private_freshness = freshnessLifetime(cc_response, shared=False)
        decision = decideCacheAction(cc_request, cc_response, shared=False, freshness=private_freshness, age=100)
        self.assertEqual(decision.action, "bypass")

    def test_stale_while_revalidate_serves_stale_within_window(self) -> None:
        self.assertEqual(self.decide("", "max-age=60, stale-while-revalidate=30", age=70).action, "serve_stale")
        self.assertEqual(self.decide("", "max-age=60, stale-while-revalidate=30", age=90).action, "serve_stale")

    def test_stale_while_revalidate_window_exceeded_revalidates(self) -> None:
        decision = self.decide("", "max-age=60, stale-while-revalidate=30", age=91, has_validator=True)
        self.assertEqual(decision.action, "revalidate")

    def test_must_revalidate_disables_stale_while_revalidate(self) -> None:
        decision = self.decide("", "max-age=60, stale-while-revalidate=30, must-revalidate", age=70, has_validator=True)
        self.assertEqual(decision.action, "revalidate")

    def test_request_min_fresh(self) -> None:
        # remaining freshness = 60 - 45 = 15 < 20
        self.assertEqual(self.decide("min-fresh=20", "max-age=60", age=45, has_validator=True).action, "revalidate")
        # remaining freshness = 60 - 40 = 20 >= 20
        self.assertEqual(self.decide("min-fresh=20", "max-age=60", age=40).action, "store_fresh")

    def test_request_max_age_exceeded(self) -> None:
        decision = self.decide("max-age=20", "max-age=60", age=30, has_validator=True)
        self.assertEqual(decision.action, "revalidate")
        self.assertEqual(decision.reason, "request max-age exceeded")

    def test_invalid_inputs_raise(self) -> None:
        with self.assertRaises(TypeError):
            decideCacheAction(None, NO_DIRECTIVES, shared=True, freshness=0, age=0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            decideCacheAction(NO_DIRECTIVES, NO_DIRECTIVES, shared=True, freshness=0.0, age=0)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            decideCacheAction(NO_DIRECTIVES, NO_DIRECTIVES, shared=True, freshness=0, age=-1)


class TestMalformedHeadersEndToEnd(unittest.TestCase):
    def test_negative_max_age_does_not_crash_and_is_not_fresh(self) -> None:
        response = parseCacheControl("max-age=-10")
        lifetime = freshnessLifetime(response, shared=True)
        decision = decideCacheAction(NO_DIRECTIVES, response, shared=True, freshness=lifetime, age=0)
        self.assertEqual(decision, CacheDecision("bypass", "stale without validator"))

    def test_non_integer_age_header_is_ignored(self) -> None:
        age = currentAge(request_time=0, response_time=0, now=10, age_value=parseAgeHeader("1.5"))
        self.assertEqual(age, 10)


if __name__ == "__main__":
    unittest.main()
