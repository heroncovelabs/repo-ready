import unittest

from repo_ready import http_cache_validator_d25o4_199 as hcv
from repo_ready.http_cache_validator_d25o4_199 import (
    ACTIONS,
    CacheControl,
    CacheDecision,
    decide,
    freshness_lifetime,
    parse_cache_control,
)


class TestModuleSurface(unittest.TestCase):
    def test_exports(self) -> None:
        for name in hcv.__all__:
            self.assertTrue(hasattr(hcv, name), name)

    def test_actions(self) -> None:
        self.assertEqual(ACTIONS, ("store_fresh", "revalidate", "serve_stale", "bypass"))


class TestParsing(unittest.TestCase):
    def test_empty_and_none(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(""), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_non_string_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_cache_control(123)  # type: ignore[arg-type]

    def test_case_insensitive_delta_and_booleans(self) -> None:
        cc = parse_cache_control("Max-Age=60, S-MAXAGE=120, NO-CACHE, No-Store")
        self.assertEqual(cc.max_age, 60)
        self.assertEqual(cc.s_maxage, 120)
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.no_store)
        self.assertEqual(cc.malformed, ())

    def test_stale_while_revalidate_immutable_public(self) -> None:
        cc = parse_cache_control("public, immutable, max-age=31536000, stale-while-revalidate=30")
        self.assertTrue(cc.public)
        self.assertTrue(cc.immutable)
        self.assertFalse(cc.private)
        self.assertEqual(cc.max_age, 31536000)
        self.assertEqual(cc.stale_while_revalidate, 30)

    def test_private_field_list_keeps_commas_inside_quotes(self) -> None:
        cc = parse_cache_control('private="Set-Cookie, X-Foo", max-age=5')
        self.assertTrue(cc.private)
        self.assertEqual(cc.private_fields, ("set-cookie", "x-foo"))
        self.assertEqual(cc.max_age, 5)
        self.assertEqual(cc.malformed, ())

    def test_no_cache_field_list(self) -> None:
        cc = parse_cache_control('no-cache="Authorization"')
        self.assertTrue(cc.no_cache)
        self.assertEqual(cc.no_cache_fields, ("authorization",))

    def test_unknown_directives_ignored(self) -> None:
        cc = parse_cache_control("x-custom=1, max-age=3, weird")
        self.assertEqual(cc.max_age, 3)
        self.assertEqual(cc.malformed, ())

    def test_zero_is_valid_delta(self) -> None:
        self.assertEqual(parse_cache_control("max-age=0").max_age, 0)

    def test_negative_age_is_malformed_not_raised(self) -> None:
        cc = parse_cache_control("max-age=-1, s-maxage=60")
        self.assertIsNone(cc.max_age)
        self.assertEqual(cc.s_maxage, 60)
        self.assertEqual(cc.malformed, ("max-age=-1",))

    def test_non_integer_delta_is_malformed(self) -> None:
        for header in ["max-age=1.5", "max-age=abc", "max-age=", "max-age", "max-age=+5", 'max-age="60"', "max-age=\u0661"]:
            with self.subTest(header=header):
                cc = parse_cache_control(header)
                self.assertIsNone(cc.max_age)
                self.assertEqual(cc.malformed, (header,))

    def test_conflicting_duplicate_delta_discarded(self) -> None:
        cc = parse_cache_control("max-age=10, max-age=20")
        self.assertIsNone(cc.max_age)
        self.assertEqual(cc.malformed, ("max-age=20",))

    def test_equal_duplicate_delta_accepted(self) -> None:
        cc = parse_cache_control("max-age=10, max-age=10")
        self.assertEqual(cc.max_age, 10)
        self.assertEqual(cc.malformed, ())

    def test_boolean_with_value_is_malformed(self) -> None:
        cc = parse_cache_control("no-store=1, max-age=5")
        self.assertFalse(cc.no_store)
        self.assertEqual(cc.malformed, ("no-store=1",))


class TestFreshnessLifetime(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=120")
        self.assertEqual(freshness_lifetime(cc, shared=True), 120)

    def test_private_cache_ignores_s_maxage(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=120")
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_no_directive_gives_zero(self) -> None:
        self.assertEqual(freshness_lifetime(parse_cache_control("public")), 0)
        self.assertEqual(freshness_lifetime(parse_cache_control("max-age=bad")), 0)


class TestDecide(unittest.TestCase):
    def test_fresh_response_is_stored(self) -> None:
        decision = decide(parse_cache_control("max-age=60"), age=10)
        self.assertEqual(
            decision,
            CacheDecision("store_fresh", True, 60, 10, "fresh"),
        )

    def test_age_equal_to_lifetime_is_stale(self) -> None:
        decision = decide(parse_cache_control("max-age=60"), age=60)
        self.assertEqual(decision, CacheDecision("revalidate", False, 60, 60, "stale"))

    def test_s_maxage_override_in_shared_cache(self) -> None:
        response = parse_cache_control("max-age=60, s-maxage=120")
        shared = decide(response, age=90, shared=True)
        self.assertEqual(shared.action, "store_fresh")
        self.assertEqual(shared.freshness_lifetime, 120)
        private = decide(response, age=90, shared=False)
        self.assertEqual(private.action, "revalidate")
        self.assertEqual(private.freshness_lifetime, 60)

    def test_no_store_takes_precedence_over_freshness(self) -> None:
        decision = decide(parse_cache_control("no-store, max-age=600"), age=0)
        self.assertEqual(decision.action, "bypass")
        self.assertFalse(decision.fresh)
        self.assertEqual(decision.reason, "no-store")

    def test_request_no_store_bypasses_fresh_response(self) -> None:
        decision = decide(parse_cache_control("max-age=600"), request=parse_cache_control("no-store"), age=0)
        self.assertEqual(decision.action, "bypass")

    def test_stale_while_revalidate_serves_stale_within_window(self) -> None:
        response = parse_cache_control("max-age=60, stale-while-revalidate=30")
        inside = decide(response, age=70)
        self.assertEqual(inside, CacheDecision("serve_stale", False, 60, 70, "stale-while-revalidate"))
        boundary = decide(response, age=90)
        self.assertEqual(boundary.action, "serve_stale")

    def test_stale_while_revalidate_window_expired(self) -> None:
        response = parse_cache_control("max-age=60, stale-while-revalidate=30")
        decision = decide(response, age=91)
        self.assertEqual(decision, CacheDecision("revalidate", False, 60, 91, "stale"))

    def test_must_revalidate_disables_stale_while_revalidate(self) -> None:
        response = parse_cache_control("max-age=60, stale-while-revalidate=30, must-revalidate")
        self.assertEqual(decide(response, age=70).action, "revalidate")

    def test_no_cache_response_requires_revalidation(self) -> None:
        decision = decide(parse_cache_control("no-cache, max-age=60"), age=0)
        self.assertEqual(decision.action, "revalidate")
        self.assertEqual(decision.reason, "no-cache")

    def test_no_cache_request_requires_revalidation(self) -> None:
        decision = decide(parse_cache_control("max-age=60"), request=parse_cache_control("no-cache"), age=0)
        self.assertEqual(decision.action, "revalidate")

    def test_private_response_bypassed_by_shared_cache_only(self) -> None:
        response = parse_cache_control("private, max-age=60")
        self.assertEqual(decide(response, age=0, shared=True).action, "bypass")
        self.assertEqual(decide(response, age=0, shared=False).action, "store_fresh")

    def test_response_and_request_time_adjust_current_age(self) -> None:
        decision = decide(
            parse_cache_control("max-age=60"), age=5, response_time=100, request_time=90
        )
        self.assertEqual(decision.current_age, 15)
        self.assertEqual(decision.action, "store_fresh")

    def test_response_before_request_adds_no_residence_time(self) -> None:
        decision = decide(parse_cache_control("max-age=60"), age=5, response_time=10, request_time=90)
        self.assertEqual(decision.current_age, 5)

    def test_no_directive_is_stale_immediately(self) -> None:
        decision = decide(parse_cache_control("public"))
        self.assertEqual(decision, CacheDecision("revalidate", False, 0, 0, "stale"))

    def test_malformed_max_age_is_stale(self) -> None:
        decision = decide(parse_cache_control("max-age=-5"), age=0)
        self.assertEqual(decision.action, "revalidate")
        self.assertEqual(decision.freshness_lifetime, 0)

    def test_invalid_timing_inputs_raise(self) -> None:
        response = parse_cache_control("max-age=60")
        for kwargs in [{"age": -1}, {"response_time": -1}, {"request_time": -2}]:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    decide(response, **kwargs)
        for kwargs in [{"age": "1"}, {"age": True}, {"response_time": 1.5}]:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(TypeError):
                    decide(response, **kwargs)


if __name__ == "__main__":
    unittest.main()
