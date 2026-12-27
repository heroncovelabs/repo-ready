import unittest

from repo_ready.http_cache_validator_d27o10c_185 import (
    BYPASS,
    REVALIDATE,
    SERVE_STALE,
    STORE_FRESH,
    CacheControl,
    CacheDecision,
    current_age,
    evaluate_cache,
    freshness_lifetime,
    parse_cache_control,
)


def _evaluate(request: str | None, response: str | None, *, shared: bool = False, age: int = 0, **kwargs):
    """Evaluate a response received instantly at t=1000 and held for ``age`` seconds."""
    return evaluate_cache(
        request,
        response,
        shared=shared,
        request_time=1000,
        response_time=1000,
        now=1000 + age,
        date=1000,
        **kwargs,
    )


class ParseCacheControlTest(unittest.TestCase):
    def test_parses_all_directives(self) -> None:
        cc = parse_cache_control(
            "max-age=60, s-maxage=120, no-cache, no-store, "
            "stale-while-revalidate=30, immutable, private, public"
        )
        self.assertEqual(
            cc,
            CacheControl(
                max_age=60,
                s_maxage=120,
                stale_while_revalidate=30,
                no_cache=True,
                no_store=True,
                immutable=True,
                private=True,
                public=True,
            ),
        )

    def test_directive_names_are_case_insensitive(self) -> None:
        cc = parse_cache_control("MAX-AGE=5, S-MaxAge=9, No-Store, PUBLIC")
        self.assertEqual((cc.max_age, cc.s_maxage, cc.no_store, cc.public), (5, 9, True, True))

    def test_empty_or_missing_header(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_quoted_arguments(self) -> None:
        cc = parse_cache_control('max-age="30", private="Set-Cookie, X-Id", no-cache="X-Foo"')
        self.assertEqual(cc.max_age, 30)
        self.assertTrue(cc.private)
        self.assertTrue(cc.no_cache)
        self.assertEqual(cc.invalid, ())

    def test_first_occurrence_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=10, max-age=99").max_age, 10)

    def test_unknown_directives_are_ignored(self) -> None:
        self.assertEqual(parse_cache_control("x-custom=1, must-understand"), CacheControl())

    def test_large_values_are_clamped(self) -> None:
        self.assertEqual(parse_cache_control("max-age=99999999999999").max_age, 2**31)


class MalformedHeaderTest(unittest.TestCase):
    def test_negative_and_non_integer_values_are_rejected(self) -> None:
        cc = parse_cache_control("max-age=-5, s-maxage=1.5, stale-while-revalidate=abc")
        self.assertIsNone(cc.max_age)
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertEqual(cc.invalid, ("max-age", "s-maxage", "stale-while-revalidate"))

    def test_missing_argument_is_rejected(self) -> None:
        self.assertEqual(parse_cache_control("max-age, s-maxage=").invalid, ("max-age", "s-maxage"))

    def test_garbage_does_not_crash(self) -> None:
        cc = parse_cache_control('=, "unterminated, max-age==3,,;')
        self.assertIsNone(cc.max_age)

    def test_malformed_max_age_is_stale(self) -> None:
        decision = _evaluate(None, "max-age=-1", expires=5000)
        self.assertEqual(decision.freshness_lifetime, 0)
        self.assertEqual(decision.action, REVALIDATE)

    def test_malformed_s_maxage_is_stale_in_shared_cache(self) -> None:
        self.assertEqual(_evaluate(None, "s-maxage=x, max-age=60", shared=True).action, REVALIDATE)
        self.assertEqual(_evaluate(None, "s-maxage=x, max-age=60").action, STORE_FRESH)

    def test_malformed_age_header_is_ignored(self) -> None:
        self.assertEqual(current_age(request_time=0, response_time=0, now=10, age="-3"), 10)
        self.assertEqual(current_age(request_time=0, response_time=0, now=10, age="1e3"), 10)


class FreshnessLifetimeTest(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared_caches(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=300")
        self.assertEqual(freshness_lifetime(cc, shared=True), 300)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_s_maxage_override_changes_action(self) -> None:
        self.assertEqual(_evaluate(None, "max-age=60, s-maxage=300", shared=True, age=120).action, STORE_FRESH)
        self.assertEqual(_evaluate(None, "max-age=60, s-maxage=300", age=120).action, REVALIDATE)

    def test_expires_fallback(self) -> None:
        self.assertEqual(freshness_lifetime(CacheControl(), shared=False, date=100, expires=160), 60)
        self.assertEqual(freshness_lifetime(CacheControl(), shared=False, date=160, expires=100), 0)

    def test_no_information_means_zero(self) -> None:
        self.assertEqual(freshness_lifetime(CacheControl(), shared=True), 0)


class CurrentAgeTest(unittest.TestCase):
    def test_combines_age_header_delay_and_resident_time(self) -> None:
        # corrected_initial_age = max(apparent 5, age 20 + delay 2) = 22; resident 30
        age = current_age(request_time=98, response_time=100, now=130, date=95, age="20")
        self.assertEqual(age, 52)

    def test_clock_skew_never_makes_age_negative(self) -> None:
        self.assertEqual(current_age(request_time=100, response_time=100, now=100, date=200), 0)


class DecisionTest(unittest.TestCase):
    def test_fresh_response_is_stored(self) -> None:
        self.assertEqual(
            _evaluate(None, "max-age=60", age=10),
            CacheDecision(STORE_FRESH, 60, 10, "response is fresh"),
        )

    def test_no_store_takes_precedence(self) -> None:
        response = "no-store, max-age=600, stale-while-revalidate=60, immutable, public"
        self.assertEqual(_evaluate(None, response).action, BYPASS)
        self.assertEqual(_evaluate(None, response, shared=True).action, BYPASS)
        self.assertEqual(_evaluate("NO-STORE", "max-age=600").action, BYPASS)

    def test_private_bypasses_shared_cache_only(self) -> None:
        self.assertEqual(_evaluate(None, "private, max-age=60", shared=True).action, BYPASS)
        self.assertEqual(_evaluate(None, "private, max-age=60").action, STORE_FRESH)

    def test_authorized_request_needs_public_in_shared_cache(self) -> None:
        self.assertEqual(_evaluate(None, "max-age=60", shared=True, authorized=True).action, BYPASS)
        self.assertEqual(_evaluate(None, "public, max-age=60", shared=True, authorized=True).action, STORE_FRESH)
        self.assertEqual(_evaluate(None, "max-age=60", authorized=True).action, STORE_FRESH)

    def test_response_no_cache_revalidates(self) -> None:
        self.assertEqual(_evaluate(None, "no-cache, max-age=60").action, REVALIDATE)

    def test_request_directives_force_revalidation(self) -> None:
        self.assertEqual(_evaluate("no-cache", "max-age=60").action, REVALIDATE)
        self.assertEqual(_evaluate("max-age=5", "max-age=60", age=10).action, REVALIDATE)

    def test_immutable_ignores_request_revalidation_while_fresh(self) -> None:
        self.assertEqual(_evaluate("no-cache", "max-age=60, immutable").action, STORE_FRESH)
        self.assertEqual(_evaluate("no-cache", "max-age=60, immutable", age=60).action, REVALIDATE)

    def test_stale_while_revalidate_window(self) -> None:
        response = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(_evaluate(None, response, age=59).action, STORE_FRESH)
        self.assertEqual(_evaluate(None, response, age=60).action, SERVE_STALE)
        self.assertEqual(_evaluate(None, response, age=89).action, SERVE_STALE)
        self.assertEqual(_evaluate(None, response, age=90).action, REVALIDATE)

    def test_request_no_cache_overrides_stale_while_revalidate(self) -> None:
        self.assertEqual(_evaluate("no-cache", "max-age=60, stale-while-revalidate=30", age=70).action, REVALIDATE)

    def test_decisions_are_deterministic(self) -> None:
        args = ("max-age=1", "s-maxage=10, stale-while-revalidate=5")
        self.assertEqual(_evaluate(*args, shared=True, age=12), _evaluate(*args, shared=True, age=12))


if __name__ == "__main__":
    unittest.main()
