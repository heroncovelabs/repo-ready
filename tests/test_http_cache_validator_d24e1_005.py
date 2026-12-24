import unittest

from repo_ready.http_cache_validator_d24e1_005 import (
    BYPASS,
    REVALIDATE,
    SERVE_STALE,
    STORE_FRESH,
    CacheControl,
    compute_current_age,
    decide_cache_action,
    freshness_lifetime,
    parse_cache_control,
    parse_delta_seconds,
)


class ParseCacheControlTest(unittest.TestCase):
    def test_parses_all_directives_case_insensitively(self) -> None:
        cc = parse_cache_control(
            "MAX-AGE=60, S-MaxAge=120, No-Cache, NO-STORE, "
            "Stale-While-Revalidate=30, Immutable, Private, PUBLIC"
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

    def test_empty_or_missing_header(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_quoted_arguments_and_commas_inside_quotes(self) -> None:
        cc = parse_cache_control('max-age="300", private="set-cookie, x-id", public')
        self.assertEqual(cc.max_age, 300)
        self.assertTrue(cc.private)
        self.assertTrue(cc.public)

    def test_first_occurrence_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=10, max-age=99").max_age, 10)

    def test_unknown_directives_ignored(self) -> None:
        cc = parse_cache_control("community=UCI, max-age=5")
        self.assertEqual(cc, CacheControl(max_age=5))

    def test_huge_delta_seconds_capped(self) -> None:
        self.assertEqual(parse_cache_control("max-age=99999999999").max_age, 2**31)


class MalformedDirectiveTest(unittest.TestCase):
    def test_rejects_negative_and_non_integer_values(self) -> None:
        for value in ("-5", "1.5", "soon", "", " ", "+3", "١٢"):
            with self.subTest(value=value):
                self.assertIsNone(parse_delta_seconds(value))

    def test_malformed_directives_recorded_not_raised(self) -> None:
        cc = parse_cache_control("max-age=-1, s-maxage=abc, stale-while-revalidate, no-cache")
        self.assertIsNone(cc.max_age)
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertTrue(cc.no_cache)
        self.assertEqual(cc.malformed, ("max-age", "s-maxage", "stale-while-revalidate"))

    def test_malformed_max_age_is_treated_as_stale(self) -> None:
        cc = parse_cache_control("max-age=1.5")
        self.assertEqual(freshness_lifetime(cc, shared=False, date=0, expires=600), 0)
        decision = decide_cache_action("max-age=1.5", shared=False, current_age=0)
        self.assertEqual(decision.action, REVALIDATE)

    def test_malformed_s_maxage_is_stale_for_shared_cache_only(self) -> None:
        cc = parse_cache_control("s-maxage=-10, max-age=60")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_malformed_stale_while_revalidate_gives_no_stale_window(self) -> None:
        decision = decide_cache_action(
            "max-age=10, stale-while-revalidate=x", shared=False, current_age=15
        )
        self.assertEqual(decision.action, REVALIDATE)

    def test_malformed_age_header_ignored(self) -> None:
        age = compute_current_age(
            request_time=100, response_time=100, now=110, age_header="-30"
        )
        self.assertEqual(age, 10)


class FreshnessLifetimeTest(unittest.TestCase):
    def test_s_maxage_overrides_max_age_in_shared_cache(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(cc, shared=True), 600)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_max_age_overrides_expires(self) -> None:
        cc = parse_cache_control("max-age=60")
        self.assertEqual(freshness_lifetime(cc, shared=False, date=0, expires=600), 60)

    def test_expires_minus_date_fallback(self) -> None:
        cc = CacheControl()
        self.assertEqual(freshness_lifetime(cc, shared=False, date=1000, expires=1300), 300)
        self.assertEqual(freshness_lifetime(cc, shared=False, date=1000, expires=900), 0)
        self.assertEqual(freshness_lifetime(cc, shared=False), 0)


class CurrentAgeTest(unittest.TestCase):
    def test_age_header_and_response_delay(self) -> None:
        age = compute_current_age(
            request_time=100, response_time=102, now=150, date=101, age_header="20"
        )
        # corrected initial age = max(1, 20 + 2) = 22; resident time = 48.
        self.assertEqual(age, 70)

    def test_apparent_age_from_date(self) -> None:
        age = compute_current_age(request_time=100, response_time=100, now=100, date=40)
        self.assertEqual(age, 60)

    def test_list_valued_age_uses_first_member(self) -> None:
        age = compute_current_age(
            request_time=0, response_time=0, now=0, age_header="5, 900"
        )
        self.assertEqual(age, 5)


class DecideCacheActionTest(unittest.TestCase):
    def test_fresh_response_served(self) -> None:
        decision = decide_cache_action("max-age=60", shared=False, current_age=30)
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertEqual(decision.freshness_lifetime, 60)
        self.assertEqual(decision.current_age, 30)

    def test_stale_response_revalidated(self) -> None:
        decision = decide_cache_action("max-age=60", shared=False, current_age=60)
        self.assertEqual(decision.action, REVALIDATE)

    def test_s_maxage_override_changes_shared_decision(self) -> None:
        header = "max-age=60, s-maxage=600"
        self.assertEqual(
            decide_cache_action(header, shared=True, current_age=120).action, STORE_FRESH
        )
        self.assertEqual(
            decide_cache_action(header, shared=False, current_age=120).action, REVALIDATE
        )

    def test_no_store_takes_precedence(self) -> None:
        for response, request in (
            ("no-store, max-age=600, immutable, public", None),
            ("max-age=600, NO-CACHE, No-Store", None),
            ("max-age=600, stale-while-revalidate=60", "no-store"),
        ):
            with self.subTest(response=response, request=request):
                for shared in (True, False):
                    decision = decide_cache_action(
                        response, request, shared=shared, current_age=0
                    )
                    self.assertEqual(decision.action, BYPASS)

    def test_private_bypasses_shared_cache_only(self) -> None:
        header = "private, max-age=60"
        self.assertEqual(decide_cache_action(header, shared=True, current_age=0).action, BYPASS)
        self.assertEqual(
            decide_cache_action(header, shared=False, current_age=0).action, STORE_FRESH
        )

    def test_response_no_cache_requires_revalidation(self) -> None:
        decision = decide_cache_action("no-cache, max-age=600", shared=False, current_age=0)
        self.assertEqual(decision.action, REVALIDATE)

    def test_stale_while_revalidate_window(self) -> None:
        header = "max-age=60, stale-while-revalidate=30"
        actions = [
            decide_cache_action(header, shared=False, current_age=age).action
            for age in (59, 60, 89, 90)
        ]
        self.assertEqual(actions, [STORE_FRESH, SERVE_STALE, SERVE_STALE, REVALIDATE])

    def test_s_maxage_disables_stale_serving_in_shared_cache(self) -> None:
        header = "s-maxage=60, stale-while-revalidate=30"
        self.assertEqual(
            decide_cache_action(header, shared=True, current_age=70).action, REVALIDATE
        )

    def test_request_no_cache_and_max_age(self) -> None:
        self.assertEqual(
            decide_cache_action("max-age=600", "no-cache", shared=False, current_age=10).action,
            REVALIDATE,
        )
        self.assertEqual(
            decide_cache_action("max-age=600", "max-age=5", shared=False, current_age=10).action,
            REVALIDATE,
        )
        self.assertEqual(
            decide_cache_action("max-age=600", "max-age=-5", shared=False, current_age=10).action,
            STORE_FRESH,
        )

    def test_immutable_fresh_response_ignores_request_no_cache(self) -> None:
        header = "max-age=600, immutable"
        self.assertEqual(
            decide_cache_action(header, "no-cache", shared=False, current_age=10).action,
            STORE_FRESH,
        )
        self.assertEqual(
            decide_cache_action(header, "no-cache", shared=False, current_age=600).action,
            REVALIDATE,
        )

    def test_decisions_are_deterministic(self) -> None:
        args = ("max-age=60, stale-while-revalidate=30", "max-age=100")
        first = decide_cache_action(*args, shared=True, current_age=75)
        second = decide_cache_action(*args, shared=True, current_age=75)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
