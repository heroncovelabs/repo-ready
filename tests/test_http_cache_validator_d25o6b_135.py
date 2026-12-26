import unittest

from repo_ready.http_cache_validator_d25o6b_135 import (
    ACTIONS,
    MAX_DELTA_SECONDS,
    CacheControl,
    current_age,
    decide_cache_action,
    freshness_lifetime,
    parse_cache_control,
)


class ParseCacheControlTest(unittest.TestCase):
    def test_parses_all_directives_case_insensitively(self) -> None:
        cc = parse_cache_control(
            "PUBLIC, Max-Age=60, S-MAXAGE=120, No-Cache, NO-STORE, "
            "Stale-While-Revalidate=30, Immutable, Private"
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

    def test_empty_and_missing_headers(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(""), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_quoted_arguments(self) -> None:
        cc = parse_cache_control('private="Set-Cookie, X-Id", max-age="15"')
        self.assertTrue(cc.private)
        self.assertEqual(cc.max_age, 15)
        self.assertEqual(cc.malformed, ())

    def test_first_occurrence_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=10, max-age=99").max_age, 10)

    def test_unknown_directives_ignored(self) -> None:
        self.assertEqual(
            parse_cache_control("must-understand, x-ext=1"), CacheControl()
        )

    def test_large_values_clamped(self) -> None:
        cc = parse_cache_control("max-age=99999999999999999999")
        self.assertEqual(cc.max_age, MAX_DELTA_SECONDS)


class MalformedHeaderTest(unittest.TestCase):
    def test_negative_and_non_integer_values_rejected(self) -> None:
        for header in (
            "max-age=-1",
            "max-age=1.5",
            "max-age=abc",
            "max-age=",
            "max-age",
            "max-age=1 2",
            'max-age="-5"',
        ):
            with self.subTest(header=header):
                cc = parse_cache_control(header)
                self.assertIsNone(cc.max_age)
                self.assertEqual(cc.malformed, ("max-age",))

    def test_malformed_directives_listed_in_order(self) -> None:
        cc = parse_cache_control(
            "s-maxage=x, stale-while-revalidate=-3, max-age=5, no-store"
        )
        self.assertEqual(cc.malformed, ("s-maxage", "stale-while-revalidate"))
        self.assertEqual(cc.max_age, 5)
        self.assertTrue(cc.no_store)

    def test_garbage_does_not_crash(self) -> None:
        for header in ('"unterminated, max-age=5', "==,=,", "\x00;max-age=\t"):
            with self.subTest(header=header):
                self.assertIsInstance(parse_cache_control(header), CacheControl)

    def test_malformed_max_age_makes_response_stale(self) -> None:
        decision = decide_cache_action(None, "max-age=-10", age=0, shared=False)
        self.assertEqual(decision.freshness_lifetime, 0)
        self.assertEqual(decision.action, "revalidate")

    def test_malformed_s_maxage_stale_in_shared_cache_only(self) -> None:
        response = "max-age=60, s-maxage=1e3"
        self.assertEqual(
            decide_cache_action(None, response, age=5, shared=True).action,
            "revalidate",
        )
        self.assertEqual(
            decide_cache_action(None, response, age=5, shared=False).action,
            "store_fresh",
        )

    def test_malformed_stale_while_revalidate_ignored(self) -> None:
        decision = decide_cache_action(
            None, "max-age=10, stale-while-revalidate=oops", age=12, shared=False
        )
        self.assertEqual(decision.action, "revalidate")

    def test_malformed_request_max_age_ignored(self) -> None:
        decision = decide_cache_action(
            "max-age=-1", "max-age=60", age=5, shared=False
        )
        self.assertEqual(decision.action, "store_fresh")


class FreshnessLifetimeTest(unittest.TestCase):
    def test_s_maxage_overrides_max_age_in_shared_cache(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(cc, shared=True), 600)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_s_maxage_override_can_shorten_lifetime(self) -> None:
        response = "max-age=600, s-maxage=0"
        self.assertEqual(
            decide_cache_action(None, response, age=5, shared=True).action,
            "revalidate",
        )
        self.assertEqual(
            decide_cache_action(None, response, age=5, shared=False).action,
            "store_fresh",
        )

    def test_no_directives_means_zero_lifetime(self) -> None:
        self.assertEqual(freshness_lifetime(CacheControl(), shared=True), 0)


class CurrentAgeTest(unittest.TestCase):
    def test_resident_time_only(self) -> None:
        self.assertEqual(current_age(now=1030, response_time=1000), 30)

    def test_rfc_calculation(self) -> None:
        # apparent_age = 1000 - 990 = 10; corrected_age_value = 5 + 2 = 7.
        age = current_age(
            now=1020,
            response_time=1000,
            request_time=998,
            date=990,
            age_header="5",
        )
        self.assertEqual(age, 30)

    def test_age_header_dominates_when_larger(self) -> None:
        age = current_age(now=1000, response_time=1000, age_header="100")
        self.assertEqual(age, 100)

    def test_malformed_age_header_ignored(self) -> None:
        for header in ("-5", "abc", "1.5", ""):
            with self.subTest(header=header):
                self.assertEqual(
                    current_age(now=1010, response_time=1000, age_header=header),
                    10,
                )

    def test_clock_skew_never_negative(self) -> None:
        self.assertEqual(current_age(now=900, response_time=1000, date=2000), 0)


class DecideCacheActionTest(unittest.TestCase):
    def test_fresh_response(self) -> None:
        decision = decide_cache_action(None, "max-age=60", age=59, shared=True)
        self.assertEqual(decision.action, "store_fresh")
        self.assertEqual(decision.freshness_lifetime, 60)
        self.assertEqual(decision.age, 59)

    def test_stale_at_lifetime_boundary(self) -> None:
        decision = decide_cache_action(None, "max-age=60", age=60, shared=True)
        self.assertEqual(decision.action, "revalidate")

    def test_response_no_store_takes_precedence(self) -> None:
        response = (
            "no-store, no-cache, public, max-age=600, s-maxage=600, "
            "stale-while-revalidate=600, immutable"
        )
        for shared in (True, False):
            with self.subTest(shared=shared):
                decision = decide_cache_action(None, response, age=0, shared=shared)
                self.assertEqual(decision.action, "bypass")
                self.assertEqual(decision.reason, "no-store")

    def test_request_no_store_takes_precedence(self) -> None:
        decision = decide_cache_action(
            "no-store, no-cache", "max-age=600", age=0, shared=False
        )
        self.assertEqual(decision.action, "bypass")

    def test_private_response_bypasses_shared_cache_only(self) -> None:
        response = "private, max-age=60"
        self.assertEqual(
            decide_cache_action(None, response, age=0, shared=True).action, "bypass"
        )
        self.assertEqual(
            decide_cache_action(None, response, age=0, shared=False).action,
            "store_fresh",
        )

    def test_no_cache_forces_revalidation(self) -> None:
        self.assertEqual(
            decide_cache_action(None, "no-cache, max-age=60", age=0, shared=False)
            .action,
            "revalidate",
        )
        self.assertEqual(
            decide_cache_action("No-Cache", "max-age=60", age=0, shared=False)
            .action,
            "revalidate",
        )

    def test_request_max_age(self) -> None:
        self.assertEqual(
            decide_cache_action("max-age=0", "max-age=60", age=1, shared=False)
            .action,
            "revalidate",
        )
        self.assertEqual(
            decide_cache_action("max-age=10", "max-age=60", age=10, shared=False)
            .action,
            "store_fresh",
        )

    def test_stale_while_revalidate_window(self) -> None:
        response = "max-age=60, stale-while-revalidate=30"
        expected = {59: "store_fresh", 60: "serve_stale", 90: "serve_stale",
                    91: "revalidate"}
        for age, action in expected.items():
            with self.subTest(age=age):
                self.assertEqual(
                    decide_cache_action(None, response, age=age, shared=False)
                    .action,
                    action,
                )

    def test_stale_while_revalidate_uses_s_maxage_in_shared_cache(self) -> None:
        response = "max-age=10, s-maxage=100, stale-while-revalidate=20"
        self.assertEqual(
            decide_cache_action(None, response, age=110, shared=True).action,
            "serve_stale",
        )
        self.assertEqual(
            decide_cache_action(None, response, age=110, shared=False).action,
            "revalidate",
        )

    def test_immutable_fresh_response(self) -> None:
        decision = decide_cache_action(
            None, "max-age=31536000, immutable", age=100, shared=True
        )
        self.assertEqual(decision.action, "store_fresh")
        self.assertEqual(decision.reason, "fresh (immutable)")

    def test_accepts_parsed_cache_control(self) -> None:
        decision = decide_cache_action(
            CacheControl(), CacheControl(max_age=5), age=1, shared=True
        )
        self.assertEqual(decision.action, "store_fresh")

    def test_decisions_are_deterministic_and_known(self) -> None:
        args = ("max-stale", "max-age=5, stale-while-revalidate=5")
        first = decide_cache_action(*args, age=7, shared=True)
        self.assertEqual(first, decide_cache_action(*args, age=7, shared=True))
        self.assertIn(first.action, ACTIONS)


if __name__ == "__main__":
    unittest.main()
