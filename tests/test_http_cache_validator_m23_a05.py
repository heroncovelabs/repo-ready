import unittest

from repo_ready.http_cache_validator_m23_a05 import (
    BYPASS,
    MAX_DELTA_SECONDS,
    REVALIDATE,
    SERVE_STALE,
    STORE_FRESH,
    CacheControl,
    current_age,
    decide,
    freshness_lifetime,
    parse_cache_control,
)

T0 = 1_700_000_000


def decide_at(age: int, response: str, request: str | None = None, **kwargs):
    return decide(response, request, now=T0 + age, response_time=T0, **kwargs)


class ParseCacheControlTest(unittest.TestCase):
    def test_parses_all_directives_case_insensitively(self) -> None:
        cc = parse_cache_control(
            "Max-Age=60, S-MAXAGE=120, No-Cache, NO-STORE, "
            "Stale-While-Revalidate=30, IMMUTABLE, Private, Public"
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
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_quoted_arguments_and_commas_inside_quotes(self) -> None:
        cc = parse_cache_control('max-age="10", private="set-cookie, x-a", public')
        self.assertEqual(cc.max_age, 10)
        self.assertTrue(cc.private)
        self.assertTrue(cc.public)
        self.assertEqual(cc.invalid, frozenset())

    def test_first_occurrence_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=5, max-age=50").max_age, 5)

    def test_malformed_age_directives_are_rejected(self) -> None:
        for value in ("-1", "1.5", "abc", "", "1e3", "１", '"7"x'):
            with self.subTest(value=value):
                cc = parse_cache_control(
                    f"max-age={value}, s-maxage={value}, stale-while-revalidate={value}"
                )
                self.assertIsNone(cc.max_age)
                self.assertIsNone(cc.s_maxage)
                self.assertIsNone(cc.stale_while_revalidate)
                self.assertEqual(
                    cc.invalid,
                    {"max-age", "s-maxage", "stale-while-revalidate"},
                )

    def test_age_directive_without_argument_is_invalid(self) -> None:
        self.assertEqual(parse_cache_control("max-age").invalid, {"max-age"})
        self.assertEqual(parse_cache_control('max-age="7').invalid, {"max-age"})

    def test_huge_values_are_capped(self) -> None:
        cc = parse_cache_control("max-age=99999999999999999999")
        self.assertEqual(cc.max_age, MAX_DELTA_SECONDS)


class FreshnessLifetimeTest(unittest.TestCase):
    def test_s_maxage_overrides_max_age_only_for_shared_caches(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(cc, shared=True), 600)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_expires_used_without_max_age(self) -> None:
        cc = parse_cache_control("public")
        self.assertEqual(
            freshness_lifetime(cc, shared=False, date=T0, expires=T0 + 90), 90
        )
        self.assertEqual(
            freshness_lifetime(cc, shared=False, date=T0, expires=T0 - 90), 0
        )
        self.assertEqual(freshness_lifetime(cc, shared=False), 0)

    def test_malformed_freshness_directive_makes_response_stale(self) -> None:
        cc = parse_cache_control("max-age=-5")
        self.assertEqual(
            freshness_lifetime(cc, shared=False, date=T0, expires=T0 + 90), 0
        )
        cc = parse_cache_control("max-age=60, s-maxage=1.5")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)


class CurrentAgeTest(unittest.TestCase):
    def test_resident_time(self) -> None:
        self.assertEqual(current_age(now=T0 + 30, response_time=T0), 30)

    def test_age_header_and_response_delay(self) -> None:
        age = current_age(
            now=T0 + 10, response_time=T0, request_time=T0 - 2, age_header="5"
        )
        self.assertEqual(age, 5 + 2 + 10)

    def test_apparent_age_from_date(self) -> None:
        self.assertEqual(current_age(now=T0, response_time=T0, date=T0 - 40), 40)

    def test_malformed_age_header_is_ignored(self) -> None:
        for header in ("-3", "abc", "2.5", ""):
            with self.subTest(header=header):
                self.assertEqual(
                    current_age(now=T0 + 1, response_time=T0, age_header=header), 1
                )

    def test_list_age_header_uses_first_member(self) -> None:
        self.assertEqual(
            current_age(now=T0, response_time=T0, age_header="7, 100"), 7
        )


class DecideTest(unittest.TestCase):
    def test_fresh_response_is_stored(self) -> None:
        decision = decide_at(10, "max-age=60", shared=False)
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertEqual(decision.freshness_lifetime, 60)
        self.assertEqual(decision.current_age, 10)

    def test_stale_response_is_revalidated(self) -> None:
        self.assertEqual(decide_at(60, "max-age=60", shared=False).action, REVALIDATE)

    def test_s_maxage_override(self) -> None:
        header = "max-age=10, s-maxage=100"
        self.assertEqual(decide_at(50, header, shared=True).action, STORE_FRESH)
        self.assertEqual(decide_at(50, header, shared=False).action, REVALIDATE)

    def test_no_store_takes_precedence(self) -> None:
        header = "max-age=600, immutable, stale-while-revalidate=60, NO-STORE"
        for shared in (True, False):
            with self.subTest(shared=shared):
                self.assertEqual(decide_at(0, header, shared=shared).action, BYPASS)
        self.assertEqual(
            decide_at(0, "max-age=600", "no-store", shared=False).action, BYPASS
        )

    def test_private_bypasses_shared_cache_only(self) -> None:
        self.assertEqual(decide_at(0, "private, max-age=60", shared=True).action, BYPASS)
        self.assertEqual(
            decide_at(0, "private, max-age=60", shared=False).action, STORE_FRESH
        )

    def test_authorization_requires_explicit_permission_in_shared_cache(self) -> None:
        self.assertEqual(
            decide_at(0, "max-age=60", shared=True, has_authorization=True).action,
            BYPASS,
        )
        self.assertEqual(
            decide_at(
                0, "public, max-age=60", shared=True, has_authorization=True
            ).action,
            STORE_FRESH,
        )

    def test_response_no_cache_always_revalidates(self) -> None:
        self.assertEqual(
            decide_at(0, "no-cache, max-age=60", shared=False).action, REVALIDATE
        )

    def test_request_directives_force_revalidation(self) -> None:
        self.assertEqual(
            decide_at(10, "max-age=60", "no-cache", shared=False).action, REVALIDATE
        )
        self.assertEqual(
            decide_at(10, "max-age=60", "max-age=5", shared=False).action, REVALIDATE
        )
        self.assertEqual(
            decide_at(10, "max-age=60", "max-age=-1", shared=False).action, REVALIDATE
        )

    def test_immutable_ignores_request_revalidation_while_fresh(self) -> None:
        header = "max-age=60, immutable"
        self.assertEqual(
            decide_at(10, header, "no-cache", shared=False).action, STORE_FRESH
        )
        self.assertEqual(decide_at(60, header, shared=False).action, REVALIDATE)

    def test_stale_while_revalidate_window(self) -> None:
        header = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(decide_at(59, header, shared=False).action, STORE_FRESH)
        self.assertEqual(decide_at(60, header, shared=False).action, SERVE_STALE)
        self.assertEqual(decide_at(89, header, shared=False).action, SERVE_STALE)
        self.assertEqual(decide_at(90, header, shared=False).action, REVALIDATE)

    def test_stale_while_revalidate_blocked_by_revalidation_directives(self) -> None:
        self.assertEqual(
            decide_at(
                70, "max-age=60, stale-while-revalidate=30, must-revalidate", shared=False
            ).action,
            REVALIDATE,
        )
        header = "max-age=60, stale-while-revalidate=30, proxy-revalidate"
        self.assertEqual(decide_at(70, header, shared=True).action, REVALIDATE)
        self.assertEqual(decide_at(70, header, shared=False).action, SERVE_STALE)
        self.assertEqual(
            decide_at(
                70, "max-age=60, stale-while-revalidate=30", "no-cache", shared=False
            ).action,
            REVALIDATE,
        )

    def test_malformed_headers_do_not_crash(self) -> None:
        for header in (
            "max-age=-60",
            "max-age=abc, stale-while-revalidate=1.5",
            "s-maxage=-1, max-age=60",
            '=,=="x, ,max-age="',
        ):
            with self.subTest(header=header):
                decision = decide_at(5, header, "max-age=x", shared=True)
                self.assertEqual(decision.action, REVALIDATE)
                self.assertEqual(decision.freshness_lifetime, 0)

    def test_malformed_stale_while_revalidate_is_not_applied(self) -> None:
        header = "max-age=60, stale-while-revalidate=-30"
        self.assertEqual(decide_at(70, header, shared=False).action, REVALIDATE)


if __name__ == "__main__":
    unittest.main()
