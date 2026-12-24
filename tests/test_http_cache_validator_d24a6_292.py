import unittest

from repo_ready.http_cache_validator_d24a6_292 import (
    BYPASS,
    MAX_DELTA_SECONDS,
    REVALIDATE,
    SERVE_STALE,
    STORE_FRESH,
    CacheControl,
    current_age,
    decide_cache_action,
    freshness_lifetime,
    parse_cache_control,
)


def action(response, request=None, *, shared=False, age=0) -> str:
    return decide_cache_action(response, request, shared=shared, age=age).action


class TestParsing(unittest.TestCase):
    def test_all_directives_case_insensitive(self) -> None:
        parsed = parse_cache_control(
            "Max-Age=60, S-MAXAGE=120, No-Cache, NO-STORE, "
            "Stale-While-Revalidate=30, IMMUTABLE, Private, PUBLIC"
        )
        self.assertEqual(
            parsed,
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

    def test_request_header(self) -> None:
        parsed = parse_cache_control("no-cache, max-age=0")
        self.assertTrue(parsed.no_cache)
        self.assertEqual(parsed.max_age, 0)

    def test_empty_and_unknown(self) -> None:
        for header in (None, "", " , ,", "community=x"):
            self.assertEqual(parse_cache_control(header), CacheControl())

    def test_quoted_values(self) -> None:
        parsed = parse_cache_control('ext="a, no-store", max-age="5"')
        self.assertFalse(parsed.no_store)
        self.assertEqual(parsed.max_age, 5)

    def test_unmatched_quote_does_not_hide_directives(self) -> None:
        self.assertTrue(parse_cache_control('ext="a, no-store').no_store)

    def test_first_duplicate_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=1, max-age=9").max_age, 1)

    def test_large_values_are_capped(self) -> None:
        parsed = parse_cache_control("max-age=" + "9" * 6000)
        self.assertEqual(parsed.max_age, MAX_DELTA_SECONDS)

    def test_malformed_ages(self) -> None:
        for value in ("-1", "1.5", "abc", "+5", "", '"', "1e3", "\u0663"):
            for name in ("max-age", "s-maxage", "stale-while-revalidate"):
                parsed = parse_cache_control(f"{name}={value}")
                self.assertEqual(parsed, CacheControl(invalid=(name,)))

    def test_missing_value(self) -> None:
        self.assertEqual(parse_cache_control("max-age").invalid, ("max-age",))

    def test_wrong_type(self) -> None:
        with self.assertRaises(TypeError):
            parse_cache_control(b"no-store")


class TestLifetimeAndAge(unittest.TestCase):
    def test_s_maxage_overrides_only_in_shared_cache(self) -> None:
        header = "max-age=60, s-maxage=600"
        self.assertEqual(freshness_lifetime(header, shared=True), 600)
        self.assertEqual(freshness_lifetime(header, shared=False), 60)
        self.assertEqual(action(header, shared=True, age=100), STORE_FRESH)
        self.assertEqual(action(header, shared=False, age=100), REVALIDATE)

    def test_expires_fallback(self) -> None:
        for header, expected in ((None, 50), ("max-age=10", 10)):
            lifetime = freshness_lifetime(
                header, shared=False, date_value=100, expires_value=150
            )
            self.assertEqual(lifetime, expected)

    def test_malformed_lifetime_is_stale(self) -> None:
        self.assertEqual(freshness_lifetime("max-age=-5", shared=False), 0)
        header = "max-age=60, s-maxage=x"
        self.assertEqual(freshness_lifetime(header, shared=True), 0)
        self.assertEqual(freshness_lifetime(header, shared=False), 60)

    def test_current_age(self) -> None:
        # max(105 - 100, 10 + (105 - 103)) + (125 - 105) = 32
        age = current_age(
            now=125,
            request_time=103,
            response_time=105,
            date_value=100,
            age_value="10",
        )
        self.assertEqual(age, 32)

    def test_apparent_age_dominates(self) -> None:
        age = current_age(
            now=110, request_time=100, response_time=100, date_value=50
        )
        self.assertEqual(age, 60)

    def test_age_header_handling(self) -> None:
        cases = (("-3", 0), ("1.5", 0), ("x", 0), (-3, 0), ("7, 9", 7), (4, 4))
        for value, expected in cases:
            age = current_age(
                now=0, request_time=0, response_time=0, age_value=value
            )
            self.assertEqual(age, expected, value)

    def test_clock_skew_is_clamped(self) -> None:
        age = current_age(now=5, request_time=20, response_time=10)
        self.assertEqual(age, 0)

    def test_invalid_arguments(self) -> None:
        with self.assertRaises(TypeError):
            current_age(now="1", request_time=0, response_time=0)
        with self.assertRaises(TypeError):
            current_age(now=1, request_time=0, response_time=0, age_value=1.5)
        with self.assertRaises(ValueError):
            current_age(now=float("nan"), request_time=0, response_time=0)
        with self.assertRaises(ValueError):
            action("max-age=1", age=-1)


class TestDecisions(unittest.TestCase):
    def test_no_store_precedence(self) -> None:
        header = "no-store, no-cache, max-age=60, stale-while-revalidate=60"
        for shared in (True, False):
            self.assertEqual(action(header, shared=shared), BYPASS)
            self.assertEqual(
                action("max-age=60", "no-store", shared=shared), BYPASS
            )

    def test_private_shared_versus_private(self) -> None:
        self.assertEqual(action("private, max-age=60", shared=True), BYPASS)
        self.assertEqual(action("private, max-age=60"), STORE_FRESH)

    def test_no_cache(self) -> None:
        self.assertEqual(action("no-cache, max-age=60"), REVALIDATE)
        self.assertEqual(action("max-age=60", "no-cache"), REVALIDATE)

    def test_freshness_boundary(self) -> None:
        self.assertEqual(action("max-age=60", age=59), STORE_FRESH)
        self.assertEqual(action("max-age=60", age=60), REVALIDATE)

    def test_stale_while_revalidate_window(self) -> None:
        header = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(action(header, age=60), SERVE_STALE)
        self.assertEqual(action(header, age=89), SERVE_STALE)
        self.assertEqual(action(header, age=90), REVALIDATE)

    def test_stale_prohibited(self) -> None:
        base = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(
            action(base + ", must-revalidate", age=70), REVALIDATE
        )
        for extra in (", proxy-revalidate", ", s-maxage=60"):
            self.assertEqual(
                action(base + extra, shared=True, age=70), REVALIDATE
            )
            self.assertEqual(action(base + extra, age=70), SERVE_STALE)
        self.assertEqual(action(base, "max-age=600", age=70), REVALIDATE)
        self.assertEqual(
            action("max-age=x, stale-while-revalidate=30"), REVALIDATE
        )

    def test_request_max_age(self) -> None:
        self.assertEqual(action("max-age=60", "max-age=10", age=11), REVALIDATE)
        self.assertEqual(
            action("max-age=60", "max-age=10", age=10), STORE_FRESH
        )
        self.assertEqual(action("max-age=60", "max-age=0"), REVALIDATE)
        self.assertEqual(action("max-age=60", "max-age=-1"), STORE_FRESH)

    def test_immutable_ignores_reload_only_while_fresh(self) -> None:
        header = "max-age=60, immutable"
        self.assertEqual(action(header, "max-age=0", age=5), STORE_FRESH)
        self.assertEqual(action(header, "max-age=0", age=60), REVALIDATE)

    def test_result_is_deterministic_and_detailed(self) -> None:
        first = decide_cache_action("max-age=60", shared=False, age=5)
        second = decide_cache_action("max-age=60", shared=False, age=5)
        self.assertEqual(first, second)
        self.assertEqual(first.freshness_lifetime, 60)
        self.assertEqual(first.current_age, 5)


if __name__ == "__main__":
    unittest.main()
