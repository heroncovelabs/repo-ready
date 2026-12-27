import unittest

from repo_ready.http_cache_validator_d27o9a_059 import (
    MAX_DELTA_SECONDS,
    CacheAction,
    CacheControl,
    current_age,
    decide,
    freshness_lifetime,
    parse_cache_control,
)


class TestParse(unittest.TestCase):
    def test_all_directives_case_insensitive(self) -> None:
        parsed = parse_cache_control(
            "Max-Age=60, S-MAXAGE=120, No-Cache, NO-STORE, Stale-While-Revalidate=30, "
            "IMMUTABLE, Private, PUBLIC"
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

    def test_absent_empty_and_unknown(self) -> None:
        for header in (None, "", " , ,", "community=x", []):
            self.assertEqual(parse_cache_control(header), CacheControl())

    def test_multiple_lines_and_first_occurrence_wins(self) -> None:
        parsed = parse_cache_control(["max-age=5", "max-age=9, public"])
        self.assertEqual((parsed.max_age, parsed.public), (5, True))

    def test_quoted_arguments(self) -> None:
        parsed = parse_cache_control('no-cache="Set-Cookie, no-store", max-age="7"')
        self.assertTrue(parsed.no_cache)
        self.assertFalse(parsed.no_store)
        self.assertEqual(parsed.max_age, 7)

    def test_unterminated_quote_keeps_later_directives(self) -> None:
        self.assertTrue(parse_cache_control('private="a, no-store').no_store)

    def test_malformed_values(self) -> None:
        for value in ("-1", "1.5", "abc", "", "+3", "1e3", '"', "\u0663"):
            for name in ("max-age", "s-maxage", "stale-while-revalidate"):
                with self.subTest(name=name, value=value):
                    parsed = parse_cache_control(f"{name}={value}")
                    self.assertEqual(parsed, CacheControl(malformed=(name,)))

    def test_missing_argument_is_malformed(self) -> None:
        self.assertEqual(parse_cache_control("max-age").malformed, ("max-age",))

    def test_huge_values_are_capped(self) -> None:
        self.assertEqual(parse_cache_control("max-age=" + "9" * 5000).max_age, MAX_DELTA_SECONDS)
        self.assertEqual(parse_cache_control("max-age=0005").max_age, 5)

    def test_wrong_types(self) -> None:
        for header in (5, [b"no-store"]):
            with self.assertRaises(TypeError):
                parse_cache_control(header)  # type: ignore[arg-type]


class TestFreshnessAndAge(unittest.TestCase):
    def test_s_maxage_overrides_for_shared_only(self) -> None:
        parsed = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(parsed, shared=True), 600)
        self.assertEqual(freshness_lifetime(parsed, shared=False), 60)

    def test_expires_fallback(self) -> None:
        empty = CacheControl()
        self.assertEqual(
            freshness_lifetime(empty, shared=True, expires_value=150, date_value=100), 50
        )
        self.assertEqual(
            freshness_lifetime(empty, shared=True, expires_value=90, date_value=100), 0
        )
        self.assertEqual(freshness_lifetime(empty, shared=True), 0)

    def test_malformed_lifetime_is_stale(self) -> None:
        parsed = parse_cache_control("max-age=60, s-maxage=-5")
        self.assertEqual(freshness_lifetime(parsed, shared=True), 0)
        self.assertEqual(freshness_lifetime(parsed, shared=False), 60)
        bad = parse_cache_control("max-age=x")
        self.assertEqual(
            freshness_lifetime(bad, shared=False, expires_value=200, date_value=100), 0
        )

    def test_current_age_uses_age_header(self) -> None:
        # max(102 - 100, 10 + 2) + (110 - 102) = 20
        age = current_age(
            date_value=100, request_time=100, response_time=102, now=110, age_value="10"
        )
        self.assertEqual(age, 20)

    def test_current_age_ignores_malformed_age_header(self) -> None:
        for value in ("-10", "1.5", "x", -10, None):
            with self.subTest(value=value):
                age = current_age(
                    date_value=90,
                    request_time=100,
                    response_time=102,
                    now=110,
                    age_value=value,
                )
                self.assertEqual(age, 20)  # apparent age 12 + resident time 8

    def test_current_age_clamps_clock_skew(self) -> None:
        self.assertEqual(
            current_age(date_value=200, request_time=110, response_time=100, now=90), 0
        )

    def test_current_age_rejects_bad_times(self) -> None:
        with self.assertRaises(TypeError):
            current_age(date_value="1", request_time=1, response_time=1, now=1)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            current_age(date_value=1, request_time=1, response_time=1, now=float("nan"))


class TestDecide(unittest.TestCase):
    def action(self, response, age=0, shared=False, request=None) -> CacheAction:
        return decide(response, request, age=age, shared=shared).action

    def test_fresh_boundary(self) -> None:
        self.assertEqual(self.action("max-age=60", 59), CacheAction.STORE_FRESH)
        self.assertEqual(self.action("max-age=60", 60), CacheAction.REVALIDATE)

    def test_decision_details(self) -> None:
        decision = decide("max-age=60", age=10, shared=False)
        self.assertEqual((decision.freshness_lifetime, decision.current_age), (60, 10))
        self.assertEqual(decision.action.value, "store_fresh")

    def test_s_maxage_override(self) -> None:
        header = "max-age=10, s-maxage=100"
        self.assertEqual(self.action(header, 50, shared=True), CacheAction.STORE_FRESH)
        self.assertEqual(self.action(header, 50), CacheAction.REVALIDATE)

    def test_no_store_precedence(self) -> None:
        header = "public, max-age=60, no-cache, stale-while-revalidate=60, no-store"
        for shared in (True, False):
            self.assertEqual(self.action(header, shared=shared), CacheAction.BYPASS)
        self.assertEqual(self.action("max-age=60", request="no-store"), CacheAction.BYPASS)

    def test_private(self) -> None:
        self.assertEqual(self.action("private, max-age=60", shared=True), CacheAction.BYPASS)
        self.assertEqual(self.action("private, max-age=60"), CacheAction.STORE_FRESH)

    def test_no_cache_and_request_max_age(self) -> None:
        self.assertEqual(self.action("no-cache, max-age=60"), CacheAction.REVALIDATE)
        self.assertEqual(self.action("max-age=60", request="no-cache"), CacheAction.REVALIDATE)
        self.assertEqual(
            self.action("max-age=60", 11, request="max-age=10"), CacheAction.REVALIDATE
        )
        self.assertEqual(
            self.action("max-age=60", 10, request="max-age=10"), CacheAction.STORE_FRESH
        )
        self.assertEqual(
            self.action("max-age=60", 10, request="max-age=-1"), CacheAction.STORE_FRESH
        )

    def test_stale_while_revalidate_window(self) -> None:
        header = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(self.action(header, 60), CacheAction.SERVE_STALE)
        self.assertEqual(self.action(header, 89), CacheAction.SERVE_STALE)
        self.assertEqual(self.action(header, 90), CacheAction.REVALIDATE)

    def test_stale_forbidden(self) -> None:
        base = "max-age=1, stale-while-revalidate=100, "
        self.assertEqual(self.action(base + "must-revalidate", 5), CacheAction.REVALIDATE)
        for extra in ("proxy-revalidate", "s-maxage=1", "s-maxage=bad"):
            with self.subTest(extra=extra):
                self.assertEqual(
                    self.action(base + extra, 5, shared=True), CacheAction.REVALIDATE
                )
                self.assertEqual(self.action(base + extra, 5), CacheAction.SERVE_STALE)

    def test_malformed_headers_do_not_crash(self) -> None:
        header = "max-age=-1, stale-while-revalidate=1.5, ===, \"unclosed"
        self.assertEqual(self.action(header), CacheAction.REVALIDATE)

    def test_invalid_age(self) -> None:
        for age, error in ((-1, ValueError), (float("inf"), ValueError), ("1", TypeError)):
            with self.assertRaises(error):
                decide("max-age=1", age=age, shared=False)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
