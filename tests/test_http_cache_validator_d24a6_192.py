import unittest

from repo_ready.http_cache_validator_d24a6_192 import (
    MAX_DELTA_SECONDS,
    CacheAction,
    CacheControl,
    compute_current_age,
    compute_freshness_lifetime,
    decide_cache_action,
    parse_cache_control,
)


def action(response, request=None, *, shared=False, age=0, **kwargs):
    return decide_cache_action(
        response, request, shared=shared, current_age=age, **kwargs
    ).action


class ParseTests(unittest.TestCase):
    def test_all_directives_case_insensitive(self):
        parsed = parse_cache_control(
            "Max-Age=60, S-MAXAGE=120, No-Cache, NO-STORE, "
            "Stale-While-Revalidate=30, Immutable, PRIVATE, Public"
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

    def test_empty_inputs(self):
        for header in (None, "", " , ,", []):
            self.assertEqual(parse_cache_control(header), CacheControl())

    def test_multiple_lines_and_first_occurrence_wins(self):
        parsed = parse_cache_control(["max-age=5", "max-age=9, public"])
        self.assertEqual(parsed.max_age, 5)
        self.assertTrue(parsed.public)

    def test_quoted_values(self):
        parsed = parse_cache_control('private="a, no-store", max-age="7"')
        self.assertTrue(parsed.private)
        self.assertFalse(parsed.no_store)
        self.assertEqual(parsed.max_age, 7)

    def test_unmatched_quote_keeps_later_directives(self):
        self.assertTrue(parse_cache_control('ext="abc, no-store').no_store)

    def test_malformed_headers(self):
        for value in ("-1", "1.5", "abc", "", "+5", "1e3", "\u0665", '"'):
            for name in ("max-age", "s-maxage", "stale-while-revalidate"):
                with self.subTest(name=name, value=value):
                    parsed = parse_cache_control(f"{name}={value}, public")
                    self.assertEqual(parsed.invalid, (name,))
                    self.assertIsNone(parsed.max_age)
                    self.assertIsNone(parsed.s_maxage)
                    self.assertIsNone(parsed.stale_while_revalidate)
                    self.assertTrue(parsed.public)

    def test_missing_value_is_invalid(self):
        self.assertEqual(parse_cache_control("max-age").invalid, ("max-age",))

    def test_huge_values_are_capped(self):
        parsed = parse_cache_control("max-age=" + "9" * 10000)
        self.assertEqual(parsed.max_age, MAX_DELTA_SECONDS)

    def test_wrong_types(self):
        for header in (5, [b"no-store"]):
            with self.assertRaises(TypeError):
                parse_cache_control(header)


class LifetimeAndAgeTests(unittest.TestCase):
    def test_s_maxage_override(self):
        header = "max-age=60, s-maxage=600"
        self.assertEqual(compute_freshness_lifetime(header, shared=True), 600)
        self.assertEqual(compute_freshness_lifetime(header, shared=False), 60)
        self.assertIs(action(header, shared=True, age=100), CacheAction.STORE_FRESH)
        self.assertIs(action(header, shared=False, age=100), CacheAction.REVALIDATE)

    def test_expires_fallback(self):
        self.assertEqual(
            compute_freshness_lifetime(None, shared=False, expires=150, date_value=100), 50
        )
        self.assertEqual(
            compute_freshness_lifetime(None, shared=False, expires=50, date_value=100), 0
        )

    def test_malformed_lifetime_is_zero(self):
        self.assertEqual(
            compute_freshness_lifetime(
                "max-age=-5", shared=False, expires=150, date_value=100
            ),
            0,
        )
        self.assertEqual(
            compute_freshness_lifetime("s-maxage=x, max-age=60", shared=True), 0
        )
        self.assertEqual(
            compute_freshness_lifetime("s-maxage=x, max-age=60", shared=False), 60
        )

    def test_current_age(self):
        # apparent 10, corrected 5 + 2 = 7, resident 20
        self.assertEqual(
            compute_current_age(
                now=130, response_time=110, request_time=108, date_value=100, age_header="5"
            ),
            30,
        )
        # apparent 10, corrected 50 + 2 = 52, resident 20
        self.assertEqual(
            compute_current_age(
                now=130, response_time=110, request_time=108, date_value=100, age_header=50
            ),
            72,
        )

    def test_current_age_ignores_bad_age_and_skew(self):
        for header in ("-3", "x", "1.5", -3, None):
            self.assertEqual(
                compute_current_age(now=12, response_time=10, age_header=header), 2
            )
        self.assertEqual(
            compute_current_age(now=5, response_time=10, request_time=20, date_value=30), 0
        )

    def test_current_age_type_error(self):
        with self.assertRaises(TypeError):
            compute_current_age(now=1.5, response_time=1)


class DecisionTests(unittest.TestCase):
    def test_no_store_precedence(self):
        response = "no-store, no-cache, public, immutable, max-age=60"
        self.assertIs(action(response), CacheAction.BYPASS)
        self.assertIs(action("max-age=60", "no-store"), CacheAction.BYPASS)
        self.assertIs(action("max-age=60", "no-store, no-cache"), CacheAction.BYPASS)

    def test_private_shared_versus_private(self):
        self.assertIs(action("private, max-age=60", shared=True), CacheAction.BYPASS)
        self.assertIs(action("private, max-age=60"), CacheAction.STORE_FRESH)

    def test_authorized(self):
        self.assertIs(
            action("max-age=60", shared=True, authorized=True), CacheAction.BYPASS
        )
        self.assertIs(
            action("public, max-age=60", shared=True, authorized=True),
            CacheAction.STORE_FRESH,
        )

    def test_no_cache(self):
        self.assertIs(action("no-cache, max-age=60"), CacheAction.REVALIDATE)
        self.assertIs(action("max-age=60", "No-Cache"), CacheAction.REVALIDATE)

    def test_stale_while_revalidate_boundaries(self):
        header = "max-age=60, stale-while-revalidate=30"
        expected = {
            59: CacheAction.STORE_FRESH,
            60: CacheAction.SERVE_STALE,
            89: CacheAction.SERVE_STALE,
            90: CacheAction.REVALIDATE,
        }
        for age, result in expected.items():
            with self.subTest(age=age):
                self.assertIs(action(header, age=age), result)

    def test_stale_forbidden(self):
        base = "max-age=60, stale-while-revalidate=30"
        self.assertIs(action(base + ", must-revalidate", age=70), CacheAction.REVALIDATE)
        self.assertIs(
            action(base + ", proxy-revalidate", shared=True, age=70), CacheAction.REVALIDATE
        )
        self.assertIs(
            action(base + ", s-maxage=60", shared=True, age=70), CacheAction.REVALIDATE
        )
        self.assertIs(action(base, "max-age=100", age=70), CacheAction.REVALIDATE)
        self.assertIs(
            action("max-age=bad, stale-while-revalidate=30", age=1), CacheAction.REVALIDATE
        )

    def test_request_max_age_and_immutable(self):
        self.assertIs(action("max-age=60", "max-age=10", age=20), CacheAction.REVALIDATE)
        self.assertIs(action("max-age=60", "max-age=0", age=20), CacheAction.REVALIDATE)
        self.assertIs(
            action("max-age=60, immutable", "max-age=0", age=20), CacheAction.STORE_FRESH
        )

    def test_decision_details(self):
        result = decide_cache_action("max-age=60", shared=False, current_age=10)
        self.assertEqual((result.freshness_lifetime, result.current_age), (60, 10))
        self.assertEqual(result.action, "store_fresh")

    def test_errors(self):
        with self.assertRaises(ValueError):
            action("max-age=1", age=-1)
        with self.assertRaises(TypeError):
            action("max-age=1", age="1")
        with self.assertRaises(TypeError):
            action("max-age=1", shared=1)


if __name__ == "__main__":
    unittest.main()
