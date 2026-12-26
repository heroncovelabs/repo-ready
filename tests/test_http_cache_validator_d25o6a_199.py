import unittest

from repo_ready import http_cache_validator_d25o6a_199 as mod
from repo_ready.http_cache_validator_d25o6a_199 import (
    ACTIONS,
    CacheControl,
    current_age,
    decide,
    freshness_lifetime,
    parse_age,
    parse_cache_control,
)


class TestSurface(unittest.TestCase):
    def test_exports_exist(self) -> None:
        for name in mod.__all__:
            self.assertTrue(hasattr(mod, name), name)

    def test_actions(self) -> None:
        self.assertEqual(ACTIONS, ("store_fresh", "revalidate", "serve_stale", "bypass"))


class TestParse(unittest.TestCase):
    def test_empty_and_none(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(""), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_case_insensitive_directives(self) -> None:
        c = parse_cache_control("MAX-AGE=60, S-MaxAge=120, NO-CACHE, Private")
        self.assertEqual(c.max_age, 60)
        self.assertEqual(c.s_maxage, 120)
        self.assertTrue(c.no_cache)
        self.assertTrue(c.private)
        self.assertFalse(c.public)

    def test_all_directives(self) -> None:
        c = parse_cache_control(
            "public, no-store, immutable, must-revalidate, stale-while-revalidate=30, max-age=5"
        )
        self.assertTrue(c.public)
        self.assertTrue(c.no_store)
        self.assertTrue(c.immutable)
        self.assertTrue(c.must_revalidate)
        self.assertEqual(c.stale_while_revalidate, 30)
        self.assertEqual(c.max_age, 5)

    def test_quoted_argument(self) -> None:
        self.assertEqual(parse_cache_control('max-age="90"').max_age, 90)

    def test_unknown_directive_recorded(self) -> None:
        c = parse_cache_control("foo-bar, max-age=1")
        self.assertEqual(c.unknown, ("foo-bar",))
        self.assertEqual(c.max_age, 1)

    def test_negative_age_is_invalid_not_crash(self) -> None:
        c = parse_cache_control("max-age=-5")
        self.assertIsNone(c.max_age)
        self.assertEqual(c.invalid, ("max-age",))

    def test_non_integer_age_is_invalid(self) -> None:
        for header in ["max-age=1.5", "max-age=abc", "max-age=", "s-maxage=+3", "max-age=\u0661"]:
            with self.subTest(header=header):
                c = parse_cache_control(header)
                self.assertIsNone(c.max_age if "max-age" in header else c.s_maxage)
                self.assertEqual(len(c.invalid), 1)

    def test_repeated_valid_directive_keeps_first(self) -> None:
        self.assertEqual(parse_cache_control("max-age=10, max-age=20").max_age, 10)

    def test_non_string_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_cache_control(60)  # type: ignore[arg-type]

    def test_parse_age_malformed(self) -> None:
        self.assertEqual(parse_age("42"), 42)
        self.assertIsNone(parse_age("-1"))
        self.assertIsNone(parse_age("1.0"))
        self.assertIsNone(parse_age(None))
        self.assertIsNone(parse_age("x"))


class TestFreshnessLifetime(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared(self) -> None:
        self.assertEqual(freshness_lifetime("max-age=60, s-maxage=300", shared=True), 300)

    def test_private_cache_ignores_s_maxage(self) -> None:
        self.assertEqual(freshness_lifetime("max-age=60, s-maxage=300", shared=False), 60)

    def test_no_explicit_lifetime_is_zero(self) -> None:
        self.assertEqual(freshness_lifetime("public", shared=True), 0)

    def test_accepts_parsed_record(self) -> None:
        self.assertEqual(freshness_lifetime(CacheControl(max_age=7), shared=False), 7)


class TestCurrentAge(unittest.TestCase):
    def test_resident_time_only(self) -> None:
        self.assertEqual(current_age(request_time=100, response_time=100, now=130), 30)

    def test_age_header_counts(self) -> None:
        self.assertEqual(current_age(request_time=100, response_time=100, now=130, age_value=10), 40)

    def test_date_skew_uses_apparent_age(self) -> None:
        # Origin Date is 20s before response arrival: apparent age 20 beats Age 5.
        self.assertEqual(
            current_age(request_time=100, response_time=100, now=100, date=80, age_value=5), 20
        )

    def test_ordering_errors(self) -> None:
        with self.assertRaises(ValueError):
            current_age(request_time=10, response_time=5, now=20)
        with self.assertRaises(ValueError):
            current_age(request_time=0, response_time=10, now=5)

    def test_non_number_rejected(self) -> None:
        with self.assertRaises(TypeError):
            current_age(request_time="0", response_time=0, now=0)  # type: ignore[arg-type]


class TestDecide(unittest.TestCase):
    def test_fresh_within_lifetime_is_store_fresh(self) -> None:
        d = decide(None, "max-age=60", age=10)
        self.assertEqual((d.action, d.freshness_lifetime, d.current_age, d.stale), ("store_fresh", 60, 10, False))

    def test_s_maxage_governs_shared_cache(self) -> None:
        # max-age=60 alone would be stale at age 100; s-maxage=300 keeps it fresh.
        d = decide(None, "max-age=60, s-maxage=300", age=100, shared=True)
        self.assertEqual(d.action, "store_fresh")
        self.assertEqual(d.freshness_lifetime, 300)

    def test_private_cache_ignores_s_maxage(self) -> None:
        d = decide(None, "max-age=60, s-maxage=300", age=100, shared=False)
        self.assertEqual(d.action, "revalidate")
        self.assertTrue(d.stale)

    def test_no_store_precedence_request(self) -> None:
        d = decide("no-store", "max-age=60", age=0)
        self.assertEqual(d.action, "bypass")

    def test_no_store_precedence_over_stale_while_revalidate(self) -> None:
        d = decide(None, "no-store, max-age=10, stale-while-revalidate=100", age=12)
        self.assertEqual(d.action, "bypass")
        self.assertFalse(d.stale)

    def test_private_response_bypasses_shared_cache(self) -> None:
        self.assertEqual(decide(None, "private, max-age=60", age=1, shared=True).action, "bypass")
        self.assertEqual(decide(None, "private, max-age=60", age=1, shared=False).action, "store_fresh")

    def test_stale_while_revalidate_serves_stale(self) -> None:
        d = decide(None, "max-age=10, stale-while-revalidate=30", age=25)
        self.assertEqual((d.action, d.stale), ("serve_stale", True))

    def test_stale_while_revalidate_boundary(self) -> None:
        # overrun equal to the window is no longer within it.
        self.assertEqual(decide(None, "max-age=10, stale-while-revalidate=30", age=40).action, "revalidate")
        self.assertEqual(decide(None, "max-age=10, stale-while-revalidate=30", age=39).action, "serve_stale")

    def test_stale_without_window_revalidates(self) -> None:
        d = decide(None, "max-age=10", age=10)
        self.assertEqual((d.action, d.stale), ("revalidate", True))

    def test_no_cache_forces_revalidation(self) -> None:
        self.assertEqual(decide(None, "no-cache, max-age=60", age=1).action, "revalidate")
        self.assertEqual(decide("no-cache", "max-age=60", age=1).action, "revalidate")

    def test_request_max_age_exceeded(self) -> None:
        self.assertEqual(decide("max-age=5", "max-age=60", age=6).action, "revalidate")
        self.assertEqual(decide("max-age=5", "max-age=60", age=5).action, "store_fresh")

    def test_age_validation(self) -> None:
        with self.assertRaises(ValueError):
            decide(None, "max-age=1", age=-1)
        with self.assertRaises(TypeError):
            decide(None, "max-age=1", age=True)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            decide(None, "max-age=1", age=1.5)  # type: ignore[arg-type]

    def test_malformed_response_max_age_is_zero_lifetime(self) -> None:
        d = decide(None, "max-age=-3", age=0)
        self.assertEqual((d.action, d.freshness_lifetime), ("revalidate", 0))


if __name__ == "__main__":
    unittest.main()
