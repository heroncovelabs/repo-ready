import unittest

from repo_ready.http_cache_validator_m23_c05 import (
    MAX_DELTA_SECONDS,
    CacheAction,
    CacheControl,
    CacheDecision,
    current_age,
    decide,
    freshness_lifetime,
    parse_cache_control,
)


def at(age: int, response: str | None, request: str | None = None, **kwargs) -> CacheDecision:
    """Decide for a response that has been resident for ``age`` seconds."""
    return decide(response, request, now=1000 + age, response_time=1000, **kwargs)


class TestParse(unittest.TestCase):
    def test_all_directives_case_insensitively(self) -> None:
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

    def test_absent_empty_and_unknown(self) -> None:
        for header in (None, "", " , ,", "x-custom=1, =5"):
            self.assertEqual(parse_cache_control(header), CacheControl())

    def test_quoted_values(self) -> None:
        parsed = parse_cache_control('private="a, no-store", max-age="5"')
        self.assertEqual(parsed, CacheControl(private=True, max_age=5))

    def test_unterminated_quote_does_not_hide_directives(self) -> None:
        self.assertTrue(parse_cache_control('x="abc, no-store').no_store)

    def test_first_occurrence_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=5, max-age=9").max_age, 5)

    def test_malformed_delta_seconds(self) -> None:
        for value in ("-1", "1.5", "abc", "", "+3", '"', "\u0663"):
            with self.subTest(value=value):
                parsed = parse_cache_control(f"max-age={value}")
                self.assertIsNone(parsed.max_age)
                self.assertEqual(parsed.invalid, ("max-age",))

    def test_malformed_names_are_reported_in_order(self) -> None:
        parsed = parse_cache_control("s-maxage=-5, stale-while-revalidate, public")
        self.assertEqual(parsed.invalid, ("s-maxage", "stale-while-revalidate"))
        self.assertTrue(parsed.public)

    def test_huge_values_are_capped(self) -> None:
        for value in ("9999999999", "9" * 5000):
            self.assertEqual(parse_cache_control(f"max-age={value}").max_age, MAX_DELTA_SECONDS)

    def test_non_string_raises(self) -> None:
        with self.assertRaises(TypeError):
            parse_cache_control(b"no-store")  # type: ignore[arg-type]


class TestAgeAndLifetime(unittest.TestCase):
    def test_current_age_uses_corrected_age(self) -> None:
        age = current_age(
            now=130, response_time=100, request_time=98, date_value=95, age_header="10"
        )
        self.assertEqual(age, 42)  # max(5, 10 + 2) + 30

    def test_current_age_uses_apparent_age(self) -> None:
        self.assertEqual(current_age(now=110, response_time=100, date_value=50), 60)

    def test_clock_skew_is_clamped(self) -> None:
        age = current_age(now=90, response_time=100, request_time=105, date_value=200)
        self.assertEqual(age, 0)

    def test_malformed_age_header_is_ignored(self) -> None:
        for header in ("-5", "1.5", "soon", "", -5):
            self.assertEqual(current_age(now=100, response_time=100, age_header=header), 0)
        self.assertEqual(current_age(now=100, response_time=100, age_header="7, 9"), 7)

    def test_invalid_timestamps_raise(self) -> None:
        with self.assertRaises(TypeError):
            current_age(now="1", response_time=0)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            current_age(now=float("nan"), response_time=0)

    def test_s_maxage_overrides_max_age_only_when_shared(self) -> None:
        parsed = parse_cache_control("max-age=10, s-maxage=100")
        self.assertEqual(freshness_lifetime(parsed, shared=True), 100)
        self.assertEqual(freshness_lifetime(parsed, shared=False), 10)
        self.assertEqual(at(50, "max-age=10, s-maxage=100", shared=True).action, "store_fresh")
        self.assertEqual(at(50, "max-age=10, s-maxage=100").action, "revalidate")

    def test_expires_fallback(self) -> None:
        empty = CacheControl()
        self.assertEqual(freshness_lifetime(empty, date_value=100, expires=160), 60)
        self.assertEqual(freshness_lifetime(empty, date_value=100, expires=50), 0)
        self.assertEqual(freshness_lifetime(empty), 0)
        self.assertEqual(at(5, None, expires=1060).freshness_lifetime, 60)


class TestDecide(unittest.TestCase):
    def test_result_fields(self) -> None:
        self.assertEqual(
            at(10, "max-age=60"),
            CacheDecision(CacheAction.STORE_FRESH, 60, 10, False, "fresh"),
        )

    def test_freshness_boundary(self) -> None:
        self.assertEqual(at(59, "max-age=60").action, CacheAction.STORE_FRESH)
        self.assertEqual(at(60, "max-age=60").action, CacheAction.REVALIDATE)

    def test_no_store_precedence(self) -> None:
        header = "max-age=60, no-cache, immutable, public, stale-while-revalidate=60, no-store"
        self.assertEqual(at(0, header).action, CacheAction.BYPASS)
        self.assertEqual(at(0, "max-age=60", "no-store, no-cache").action, CacheAction.BYPASS)

    def test_private(self) -> None:
        self.assertEqual(at(0, "private, max-age=60", shared=True).action, "bypass")
        self.assertEqual(at(0, "private, max-age=60").action, "store_fresh")

    def test_no_cache(self) -> None:
        self.assertEqual(at(0, "no-cache, max-age=60").action, "revalidate")
        self.assertEqual(at(0, "max-age=60", "No-Cache").action, "revalidate")

    def test_stale_while_revalidate_window(self) -> None:
        header = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(at(59, header).action, CacheAction.STORE_FRESH)
        self.assertEqual(at(60, header).action, CacheAction.SERVE_STALE)
        self.assertEqual(at(89, header, shared=True).action, CacheAction.SERVE_STALE)
        self.assertEqual(at(90, header).action, CacheAction.REVALIDATE)

    def test_stale_forbidden(self) -> None:
        base = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(at(70, f"{base}, must-revalidate").action, "revalidate")
        for extra in ("proxy-revalidate", "s-maxage=60"):
            self.assertEqual(at(70, f"{base}, {extra}", shared=True).action, "revalidate")
            self.assertEqual(at(70, f"{base}, {extra}").action, "serve_stale")
        self.assertEqual(at(70, base, "max-age=100").action, "revalidate")

    def test_request_max_age(self) -> None:
        self.assertEqual(at(10, "max-age=60", "max-age=10").action, "store_fresh")
        self.assertEqual(at(11, "max-age=60", "max-age=10").action, "revalidate")

    def test_immutable_reload(self) -> None:
        header = "max-age=60, immutable"
        self.assertEqual(at(10, header, "max-age=0").action, "store_fresh")
        self.assertEqual(at(10, header, "max-age=0", shared=True).action, "revalidate")
        self.assertEqual(at(10, header, "no-cache").action, "revalidate")
        self.assertEqual(at(70, header, "max-age=0").action, "revalidate")

    def test_malformed_headers_do_not_crash(self) -> None:
        decision = at(0, 'max-age=-1, s-maxage=x, ,,="', "max-age=1.5", shared=True)
        self.assertEqual(decision.action, CacheAction.REVALIDATE)
        self.assertEqual(decision.freshness_lifetime, 0)

    def test_malformed_s_maxage_falls_back_to_max_age(self) -> None:
        self.assertEqual(at(10, "s-maxage=-1, max-age=60", shared=True).action, "store_fresh")


if __name__ == "__main__":
    unittest.main()
