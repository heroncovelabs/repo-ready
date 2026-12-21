import unittest

from repo_ready.harness_eval_context_pack_truncator import (
    BLOCK_SEPARATOR,
    TRUNCATION_MARKER,
    ContextPackError,
    PackedEntry,
    Snippet,
    measure,
    order_snippets,
    pack_context,
    render_block,
    truncate_to,
)

PUBLIC_README = Snippet("public-repo/README.md", "Public repo overview.", priority=5)
PRIVATE_CONFIG = Snippet("private-repo/config.py", "GRADED = True\n", priority=9)
PUBLIC_TESTS = Snippet("public-repo/tests/test_core.py", "def test_ok():\n    pass\n", 1)


def _full_size(snippets: list[Snippet], unit: str = "bytes") -> int:
    blocks = [render_block(s.path, s.text) for s in order_snippets(snippets)]
    return measure(BLOCK_SEPARATOR.join(blocks), unit)


class TestMeasureAndTruncate(unittest.TestCase):
    def test_measure_units(self) -> None:
        self.assertEqual(measure("héllo", "chars"), 5)
        self.assertEqual(measure("héllo", "bytes"), 6)

    def test_truncate_chars(self) -> None:
        self.assertEqual(truncate_to("abcdef", 3, "chars"), "abc")
        self.assertEqual(truncate_to("abc", 10, "chars"), "abc")
        self.assertEqual(truncate_to("abc", 0, "chars"), "")

    def test_truncate_bytes_never_splits_characters(self) -> None:
        # "é" is two bytes; a 2-byte limit cannot hold "a" plus half of "é".
        self.assertEqual(truncate_to("aé", 2, "bytes"), "a")
        self.assertEqual(truncate_to("aé", 3, "bytes"), "aé")
        self.assertEqual(truncate_to("€x", 2, "bytes"), "")

    def test_invalid_unit_and_limit(self) -> None:
        with self.assertRaises(ContextPackError):
            measure("x", "tokens")
        with self.assertRaises(ContextPackError):
            truncate_to("x", -1, "chars")
        with self.assertRaises(ContextPackError):
            truncate_to("x", 1.5, "chars")  # type: ignore[arg-type]


class TestSnippetValidation(unittest.TestCase):
    def test_rejects_bad_fields(self) -> None:
        for kwargs in (
            {"path": "", "text": "x"},
            {"path": "   ", "text": "x"},
            {"path": "a\nb", "text": "x"},
            {"path": 3, "text": "x"},
            {"path": "a.py", "text": b"x"},
            {"path": "a.py", "text": "x", "priority": True},
            {"path": "a.py", "text": "x", "priority": 1.0},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ContextPackError):
                Snippet(**kwargs)  # type: ignore[arg-type]

    def test_order_is_priority_then_path(self) -> None:
        tie = Snippet("public-repo/AAA.md", "tie", priority=5)
        ordered = order_snippets([PUBLIC_TESTS, PUBLIC_README, tie, PRIVATE_CONFIG])
        self.assertEqual(
            [s.path for s in ordered],
            [
                "private-repo/config.py",
                "public-repo/AAA.md",
                "public-repo/README.md",
                "public-repo/tests/test_core.py",
            ],
        )

    def test_order_rejects_duplicates_and_non_snippets(self) -> None:
        with self.assertRaises(ContextPackError):
            order_snippets([PUBLIC_README, PUBLIC_README])
        with self.assertRaises(ContextPackError):
            order_snippets(["public-repo/README.md"])  # type: ignore[list-item]


class TestPackContext(unittest.TestCase):
    def setUp(self) -> None:
        self.snippets = [PUBLIC_TESTS, PUBLIC_README, PRIVATE_CONFIG]

    def test_everything_fits(self) -> None:
        budget = _full_size(self.snippets)
        result = pack_context(self.snippets, budget)
        self.assertEqual(result.used, budget)
        self.assertEqual(measure(result.text, "bytes"), budget)
        self.assertEqual(result.dropped, ())
        self.assertFalse(result.truncated)
        self.assertEqual(
            result.text,
            "### private-repo/config.py\nGRADED = True\n"
            "\n\n### public-repo/README.md\nPublic repo overview."
            "\n\n### public-repo/tests/test_core.py\ndef test_ok():\n    pass\n",
        )
        self.assertEqual(sum(e.size for e in result.included), result.used)

    def test_deterministic_regardless_of_input_order(self) -> None:
        budget = _full_size(self.snippets) - 7
        first = pack_context(self.snippets, budget)
        second = pack_context(list(reversed(self.snippets)), budget)
        self.assertEqual(first, second)

    def test_partial_truncation_respects_budget(self) -> None:
        budget = _full_size(self.snippets) - 10
        result = pack_context(self.snippets, budget)
        self.assertLessEqual(result.used, budget)
        self.assertEqual(measure(result.text, "bytes"), result.used)
        self.assertTrue(result.truncated)
        self.assertTrue(result.text.endswith(TRUNCATION_MARKER))
        last = result.included[-1]
        self.assertEqual(last.path, "public-repo/tests/test_core.py")
        self.assertTrue(last.truncated)
        self.assertEqual(result.dropped, ())

    def test_packing_stops_after_truncation(self) -> None:
        big = Snippet("private-repo/big.py", "x" * 500, priority=10)
        result = pack_context([big, PUBLIC_README], 100)
        self.assertEqual([e.path for e in result.included], ["private-repo/big.py"])
        self.assertTrue(result.included[0].truncated)
        self.assertEqual(result.dropped, ("public-repo/README.md",))
        self.assertLessEqual(result.used, 100)

    def test_without_partial_lower_priority_can_fill_gap(self) -> None:
        big = Snippet("private-repo/big.py", "x" * 500, priority=10)
        result = pack_context([big, PUBLIC_README], 100, allow_partial=False)
        self.assertEqual(result.dropped, ("private-repo/big.py",))
        self.assertEqual(
            result.included,
            (PackedEntry("public-repo/README.md", 5, result.used, False),),
        )
        self.assertEqual(result.text, render_block(PUBLIC_README.path, PUBLIC_README.text))

    def test_too_small_for_header_drops_snippet(self) -> None:
        result = pack_context([PUBLIC_README], 5)
        self.assertEqual(result.text, "")
        self.assertEqual(result.used, 0)
        self.assertEqual(result.included, ())
        self.assertEqual(result.dropped, ("public-repo/README.md",))

    def test_zero_budget_and_empty_input(self) -> None:
        self.assertEqual(pack_context(self.snippets, 0).dropped, (
            "private-repo/config.py",
            "public-repo/README.md",
            "public-repo/tests/test_core.py",
        ))
        empty = pack_context([], 50)
        self.assertEqual((empty.text, empty.used, empty.included), ("", 0, ()))

    def test_byte_and_char_budgets_differ_for_multibyte_text(self) -> None:
        snippet = Snippet("public-repo/NOTES.md", "é" * 40)
        header = measure(render_block(snippet.path, ""), "chars")
        budget = header + 40
        by_chars = pack_context([snippet], budget, unit="chars")
        by_bytes = pack_context([snippet], budget, unit="bytes")
        self.assertFalse(by_chars.truncated)
        self.assertTrue(by_bytes.truncated)
        self.assertLessEqual(measure(by_bytes.text, "bytes"), budget)
        # The cut text still decodes cleanly and holds only whole characters.
        body = by_bytes.text[len(render_block(snippet.path, "")) : -len(TRUNCATION_MARKER)]
        self.assertEqual(set(body), {"é"})

    def test_every_budget_is_strict(self) -> None:
        total = _full_size(self.snippets, "chars")
        for budget in range(total + 2):
            for unit in ("bytes", "chars"):
                with self.subTest(budget=budget, unit=unit):
                    result = pack_context(self.snippets, budget, unit=unit)
                    self.assertLessEqual(measure(result.text, unit), budget)
                    self.assertEqual(measure(result.text, unit), result.used)
                    packed = {e.path for e in result.included}
                    self.assertEqual(len(packed) + len(result.dropped), 3)

    def test_invalid_options(self) -> None:
        for kwargs in (
            {"budget": -1},
            {"budget": True},
            {"budget": "10"},
            {"budget": 10, "unit": "tokens"},
            {"budget": 10, "allow_partial": "yes"},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ContextPackError):
                pack_context(self.snippets, **kwargs)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
