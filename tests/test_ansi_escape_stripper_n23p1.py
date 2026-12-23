import unittest

from repo_ready.ansi_escape_stripper_n23p1 import strip_ansi

ESC = "\x1b"
BEL = "\x07"
ST = "\x1b\\"


class TestPlainText(unittest.TestCase):
    def test_empty_string(self) -> None:
        self.assertEqual(strip_ansi(""), "")

    def test_text_without_escapes_is_unchanged(self) -> None:
        text = "INFO build started: 3 jobs\n\tstep 1 ok"
        self.assertEqual(strip_ansi(text), text)

    def test_lone_escape_not_followed_by_csi_or_osc_is_kept(self) -> None:
        self.assertEqual(strip_ansi(f"a{ESC}cb"), f"a{ESC}cb")

    def test_other_control_characters_are_kept(self) -> None:
        text = "a\rb\x08c\x00d"
        self.assertEqual(strip_ansi(text), text)


class TestCsi(unittest.TestCase):
    def test_sgr_colour_wrapped_text(self) -> None:
        self.assertEqual(strip_ansi(f"{ESC}[31mred{ESC}[0m"), "red")

    def test_multiple_parameters(self) -> None:
        self.assertEqual(strip_ansi(f"{ESC}[1;32;40mok{ESC}[m"), "ok")

    def test_private_mode_sequences(self) -> None:
        self.assertEqual(strip_ansi(f"{ESC}[?25lx{ESC}[?25h"), "x")

    def test_cursor_movement_and_erase(self) -> None:
        self.assertEqual(strip_ansi(f"{ESC}[10;20Hr{ESC}[2K{ESC}[1A"), "r")

    def test_intermediate_byte_sequence(self) -> None:
        self.assertEqual(strip_ansi(f"{ESC}[0 qx"), "x")

    def test_adjacent_sequences_are_all_removed(self) -> None:
        self.assertEqual(strip_ansi(f"{ESC}[1m{ESC}[4m{ESC}[0m"), "")

    def test_removing_sequence_does_not_join_neighbours_incorrectly(self) -> None:
        self.assertEqual(strip_ansi(f"a{ESC}[0mb"), "ab")

    def test_csi_truncated_at_end_of_text_is_removed(self) -> None:
        self.assertEqual(strip_ansi(f"done{ESC}[31"), "done")

    def test_bare_csi_introducer_at_end_is_removed(self) -> None:
        self.assertEqual(strip_ansi(f"done{ESC}["), "done")

    def test_csi_does_not_consume_following_text(self) -> None:
        self.assertEqual(strip_ansi(f"{ESC}[31m+ 1 line"), "+ 1 line")

    def test_csi_does_not_span_a_newline(self) -> None:
        self.assertEqual(strip_ansi(f"{ESC}[3\nnext"), f"{ESC}[3\nnext")

    def test_eight_bit_csi_introducer(self) -> None:
        self.assertEqual(strip_ansi("\x9b31mX\x9b0m"), "X")


class TestOsc(unittest.TestCase):
    def test_title_terminated_by_bel(self) -> None:
        self.assertEqual(strip_ansi(f"{ESC}]0;my title{BEL}text"), "text")

    def test_title_terminated_by_st(self) -> None:
        self.assertEqual(strip_ansi(f"{ESC}]2;my title{ST}text"), "text")

    def test_hyperlink_osc8(self) -> None:
        text = f"{ESC}]8;;https://example.com{ST}link{ESC}]8;;{ST}"
        self.assertEqual(strip_ansi(text), "link")

    def test_payload_may_contain_semicolons_and_symbols(self) -> None:
        self.assertEqual(strip_ansi(f"{ESC}]0;a;b=c/d?e{BEL}ok"), "ok")

    def test_payload_may_contain_lone_escape(self) -> None:
        self.assertEqual(strip_ansi(f"{ESC}]0;x{ESC}y{BEL}ok"), "ok")

    def test_unterminated_osc_stops_at_newline(self) -> None:
        self.assertEqual(strip_ansi(f"{ESC}]0;title\nnext"), "\nnext")

    def test_unterminated_osc_stops_at_carriage_return(self) -> None:
        self.assertEqual(strip_ansi(f"{ESC}]0;title\rnext"), "\rnext")

    def test_unterminated_osc_at_end_of_text_is_removed(self) -> None:
        self.assertEqual(strip_ansi(f"a{ESC}]0;tit"), "a")

    def test_osc_and_csi_mixed(self) -> None:
        text = f"{ESC}]0;t{BEL}{ESC}[32mgreen{ESC}[0m {ESC}]8;;u{ST}l{ESC}]8;;{ST}"
        self.assertEqual(strip_ansi(text), "green l")

    def test_eight_bit_osc_introducer(self) -> None:
        self.assertEqual(strip_ansi("\x9d0;title\x9cX"), "X")


class TestUtf8(unittest.TestCase):
    def test_non_ascii_text_is_preserved(self) -> None:
        text = "café naïve ✓ 日本語 🚀 Ωμέγα"
        self.assertEqual(strip_ansi(text), text)

    def test_non_ascii_text_around_sequences(self) -> None:
        text = f"{ESC}[32m✔ 成功{ESC}[0m — 🚀{ESC}[1m!"
        self.assertEqual(strip_ansi(text), "✔ 成功 — 🚀!")

    def test_combining_characters_are_preserved(self) -> None:
        text = f"e\u0301{ESC}[0m"
        self.assertEqual(strip_ansi(text), "e\u0301")

    def test_multiline_log_keeps_structure(self) -> None:
        text = (
            f"{ESC}[1mBuild{ESC}[0m\n"
            f"  {ESC}[32m✔{ESC}[0m compile\n"
            f"  {ESC}[31m✘{ESC}[0m test\n"
        )
        self.assertEqual(strip_ansi(text), "Build\n  ✔ compile\n  ✘ test\n")


class TestDeterminismAndIdempotence(unittest.TestCase):
    SAMPLE = (
        f"{ESC}[1;31merror{ESC}[0m: {ESC}]0;x{BEL}\n"
        f"{ESC}[?25l{ESC}[2K unfinished {ESC}]8;;u{ST}"
    )

    def test_repeated_calls_return_same_result(self) -> None:
        first = strip_ansi(self.SAMPLE)
        self.assertEqual(first, strip_ansi(self.SAMPLE))
        self.assertEqual(first, "error: \n unfinished ")

    def test_stripping_is_idempotent(self) -> None:
        once = strip_ansi(self.SAMPLE)
        self.assertEqual(strip_ansi(once), once)

    def test_output_contains_no_csi_or_osc_introducers(self) -> None:
        result = strip_ansi(self.SAMPLE)
        self.assertNotIn(ESC + "[", result)
        self.assertNotIn(ESC + "]", result)


class TestInvalidInput(unittest.TestCase):
    def test_none_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            strip_ansi(None)  # type: ignore[arg-type]

    def test_bytes_raise_type_error(self) -> None:
        with self.assertRaises(TypeError):
            strip_ansi(b"\x1b[31mred")  # type: ignore[arg-type]

    def test_int_raises_type_error_with_type_name(self) -> None:
        with self.assertRaisesRegex(TypeError, "int"):
            strip_ansi(42)  # type: ignore[arg-type]

    def test_list_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            strip_ansi(["\x1b[31mred"])  # type: ignore[arg-type]
