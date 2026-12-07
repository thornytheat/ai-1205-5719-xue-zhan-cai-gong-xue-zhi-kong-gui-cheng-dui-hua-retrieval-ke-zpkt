"""Unit tests for coldchain_query_core ( NFKC/CJK/Greek/byte offset mapping)."""

from __future__ import annotations

import unittest

from blood_bank_rag.coldchain_query_core import (
    ColdChainQueryService,
    DialogTurn,
)
from blood_bank_rag.core import BloodBankError, ReasonCode


class TestColdChainQueryCore(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = ColdChainQueryService()

    def test_nfkc_and_utf8_byte_offsets_preserve_exact_slices(self) -> None:
        # Full-width digits, ligature ℃ (\u2103 -> °C), Greek μL, and emoji shift naive NFKC offsets.
        raw = "🧪第3袋红细胞悬液（RBC）在２～６℃超温至＋８．５℃，μL计血小板20-24℃"
        raw_bytes = raw.encode("utf-8")
        _, spans = self.svc.inspect_offsets(raw, turn_id=1)

        self.assertGreater(len(spans), 5)
        for sp in spans:
            self.assertEqual(raw[sp.char_start:sp.char_end], sp.raw_slice)
            byte_slice = raw_bytes[sp.byte_start:sp.byte_end].decode("utf-8")
            self.assertEqual(byte_slice, sp.raw_slice)

        # Verify naive unicodedata.normalize("NFKC", raw) shifts length relative to raw
        import unicodedata
        self.assertNotEqual(len(unicodedata.normalize("NFKC", raw)), len(raw))
        alnum_tokens = [s.normalized for s in spans if s.kind == "alnum_unit"]
        self.assertIn("2", alnum_tokens)
        self.assertIn("6°c", alnum_tokens)
        self.assertIn("+8.5°c", alnum_tokens)
        self.assertIn("μl", alnum_tokens)

    def test_combining_diacritics_expand_original_cluster_span(self) -> None:
        # Combining acute accent e + \u0301 must keep span covering both base and mark.
        raw = "Re\u0301seau RBC ２～６℃"
        raw_bytes = raw.encode("utf-8")
        _, spans = self.svc.inspect_offsets(raw, turn_id=1)
        first = spans[0]
        self.assertEqual(raw[first.char_start:first.char_end], "Re\u0301seau")
        self.assertEqual(
            raw_bytes[first.byte_start:first.byte_end].decode("utf-8"),
            "Re\u0301seau",
        )

    def test_multiturn_anaphora_resolution_carries_rbc_context(self) -> None:
        turns = [
            DialogTurn(1, "第3袋悬浮红细胞（RBC）保存温度升至＋８．５℃持续40分钟。", "LabQC"),
            DialogTurn(2, "该袋冷链超温后冷链员能否直接放行？", "LabQC"),
        ]
        resolved = self.svc.resolve_dialog(turns)
        self.assertEqual(resolved.detected_component, "RBC")
        self.assertTrue(resolved.anaphora_resolved)
        self.assertIn("COLDCHAIN_EXCURSION_DETECTED", resolved.warnings)
        self.assertIn("[RBC]", resolved.resolved_text)

    def test_temperature_and_duration_excursion_detection(self) -> None:
        turns = [
            {"turn_id": 1, "text": "单采血小板（Platelets）在２０～２４℃停振3.5小时，计数250μL。"}
        ]
        resolved = self.svc.resolve_dialog(turns)
        self.assertEqual(resolved.detected_component, "Platelets")
        excursions = [m for m in resolved.measurements if m.excursion_flag]
        self.assertEqual(len(excursions), 1)
        self.assertEqual(excursions[0].kind, "duration")
        self.assertEqual(excursions[0].value, 3.5)

    def test_ffp_negative_celsius_with_unicode_minus(self) -> None:
        turns = [{"turn_id": 1, "text": "新鲜冰冻血浆（FFP）冷库回温至−１２．０℃，应储存于<=-18℃。"}]
        resolved = self.svc.resolve_dialog(turns)
        self.assertEqual(resolved.detected_component, "FFP")
        temps = [m for m in resolved.measurements if m.kind == "temperature_point"]
        self.assertTrue(any(m.value == -12.0 and m.excursion_flag for m in temps))

    def test_empty_query_raises_structured_error(self) -> None:
        with self.assertRaises(BloodBankError) as ctx:
            self.svc.resolve_dialog([])
        self.assertEqual(ctx.exception.code, ReasonCode.EMPTY_QUERY)

        with self.assertRaises(BloodBankError) as ctx2:
            self.svc.inspect_offsets("   ")
        self.assertEqual(ctx2.exception.code, ReasonCode.EMPTY_QUERY)


if __name__ == "__main__":
    unittest.main()
