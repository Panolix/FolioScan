import unittest
from textbook_scanner.qa import (
    dehyphenate_text,
    error_rates,
    fix_ocr_pipe_pronoun,
    phrase_check,
    strip_pdf_artifacts,
)


class QualityTests(unittest.TestCase):
    def test_wrapped_fragments_are_not_automatically_compounds(self):
        for left, right in [
            ("Eu", "ropa"), ("Eu", "ropas"), ("Eu", "ropäischen"),
            ("eu", "ropäische"), ("eu", "ropäischen"), ("eu", "re"),
            ("eu", "rer"), ("Pre", "sident"), ("pre", "sent"), ("multi", "ple"),
            ("mid", "dle"), ("post", "poned"), ("us", "ing"), ("well", "ness"),
        ]:
            for wrap in ("-\n", "- \r\n ", "\u00ad\n"):
                with self.subTest(left=left, right=right, wrap=wrap):
                    self.assertEqual(dehyphenate_text(left + wrap + right), left + right)
        self.assertEqual(dehyphenate_text("EU-\nweit"), "EU-weit")
        self.assertEqual(dehyphenate_text("well-\nknown"), "well-known")
        self.assertEqual(dehyphenate_text("well\u00ad\nknown"), "wellknown")
        self.assertEqual(dehyphenate_text("Eu-\n\f\nropa"), "Eu-\n\f\nropa")

    def test_missing_word_is_not_satisfied_by_part_of_another_word(self):
        result = phrase_check("Der Grund ist bekannt.", ["rund"])
        self.assertEqual(result["missing_phrases"], ["rund"])

    def test_phrase_recall_and_reading_order_are_separate(self):
        result = phrase_check("zwei eins", ["eins", "zwei"])
        self.assertEqual(result["phrase_recall"], 1)
        self.assertFalse(result["expected_order_retained"])

    def test_error_rates_use_a_real_reference_not_text_length(self):
        result = error_rates("Das ist ein Buch", "Das ist Buch")
        self.assertEqual(result["word_error_rate"], 0.25)
        self.assertEqual(result["character_error_rate"], 0.25)

    def test_absent_ground_truth_is_not_an_accuracy_score(self):
        self.assertIsNone(phrase_check("some text", [])["phrase_recall"])

    def test_line_wraps_can_join_words_without_erasing_literal_hyphens(self):
        result = phrase_check(
            "Familien-\nmitglieder und Nord-\nSüd sowie Vor- und Nachteile",
            ["Familienmitglieder", "Nord-Süd", "Vornachteile", "mitglieder"],
        )
        self.assertEqual(result["missing_phrases"], ["Vornachteile", "mitglieder"])
        self.assertTrue(
            phrase_check(
                "Familien-\nmitglieder und Nord-\nSüd",
                ["Familienmitglieder", "Nord-Süd"],
            )["expected_order_retained"]
        )

    def test_shared_de_en_text_cleanup_corpus(self):
        # Cross-repo reference corpus matching Lore/textclean.py & TeacherPro/chunk.rs.
        dehyp_cases = [
            ("Verfas-\nsungsrecht", "Verfassungsrecht"),
            ("Nord-\nSüd", "Nord-\nSüd"),
            ("Vor- und Nachteile", "Vor- und Nachteile"),
            ("informa\u00adtion", "information"),
            ("connec\u2010\ntion", "connection"),
            ("EU-\nweit", "EU-weit"),
            ("well-\nknown", "well-known"),
            ("Eu-\n\f\nropa", "Eu-\n\f\nropa"),
            ("Vor- statt Nachteile", "Vor- statt Nachteile"),
            ("Auf- statt Abbau", "Auf- statt Abbau"),
            ("mit- ohne Risiko", "mit- ohne Risiko"),
            ("vor- aber nicht nach", "vor- aber nicht nach"),
            ("pro- gegen", "pro- gegen"),
            ("Ein- beziehungsweise Zweifamilienhaus", "Ein- beziehungsweise Zweifamilienhaus"),
            ("ent-\ngegen", "entgegen"),
            ("da-\ngegen", "dagegen"),
            ("da-\nfür", "dafür"),
            ("Werk-\nstatt", "Werkstatt"),
            ("an-\nstatt", "anstatt"),
            ("da-\nmit", "damit"),
            ("Per-\nmit", "Permit"),
            ("ab-\nsondern", "absondern"),
            ("Inh-\naber", "Inhaber"),
            ("x \u2212 y = \u22125", "x \u2212 y = \u22125"),
            ("Temp\u2212\neratur", "Temperatur"),
        ]
        for raw, expected in dehyp_cases:
            with self.subTest(raw=raw):
                self.assertEqual(dehyphenate_text(raw), expected)

        self.assertEqual(strip_pdf_artifacts("a\x07ok\fnext"), "a ok\fnext")
        self.assertEqual(
            dehyphenate_text("ﬁle ﬅreet ﬆop \x07ok\fnext"),
            "file street stop ok\fnext",
        )
        self.assertEqual(fix_ocr_pipe_pronoun("Yesterday | saw them."), "Yesterday I saw them.")
        self.assertEqual(fix_ocr_pipe_pronoun("| word | meaning |"), "| word | meaning |")
        self.assertEqual(
            fix_ocr_pipe_pronoun("Frühstück ['fʁyːʃtʏk] | have breakfast"),
            "Frühstück ['fʁyːʃtʏk] | have breakfast",
        )

    def test_canonical_textclean_fixture(self):
        import json
        from pathlib import Path

        fixture = Path(__file__).parent / "fixtures" / "textclean_cases.json"
        data = json.loads(fixture.read_text(encoding="utf-8"))
        for case in data["cases"]:
            with self.subTest(case=case["name"]):
                self.assertEqual(
                    dehyphenate_text(case["input"]), case["expected_dehyp"]
                )
