"""Unit tests and raw-vs-processed verification cases for text_preprocessor.py."""

import json
import unittest

from text_preprocessor import QUESTION_WORDS, PreprocessResult, preprocess_text


class TestFAQTextPreprocessor(unittest.TestCase):
    """Verify normalization, lemmatization, typo handling, and edge-case safety."""

    def test_preserves_all_crucial_question_words(self) -> None:
        query = "What, how, where, when, why, who, and which plans are available?"
        result = preprocess_text(query)

        for q_word in QUESTION_WORDS:
            self.assertIn(q_word, result.tokens)
            self.assertIn(q_word, result.preserved_question_words)
        self.assertIn("and", result.removed_stopwords)
        self.assertIn("are", result.removed_stopwords)

    def test_mixed_casing_punctuation_extra_spaces_and_lemmatization(self) -> None:
        query = "   HOW   do I   export  multiple  PDFs & invoices???  "
        result = preprocess_text(query)

        self.assertEqual(result.cleaned_text, "how export multiple pdf invoice")
        self.assertEqual(result.tokens, ["how", "export", "multiple", "pdf", "invoice"])
        self.assertFalse(result.is_empty)
        self.assertFalse(result.is_short_query)

    def test_contractions_and_negations_preserved(self) -> None:
        query = "I can't login and didn't receive my verification email!"
        result = preprocess_text(query)

        self.assertIn("not", result.tokens)
        self.assertIn("login", result.tokens)
        self.assertIn("receive", result.tokens)
        self.assertIn("verification", result.tokens)
        self.assertIn("email", result.tokens)

    def test_typo_correction_and_transparent_diagnostics(self) -> None:
        query = "Where can I downlaod invocie & cancel subsciption?"
        result = preprocess_text(query)

        self.assertEqual(
            result.tokens, ["where", "download", "invoice", "cancel", "subscription"]
        )
        corrected_pairs = {
            (entry["original"], entry["corrected"]) for entry in result.typo_corrections
        }
        self.assertIn(("downlaod", "download"), corrected_pairs)
        self.assertIn(("invocie", "invoice"), corrected_pairs)
        self.assertIn(("subsciption", "subscription"), corrected_pairs)

    def test_elongated_and_fuzzy_domain_typos(self) -> None:
        query = "Why is the app slowwww and giving authentcation errors?"
        result = preprocess_text(query)

        self.assertIn("slow", result.tokens)
        self.assertIn("authentication", result.tokens)
        self.assertIn("error", result.tokens)

    def test_short_queries_and_domain_acronyms(self) -> None:
        for short_query, expected_token in [
            ("2FA", "2fa"),
            ("SSO?", "sso"),
            ("429", "429"),
            ("GDPR", "gdpr"),
        ]:
            with self.subTest(short_query=short_query):
                result = preprocess_text(short_query)
                self.assertEqual(result.cleaned_text, expected_token)
                self.assertEqual(result.tokens, [expected_token])
                self.assertTrue(result.is_short_query)
                self.assertFalse(result.is_empty)

    def test_edge_cases_never_raise(self) -> None:
        edge_inputs = [
            ("", "empty_or_whitespace_input"),
            ("   \t\n  ", "empty_or_whitespace_input"),
            ("???!!!---...", "punctuation_or_noise_only_input"),
            (None, "non_string_input"),
            (12345, "non_string_input"),
            (["hello"], "non_string_input"),
            ({"query": "test"}, "non_string_input"),
        ]
        for raw, expected_warning in edge_inputs:
            with self.subTest(raw=raw):
                result = preprocess_text(raw)
                self.assertIsInstance(result, PreprocessResult)
                self.assertEqual(result.cleaned_text, "")
                self.assertEqual(result.tokens, [])
                self.assertTrue(result.is_empty)
                self.assertFalse(result.is_short_query)
                self.assertIn(expected_warning, result.warnings)

    def test_diagnostics_are_json_serializable(self) -> None:
        result = preprocess_text("What's my pasword reset link??")
        payload = result.to_dict()
        serialized = json.dumps(payload)
        self.assertIn("password", serialized)
        self.assertIn("typo_corrections", payload)
        self.assertIn("removed_stopwords", payload)


if __name__ == "__main__":
    unittest.main(verbosity=2)
