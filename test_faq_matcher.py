"""Unit tests for the TF-IDF & cosine-similarity FAQ matching engine."""

import json
import unittest

from faq_matcher import FAQMatcher, FAQMatchResult


class TestFAQMatcher(unittest.TestCase):
    """Verify ranking, explainability, category filtering, and fallback behavior."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.matcher = FAQMatcher()

    def test_exact_question_returns_high_confidence_and_related_items(self) -> None:
        res = self.matcher.match(
            "How do I reset a forgotten password or regain access to my account?"
        )
        self.assertIsInstance(res, FAQMatchResult)
        self.assertTrue(res.matched)
        self.assertEqual(res.confidence_tier, "High")
        self.assertGreaterEqual(res.confidence_score, 0.55)
        self.assertIsNotNone(res.matched_faq)
        self.assertEqual(res.matched_faq.id, "faq-acc-002")
        self.assertEqual(res.matched_faq.category, "Account & Access")
        self.assertIn("password", res.matched_terms)
        self.assertTrue(len(res.follow_up_prompts) >= 1)
        self.assertTrue(len(res.related_faqs) >= 1)
        self.assertIsNone(res.fallback_reason)

    def test_rephrased_queries_match_intended_faqs(self) -> None:
        cases = [
            ("I didn't get my verification code after signing up", "faq-acc-001"),
            ("My credit card failed, how do I retry payment?", "faq-bil-003"),
            ("Can my team see my private chats?", "faq-fea-004"),
            ("Are prompts used to train your AI?", "faq-sec-001"),
        ]
        for query, expected_id in cases:
            with self.subTest(query=query):
                res = self.matcher.match(query)
                self.assertTrue(res.matched, f"Expected match for {query!r}, got {res}")
                self.assertEqual(res.matched_faq.id, expected_id)
                self.assertIn(res.confidence_tier, {"High", "Medium"})

    def test_typo_and_short_acronym_queries(self) -> None:
        typo_res = self.matcher.match("Where can I downlaod invocie & add VAT id?")
        self.assertTrue(typo_res.matched)
        self.assertEqual(typo_res.matched_faq.id, "faq-bil-005")
        self.assertIn("typo normalization", typo_res.match_reason)

        short_cases = [
            ("2FA", "faq-acc-003"),
            ("429", "faq-int-002"),
            ("sso", "faq-acc-005"),
            ("vat", "faq-bil-005"),
        ]
        for query, expected_id in short_cases:
            with self.subTest(query=query):
                res = self.matcher.match(query)
                self.assertTrue(res.matched)
                self.assertEqual(res.matched_faq.id, expected_id)
                self.assertGreaterEqual(res.confidence_score, 0.40)

    def test_ambiguous_multi_topic_query_surfaces_alternative_matches(self) -> None:
        res = self.matcher.match("cancel subscription and delete all my data")
        self.assertTrue(res.matched)
        self.assertIn(res.matched_faq.id, {"faq-bil-004", "faq-sec-004"})
        all_ids = {res.matched_faq.id} | {alt.id for alt in res.alternative_matches}
        self.assertIn("faq-bil-004", all_ids)
        self.assertIn("faq-sec-004", all_ids)

    def test_category_filter_by_name_slug_and_unknown(self) -> None:
        by_name = self.matcher.match(
            "how do I update my card?", category_filter="Billing & Subscriptions"
        )
        self.assertTrue(by_name.matched)
        self.assertEqual(by_name.matched_faq.id, "faq-bil-003")
        self.assertEqual(by_name.category_filter, "Billing & Subscriptions")

        by_slug = self.matcher.match(
            "how do I update my card?", category_filter="billing-subscriptions"
        )
        self.assertTrue(by_slug.matched)
        self.assertEqual(by_slug.matched_faq.id, "faq-bil-003")

        # Scoped to an unrelated category should either fall back or stay within that category.
        scoped_mismatch = self.matcher.match(
            "How do I add a VAT tax ID to an invoice?",
            category_filter="Privacy, Security & Compliance",
        )
        if scoped_mismatch.matched:
            self.assertEqual(
                scoped_mismatch.matched_faq.category,
                "Privacy, Security & Compliance",
            )
        else:
            self.assertEqual(scoped_mismatch.fallback_reason, "below_threshold")

        unknown_cat = self.matcher.match("pricing", category_filter="Nonexistent Topic")
        self.assertFalse(unknown_cat.matched)
        self.assertEqual(unknown_cat.fallback_reason, "unknown_category_filter")
        self.assertTrue(len(unknown_cat.suggested_categories) >= 1)

    def test_configurable_threshold_triggers_helpful_fallback(self) -> None:
        strict_res = self.matcher.match(
            "I didn't get my verification code after signing up",
            similarity_threshold=0.80,
        )
        self.assertFalse(strict_res.matched)
        self.assertEqual(strict_res.confidence_tier, "Low / No Match")
        self.assertEqual(strict_res.fallback_reason, "below_threshold")
        self.assertIsNone(strict_res.matched_faq)
        self.assertTrue(len(strict_res.alternative_matches) >= 1)
        self.assertEqual(strict_res.alternative_matches[0].id, "faq-acc-001")
        self.assertTrue(len(strict_res.suggested_categories) >= 1)
        self.assertTrue(len(strict_res.follow_up_prompts) >= 1)

    def test_out_of_domain_and_empty_inputs_return_non_dead_end_fallback(self) -> None:
        ood_res = self.matcher.match("How do I bake sourdough bread at home?")
        self.assertFalse(ood_res.matched)
        self.assertEqual(ood_res.confidence_tier, "Low / No Match")
        self.assertEqual(ood_res.fallback_reason, "below_threshold")
        self.assertTrue(len(ood_res.suggested_categories) == 6)
        self.assertTrue(len(ood_res.follow_up_prompts) >= 1)

        for empty_query in ("", "   ", "???!!!...", None, 404):
            with self.subTest(empty_query=empty_query):
                res = self.matcher.match(empty_query)
                self.assertFalse(res.matched)
                self.assertEqual(res.confidence_score, 0.0)
                self.assertEqual(res.confidence_tier, "Low / No Match")
                self.assertEqual(res.fallback_reason, "empty_query")
                self.assertTrue(res.preprocessing["is_empty"])
                self.assertTrue(len(res.suggested_categories) == 6)
                self.assertTrue(len(res.follow_up_prompts) >= 1)

    def test_result_to_dict_is_json_serializable(self) -> None:
        res = self.matcher.match("Can I export my workspace chats as JSON?")
        payload = res.to_dict()
        dumped = json.dumps(payload)
        self.assertIn("confidence_score", dumped)
        self.assertIn("matched_terms", payload)
        self.assertIn("field_scores", payload)


if __name__ == "__main__":
    unittest.main(verbosity=2)
