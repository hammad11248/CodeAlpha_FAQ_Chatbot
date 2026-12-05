"""TF-IDF & cosine-similarity FAQ matching, ranking, and response engine.

Integrates with ``text_preprocessor.preprocess_text`` / ``PreprocessResult`` and
the structured FAQ knowledge base (``faq_knowledge_base.json``) to provide:
- Weighted multi-field TF-IDF indexing (unigrams + bigrams, sublinear TF)
- Reliable short-query and acronym/error-code matching (e.g., 2FA, 429, VAT, SSO)
- Explainable match output (confidence score/tier, overlapping terms, match reason)
- Runner-up alternative matches, related FAQs, and follow-up prompts
- Helpful, non-dead-end fallbacks when similarity is below threshold or empty
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from text_preprocessor import FAQTextPreprocessor, PreprocessResult, load_domain_vocabulary_from_kb

DEFAULT_KB_PATH = Path(__file__).resolve().parent / "faq_knowledge_base.json"
DEFAULT_SIMILARITY_THRESHOLD = 0.22
HIGH_CONFIDENCE_THRESHOLD = 0.55

# Preserved word token pattern ensuring alphanumeric codes like 2fa, 429, v1 stay indexed.
_TOKEN_PATTERN = r"(?u)\b[a-z0-9]+\b"


@dataclass(frozen=True)
class MatchedFAQSummary:
    """Compact summary of the matched FAQ entry for UI display."""

    id: str
    question: str
    category: str
    tags: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class CandidateMatch:
    """Scored candidate FAQ used for alternative matches and fallback suggestions."""

    id: str
    question: str
    category: str
    tags: list[str]
    confidence_score: float
    confidence_tier: str
    matched_terms: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class RelatedFAQSummary:
    """Related FAQ entry resolved from ``related_ids`` or category starters."""

    id: str
    question: str
    category: str


@dataclass(frozen=True)
class FAQMatchResult:
    """Complete, explainable result returned by ``FAQMatcher.match``."""

    matched: bool
    answer: str
    confidence_score: float
    confidence_tier: str
    matched_faq: MatchedFAQSummary | None
    matched_terms: list[str]
    match_reason: str
    field_scores: dict[str, float]
    alternative_matches: list[CandidateMatch]
    follow_up_prompts: list[str]
    related_faqs: list[RelatedFAQSummary]
    suggested_categories: list[dict[str, Any]]
    fallback_reason: str | None
    applied_threshold: float
    category_filter: str | None
    preprocessing: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        """Serialize the match result to a JSON-friendly dictionary."""
        return asdict(self)


@dataclass
class _IndexedFAQ:
    """Precomputed TF-IDF vectors and cleaned text metadata for a single FAQ."""

    raw: dict[str, Any]
    category_id: str
    unified_vec: Any
    question_vec: Any
    alt_vecs: list[Any]
    alt_texts: list[str]
    kw_doc_vec: Any
    kw_phrase_vecs: list[Any]
    tags_vec: Any
    category_vec: Any
    cleaned_question: str
    cleaned_keywords: str
    cleaned_tags: str


def _classify_confidence(score: float, threshold: float) -> str:
    """Map a numeric score in [0, 1] and threshold to a human confidence tier."""
    if score < threshold:
        return "Low / No Match"
    if score >= HIGH_CONFIDENCE_THRESHOLD:
        return "High"
    return "Medium"


def _slugify_category(name: str) -> str:
    """Normalize a category name or ID for forgiving filter matching."""
    return "".join(ch if ch.isalnum() else "-" for ch in name.lower()).strip("-")


class FAQMatcher:
    """Multi-field TF-IDF + cosine-similarity matching engine for the FAQ Chatbot."""

    def __init__(
        self,
        knowledge_base: dict[str, Any] | Path | str = DEFAULT_KB_PATH,
        *,
        similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
        preprocessor: FAQTextPreprocessor | None = None,
    ) -> None:
        if not 0.0 <= similarity_threshold <= 1.0:
            raise ValueError("similarity_threshold must be between 0.0 and 1.0.")

        self.similarity_threshold = float(similarity_threshold)
        self.kb_data = self._load_kb(knowledge_base)
        self.categories: list[dict[str, Any]] = list(self.kb_data.get("categories", []))
        self.faqs: list[dict[str, Any]] = list(self.kb_data.get("faqs", []))
        self.faqs_by_id: dict[str, dict[str, Any]] = {
            faq["id"]: faq for faq in self.faqs if "id" in faq
        }

        if preprocessor is not None:
            self.preprocessor = preprocessor
        else:
            vocab = self._extract_vocab_from_kb(self.kb_data)
            self.preprocessor = FAQTextPreprocessor(domain_vocab=vocab)

        self._category_lookup: dict[str, str] = {}
        for cat in self.categories:
            cat_name = str(cat.get("name", ""))
            cat_id = str(cat.get("id", _slugify_category(cat_name)))
            if cat_name:
                self._category_lookup[cat_name.lower()] = cat_name
                self._category_lookup[cat_id.lower()] = cat_name
                self._category_lookup[_slugify_category(cat_name)] = cat_name
        for faq in self.faqs:
            cat_name = str(faq.get("category", ""))
            if cat_name and cat_name.lower() not in self._category_lookup:
                self._category_lookup[cat_name.lower()] = cat_name
                self._category_lookup[_slugify_category(cat_name)] = cat_name

        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            sublinear_tf=True,
            lowercase=False,  # Preprocessing already normalizes and lowercases cleanly.
            token_pattern=_TOKEN_PATTERN,
        )
        self._indexed_faqs: list[_IndexedFAQ] = []
        self._feature_names: np.ndarray = np.array([])
        self._build_index()

    @staticmethod
    def _load_kb(knowledge_base: dict[str, Any] | Path | str) -> dict[str, Any]:
        if isinstance(knowledge_base, dict):
            return knowledge_base
        path = Path(knowledge_base)
        return json.loads(path.read_text(encoding="utf-8"))

    @staticmethod
    def _extract_vocab_from_kb(kb_data: dict[str, Any]) -> set[str]:
        if DEFAULT_KB_PATH.is_file() and kb_data.get("faqs"):
            vocab = load_domain_vocabulary_from_kb(DEFAULT_KB_PATH)
        else:
            vocab = set()
        for faq in kb_data.get("faqs", []):
            for field_val in (
                faq.get("category", ""),
                faq.get("question", ""),
                *faq.get("alternative_phrasings", []),
                *faq.get("keywords", []),
                *faq.get("tags", []),
            ):
                for token in str(field_val).lower().replace("-", " ").split():
                    cleaned = "".join(c for c in token if c.isalnum())
                    if len(cleaned) >= 2:
                        vocab.add(cleaned)
        return vocab

    def _clean(self, text: str) -> str:
        return self.preprocessor.preprocess(text).cleaned_text

    def _build_index(self) -> None:
        if not self.faqs:
            return

        prepared_rows: list[dict[str, Any]] = []
        unified_corpus: list[str] = []

        for faq in self.faqs:
            q_clean = self._clean(str(faq.get("question", "")))
            alt_raw = [str(p) for p in faq.get("alternative_phrasings", [])]
            alt_clean_list = [self._clean(p) for p in alt_raw if self._clean(p)]
            kw_raw = [str(k) for k in faq.get("keywords", [])]
            kw_clean_list = [self._clean(k) for k in kw_raw if self._clean(k)]
            tags_raw = [str(t) for t in faq.get("tags", [])]
            tags_clean = self._clean(" ".join(tags_raw))
            cat_clean = self._clean(str(faq.get("category", "")))

            kw_doc = " ".join(kw_clean_list)
            unified_parts = [
                part
                for part in (
                    q_clean,
                    " ".join(alt_clean_list),
                    kw_doc,
                    tags_clean,
                    cat_clean,
                )
                if part
            ]

            unified_text = " ".join(unified_parts).strip() or q_clean or "faq"
            unified_corpus.append(unified_text)
            prepared_rows.append(
                {
                    "faq": faq,
                    "q_clean": q_clean,
                    "alt_raw": alt_raw,
                    "alt_clean_list": alt_clean_list,
                    "kw_doc": kw_doc,
                    "kw_clean_list": kw_clean_list,
                    "tags_clean": tags_clean,
                    "cat_clean": cat_clean,
                    "unified_text": unified_text,
                }
            )

        unified_matrix = self.vectorizer.fit_transform(unified_corpus)
        self._feature_names = self.vectorizer.get_feature_names_out()

        for idx, row in enumerate(prepared_rows):
            faq = row["faq"]
            cat_name = str(faq.get("category", ""))
            alt_vecs = (
                [self.vectorizer.transform([t]) for t in row["alt_clean_list"]]
                if row["alt_clean_list"]
                else []
            )
            kw_phrase_vecs = (
                [self.vectorizer.transform([k]) for k in row["kw_clean_list"]]
                if row["kw_clean_list"]
                else []
            )
            self._indexed_faqs.append(
                _IndexedFAQ(
                    raw=faq,
                    category_id=_slugify_category(cat_name),
                    unified_vec=unified_matrix[idx],
                    question_vec=self.vectorizer.transform([row["q_clean"]]),
                    alt_vecs=alt_vecs,
                    alt_texts=row["alt_raw"],
                    kw_doc_vec=self.vectorizer.transform([row["kw_doc"]]),
                    kw_phrase_vecs=kw_phrase_vecs,
                    tags_vec=self.vectorizer.transform([row["tags_clean"]]),
                    category_vec=self.vectorizer.transform([row["cat_clean"]]),
                    cleaned_question=row["q_clean"],
                    cleaned_keywords=row["kw_doc"],
                    cleaned_tags=row["tags_clean"],
                )
            )

    def match(
        self,
        query: Any,
        *,
        similarity_threshold: float | None = None,
        category_filter: str | None = None,
        top_alternatives: int = 3,
    ) -> FAQMatchResult:
        """Rank FAQ entries for ``query`` and return an explainable match or fallback."""
        threshold = (
            self.similarity_threshold
            if similarity_threshold is None
            else float(similarity_threshold)
        )
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("similarity_threshold must be between 0.0 and 1.0.")

        prep = self.preprocessor.preprocess(query)
        resolved_category = self._resolve_category_filter(category_filter)

        if category_filter is not None and resolved_category is None:
            return self._build_fallback_result(
                prep=prep,
                threshold=threshold,
                category_filter=category_filter,
                fallback_reason="unknown_category_filter",
                candidates=[],
                message=(
                    f"I couldn't find a topic category matching '{category_filter}'. "
                    "Please choose one of the supported topic categories below or clear the filter."
                ),
            )

        if prep.is_empty or not self._indexed_faqs:
            return self._build_fallback_result(
                prep=prep,
                threshold=threshold,
                category_filter=resolved_category,
                fallback_reason="empty_query",
                candidates=[],
                message=(
                    "It looks like your question didn't contain searchable keywords yet. "
                    "Try asking in a few words (for example, 'reset password' or 'API 429') "
                    "or pick a starter topic below."
                ),
            )

        eligible_items = [
            item
            for item in self._indexed_faqs
            if resolved_category is None
            or item.raw.get("category", "").lower() == resolved_category.lower()
        ]
        if not eligible_items:
            return self._build_fallback_result(
                prep=prep,
                threshold=threshold,
                category_filter=resolved_category,
                fallback_reason="no_entries_in_category",
                candidates=[],
                message=(
                    f"There are currently no FAQ entries under '{resolved_category}'. "
                    "Try clearing the category filter or choosing another topic below."
                ),
            )

        q_vec = self.vectorizer.transform([prep.cleaned_text])
        scored_entries: list[dict[str, Any]] = []

        for item in eligible_items:
            score_info = self._score_entry(q_vec, prep, item)
            scored_entries.append({"item": item, **score_info})

        scored_entries.sort(key=lambda entry: entry["score"], reverse=True)

        best = scored_entries[0]
        best_score = round(best["score"], 4)
        tier = _classify_confidence(best_score, threshold)

        if best_score < threshold:
            # Show up to `top_alternatives` runners-up that had non-trivial term overlap.
            slight_candidates = [
                self._to_candidate(entry, threshold)
                for entry in scored_entries[:top_alternatives]
                if entry["score"] >= 0.05
            ]
            return self._build_fallback_result(
                prep=prep,
                threshold=threshold,
                category_filter=resolved_category,
                fallback_reason="below_threshold",
                candidates=slight_candidates,
                best_terms=best["matched_terms"],
                message=self._build_below_threshold_message(
                    resolved_category=resolved_category,
                    has_alternatives=bool(slight_candidates),
                ),
            )

        best_item: _IndexedFAQ = best["item"]
        best_raw = best_item.raw
        alternatives = [
            self._to_candidate(entry, threshold)
            for entry in scored_entries[1 : 1 + top_alternatives]
            if entry["score"] >= 0.05
        ]
        related_faqs = self._resolve_related_faqs(best_raw.get("related_ids", []))
        match_reason = self._build_match_reason(
            faq=best_raw,
            field_scores=best["field_scores"],
            matched_terms=best["matched_terms"],
            best_alt_phrasing=best["best_alt_phrasing"],
            prep=prep,
        )

        return FAQMatchResult(
            matched=True,
            answer=str(best_raw.get("answer", "")),
            confidence_score=best_score,
            confidence_tier=tier,
            matched_faq=MatchedFAQSummary(
                id=str(best_raw.get("id", "")),
                question=str(best_raw.get("question", "")),
                category=str(best_raw.get("category", "")),
                tags=list(best_raw.get("tags", [])),
            ),
            matched_terms=best["matched_terms"],
            match_reason=match_reason,
            field_scores=best["field_scores"],
            alternative_matches=alternatives,
            follow_up_prompts=list(best_raw.get("follow_up_prompts", [])),
            related_faqs=related_faqs,
            suggested_categories=self._build_suggested_categories(
                active_category=str(best_raw.get("category", ""))
            ),
            fallback_reason=None,
            applied_threshold=threshold,
            category_filter=resolved_category,
            preprocessing=prep.to_dict(),
        )

    def _resolve_category_filter(self, category_filter: str | None) -> str | None:
        if category_filter is None or not str(category_filter).strip():
            return None
        key = str(category_filter).strip().lower()
        return self._category_lookup.get(
            key, self._category_lookup.get(_slugify_category(key))
        )

    def _score_entry(
        self, q_vec: Any, prep: PreprocessResult, item: _IndexedFAQ
    ) -> dict[str, Any]:
        s_unified = float(cosine_similarity(q_vec, item.unified_vec)[0, 0])
        s_question = float(cosine_similarity(q_vec, item.question_vec)[0, 0])

        best_alt_score = 0.0
        best_alt_phrasing: str | None = None
        for idx, alt_vec in enumerate(item.alt_vecs):
            alt_sim = float(cosine_similarity(q_vec, alt_vec)[0, 0])
            if alt_sim > best_alt_score:
                best_alt_score = alt_sim
                best_alt_phrasing = item.alt_texts[idx]

        s_kw_doc = float(cosine_similarity(q_vec, item.kw_doc_vec)[0, 0])
        s_kw_phrase = (
            max(float(cosine_similarity(q_vec, kv)[0, 0]) for kv in item.kw_phrase_vecs)
            if item.kw_phrase_vecs
            else 0.0
        )
        s_keywords = 0.55 * s_kw_doc + 0.45 * s_kw_phrase
        s_tags = float(cosine_similarity(q_vec, item.tags_vec)[0, 0])
        s_category = float(cosine_similarity(q_vec, item.category_vec)[0, 0])

        # Exact tag or keyword token hit supports terse acronym/code queries (2fa, 429, vat, sso).
        query_token_set = set(prep.tokens)
        tag_tokens = set(item.cleaned_tags.split())
        kw_tokens = set(item.cleaned_keywords.split())
        exact_tag_or_kw_hit = bool(query_token_set & (tag_tokens | kw_tokens))

        if prep.is_short_query:
            exact_bonus = 0.15 if exact_tag_or_kw_hit else 0.0
            combined = (
                0.22 * s_unified
                + 0.28 * max(s_question, best_alt_score)
                + 0.30 * max(s_kw_phrase, s_keywords)
                + 0.15 * s_tags
                + 0.05 * s_category
                + exact_bonus
            )
        else:
            field_blend = (
                0.34 * s_question
                + 0.28 * best_alt_score
                + 0.22 * s_keywords
                + 0.10 * s_tags
                + 0.06 * s_category
            )
            best_channel = max(s_question, best_alt_score, s_unified)
            combined = 0.50 * best_channel + 0.30 * field_blend + 0.20 * s_unified

        clamped = float(min(1.0, max(0.0, combined)))
        matched_terms = self._extract_matched_terms(q_vec, item.unified_vec)

        return {
            "score": clamped,
            "matched_terms": matched_terms,
            "best_alt_phrasing": best_alt_phrasing if best_alt_score >= 0.25 else None,
            "field_scores": {
                "unified": round(s_unified, 4),
                "question": round(s_question, 4),
                "alternative_phrasings": round(best_alt_score, 4),
                "keywords": round(s_keywords, 4),
                "tags": round(s_tags, 4),
                "category": round(s_category, 4),
            },
        }

    def _extract_matched_terms(
        self, q_vec: Any, doc_vec: Any, limit: int = 8
    ) -> list[str]:
        """Return overlapping TF-IDF unigrams/bigrams ranked by joint TF-IDF weight."""
        product = q_vec.multiply(doc_vec)
        if product.nnz == 0:
            return []

        indices = product.indices
        weights = product.data
        ranked = sorted(
            zip(indices, weights), key=lambda pair: float(pair[1]), reverse=True
        )
        return [str(self._feature_names[idx]) for idx, _ in ranked[:limit]]

    def _to_candidate(self, entry: dict[str, Any], threshold: float) -> CandidateMatch:
        raw = entry["item"].raw
        score = round(float(entry["score"]), 4)
        return CandidateMatch(
            id=str(raw.get("id", "")),
            question=str(raw.get("question", "")),
            category=str(raw.get("category", "")),
            tags=list(raw.get("tags", [])),
            confidence_score=score,
            confidence_tier=_classify_confidence(score, threshold),
            matched_terms=list(entry["matched_terms"]),
        )

    def _resolve_related_faqs(self, related_ids: list[str]) -> list[RelatedFAQSummary]:
        results: list[RelatedFAQSummary] = []
        for faq_id in related_ids:
            faq = self.faqs_by_id.get(faq_id)
            if faq:
                results.append(
                    RelatedFAQSummary(
                        id=str(faq.get("id", "")),
                        question=str(faq.get("question", "")),
                        category=str(faq.get("category", "")),
                    )
                )
        return results

    def _build_suggested_categories(
        self, *, active_category: str | None = None
    ) -> list[dict[str, Any]]:
        suggestions: list[dict[str, Any]] = []
        for cat in self.categories:
            cat_name = str(cat.get("name", ""))
            if active_category and cat_name == active_category:
                continue
            starter_ids = list(cat.get("starter_question_ids", []))
            starters = [
                {
                    "id": faq_id,
                    "question": self.faqs_by_id[faq_id]["question"],
                }
                for faq_id in starter_ids
                if faq_id in self.faqs_by_id
            ]
            suggestions.append(
                {
                    "id": cat.get("id", _slugify_category(cat_name)),
                    "name": cat_name,
                    "description": cat.get("description", ""),
                    "starter_questions": starters,
                }
            )
        return suggestions

    @staticmethod
    def _build_match_reason(
        *,
        faq: dict[str, Any],
        field_scores: dict[str, float],
        matched_terms: list[str],
        best_alt_phrasing: str | None,
        prep: PreprocessResult,
    ) -> str:
        ranked_fields = sorted(
            (
                (label, score)
                for label, score in (
                    ("question", field_scores["question"]),
                    ("alternative phrasing", field_scores["alternative_phrasings"]),
                    ("keywords", field_scores["keywords"]),
                    ("tags", field_scores["tags"]),
                    ("category", field_scores["category"]),
                )
                if score > 0.05
            ),
            key=lambda item: item[1],
            reverse=True,
        )
        strong_fields = ", ".join(name for name, _ in ranked_fields[:3]) or "topic index"
        parts = [f"Matched '{faq.get('category', '')}' primarily via {strong_fields}"]
        if matched_terms:
            parts.append(f"overlapping terms: {', '.join(matched_terms[:5])}")
        if best_alt_phrasing:
            parts.append(f"close phrasing: \"{best_alt_phrasing}\"")
        if prep.typo_corrections:
            fixes = ", ".join(
                f"{c['original']} → {c['corrected']}" for c in prep.typo_corrections
            )
            parts.append(f"typo normalization: {fixes}")
        return " | ".join(parts)

    @staticmethod
    def _build_below_threshold_message(
        *, resolved_category: str | None, has_alternatives: bool
    ) -> str:
        scope = f" within '{resolved_category}'" if resolved_category else ""
        if has_alternatives:
            return (
                f"I didn't find a high-confidence match{scope}, so I didn't want to guess. "
                "Here are the closest related FAQs based on your keywords, along with topic categories to explore."
            )
        return (
            f"I couldn't find an FAQ matching your question{scope}. "
            "Try rephrasing with product keywords (such as 'billing', '2FA', 'PDF upload', or 'API key') "
            "or choose one of the categories and starter questions below."
        )

    def _build_fallback_result(
        self,
        *,
        prep: PreprocessResult,
        threshold: float,
        category_filter: str | None,
        fallback_reason: str,
        candidates: list[CandidateMatch],
        message: str,
        best_terms: list[str] | None = None,
    ) -> FAQMatchResult:
        suggested_categories = self._build_suggested_categories()
        starter_prompts: list[str] = []
        for cat in suggested_categories:
            if category_filter and cat["name"].lower() != category_filter.lower():
                continue
            for starter in cat["starter_questions"][:1]:
                starter_prompts.append(starter["question"])
        if not starter_prompts:
            for cat in suggested_categories[:3]:
                for starter in cat["starter_questions"][:1]:
                    starter_prompts.append(starter["question"])

        related_starters = [
            RelatedFAQSummary(
                id=c.id,
                question=c.question,
                category=c.category,
            )
            for c in candidates
        ]

        reason_detail = (
            f"No match met threshold {threshold:.2f} ({fallback_reason})"
            + (f"; partial overlap on {', '.join(best_terms[:4])}" if best_terms else "")
        )

        return FAQMatchResult(
            matched=False,
            answer=message,
            confidence_score=0.0 if not candidates else candidates[0].confidence_score,
            confidence_tier="Low / No Match",
            matched_faq=None,
            matched_terms=best_terms or [],
            match_reason=reason_detail,
            field_scores={},
            alternative_matches=candidates,
            follow_up_prompts=starter_prompts[:4],
            related_faqs=related_starters,
            suggested_categories=suggested_categories,
            fallback_reason=fallback_reason,
            applied_threshold=threshold,
            category_filter=category_filter,
            preprocessing=prep.to_dict(),
        )


def _run_cli_verification() -> None:
    """Run a realistic CLI verification suite demonstrating scoring & fallback behavior."""
    matcher = FAQMatcher()
    test_queries: list[tuple[str, str, str | None]] = [
        ("Exact Question", "How do I reset a forgotten password or regain access to my account?", None),
        ("Rephrased Query", "I didn't get my verification code after signing up", None),
        ("Typo Query", "Where can I downlaod invocie & add VAT id?", None),
        ("Short Acronym", "2FA", None),
        ("Short Error Code", "429", None),
        ("Ambiguous Multi-Topic", "cancel subscription and delete all my data", None),
        ("Category Filtered", "how do I update my card?", "Billing & Subscriptions"),
        ("Out-of-Domain Fallback", "How do I bake sourdough bread at home?", None),
        ("Empty / Noisy Input", "???   !!!", None),
    ]

    print("=" * 92)
    print("NovaPulse FAQ Matcher — CLI Verification (TF-IDF + Cosine Similarity)")
    print(f"Threshold: {matcher.similarity_threshold} | Indexed FAQs: {len(matcher.faqs)}")
    print("=" * 92)
    for label, query, cat in test_queries:
        res = matcher.match(query, category_filter=cat)
        print(f"[{label}] Query: {query!r}" + (f" (filter={cat!r})" if cat else ""))
        print(
            f"  Matched={res.matched} | Score={res.confidence_score:.4f} "
            f"| Tier={res.confidence_tier}"
        )
        if res.matched_faq:
            print(f"  FAQ: [{res.matched_faq.id}] ({res.matched_faq.category}) {res.matched_faq.question}")
        print(f"  Reason: {res.match_reason}")
        if res.alternative_matches:
            alts = ", ".join(
                f"{a.id} ({a.confidence_score:.2f})" for a in res.alternative_matches
            )
            print(f"  Alternatives: {alts}")
        if not res.matched:
            print(f"  Fallback ({res.fallback_reason}): {res.answer}")
            print(f"  Suggested Starters: {res.follow_up_prompts}")
        print("-" * 92)


if __name__ == "__main__":
    _run_cli_verification()
