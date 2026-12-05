"""NLTK-powered text preprocessing module for the FAQ Chatbot.

Designed for real-world user queries containing typos, mixed casing,
contractions, noisy punctuation, extra whitespace, and very short queries.
Uses NLTK's ``word_tokenize``, ``stopwords``, and ``WordNetLemmatizer`` while
preserving crucial question words and key domain terminology.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from difflib import get_close_matches
import json
from pathlib import Path
import re
import string
from typing import Any, Iterable
import unicodedata

import nltk
from nltk.corpus import stopwords, wordnet
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

# Crucial question words that carry user intent and must never be dropped.
QUESTION_WORDS: frozenset[str] = frozenset(
    {"what", "how", "where", "when", "why", "who", "which"}
)

# Negations that flip FAQ troubleshooting or policy intent if removed.
NEGATION_WORDS: frozenset[str] = frozenset({"not", "no", "never", "cannot"})

# Core domain terms, acronyms, and numeric codes preserved regardless of length.
DEFAULT_DOMAIN_TERMS: frozenset[str] = frozenset(
    {
        "2fa",
        "mfa",
        "sso",
        "saml",
        "scim",
        "rbac",
        "api",
        "sdk",
        "rest",
        "ocr",
        "pdf",
        "docx",
        "csv",
        "xlsx",
        "json",
        "md",
        "zip",
        "png",
        "jpg",
        "webp",
        "gdpr",
        "soc2",
        "hipaa",
        "baa",
        "dpa",
        "iso",
        "vat",
        "gst",
        "ein",
        "po",
        "ach",
        "tls",
        "aes",
        "256",
        "hsm",
        "hmac",
        "sha256",
        "429",
        "2xx",
        "vpn",
        "ui",
        "id",
        "faq",
        "sla",
        "utc",
        "eu",
        "us",
        "rpm",
        "32k",
        "128k",
        "v1",
        "pro",
        "ai",
        "novapulse",
    }
)

# High-precision contraction expansions run prior to punctuation removal.
CONTRACTIONS: dict[str, str] = {
    "can't": "cannot",
    "cant": "cannot",
    "won't": "will not",
    "wont": "will not",
    "didn't": "did not",
    "didnt": "did not",
    "don't": "do not",
    "dont": "do not",
    "doesn't": "does not",
    "doesnt": "does not",
    "isn't": "is not",
    "isnt": "is not",
    "aren't": "are not",
    "arent": "are not",
    "wasn't": "was not",
    "wasnt": "was not",
    "weren't": "were not",
    "werent": "were not",
    "haven't": "have not",
    "havent": "have not",
    "hasn't": "has not",
    "hasnt": "has not",
    "hadn't": "had not",
    "hadnt": "had not",
    "couldn't": "could not",
    "couldnt": "could not",
    "shouldn't": "should not",
    "shouldnt": "should not",
    "wouldn't": "would not",
    "wouldnt": "would not",
    "what's": "what is",
    "whats": "what is",
    "where's": "where is",
    "wheres": "where is",
    "when's": "when is",
    "whens": "when is",
    "why's": "why is",
    "whys": "why is",
    "who's": "who is",
    "whos": "who is",
    "how's": "how is",
    "hows": "how is",
    "i'm": "i am",
    "im": "i am",
    "i've": "i have",
    "ive": "i have",
    "i'll": "i will",
    "you're": "you are",
    "youre": "you are",
    "we're": "we are",
    "they're": "they are",
    "it's": "it is",
    "that's": "that is",
    "let's": "let us",
}

# Common real-world typos and chat shorthand in FAQ queries.
COMMON_TYPO_MAP: dict[str, str] = {
    "acount": "account",
    "accnt": "account",
    "acct": "account",
    "pasword": "password",
    "passwrd": "password",
    "passord": "password",
    "pswd": "password",
    "pwd": "password",
    "loging": "login",
    "loggin": "login",
    "signin": "sign in",
    "signup": "sign up",
    "verifcation": "verification",
    "verfy": "verify",
    "recieve": "receive",
    "receve": "receive",
    "authentcation": "authentication",
    "authenitcation": "authentication",
    "subsciption": "subscription",
    "subscripiton": "subscription",
    "subscrption": "subscription",
    "invocie": "invoice",
    "invoce": "invoice",
    "recipt": "receipt",
    "reciept": "receipt",
    "refnud": "refund",
    "refundd": "refund",
    "cancle": "cancel",
    "cancell": "cancel",
    "biiling": "billing",
    "biling": "billing",
    "paymnt": "payment",
    "payemnt": "payment",
    "prcing": "pricing",
    "pricng": "pricing",
    "uplaod": "upload",
    "uplod": "upload",
    "downlaod": "download",
    "donwload": "download",
    "integation": "integration",
    "integraton": "integration",
    "webhoook": "webhook",
    "webhok": "webhook",
    "eror": "error",
    "errr": "error",
    "timout": "timeout",
    "timeot": "timeout",
    "delte": "delete",
    "deleet": "delete",
    "privcy": "privacy",
    "secrity": "security",
    "securty": "security",
    "complaince": "compliance",
    "complince": "compliance",
    "suport": "support",
    "suppport": "support",
    "configur": "configure",
    "wrkspace": "workspace",
    "workspce": "workspace",
    "mesage": "message",
    "messge": "message",
    "langauge": "language",
    "languge": "language",
    "expot": "export",
    "exprt": "export",
    "upgrde": "upgrade",
    "downgrad": "downgrade",
    "halucination": "hallucination",
    "hallucinaton": "hallucination",
    "tocken": "token",
    "tokn": "token",
    "quoat": "quota",
    "qouta": "quota",
    "pls": "please",
    "plz": "please",
    "thx": "thanks",
    "info": "information",
}

_REQUIRED_NLTK_RESOURCES: tuple[tuple[str, str], ...] = (
    ("tokenizers/punkt_tab", "punkt_tab"),
    ("corpora/stopwords", "stopwords"),
    ("corpora/wordnet", "wordnet"),
    ("corpora/omw-1.4", "omw-1.4"),
)

_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_SEPARATORS_RE = re.compile(r"[/\\|_\-]+")
_NON_ALNUM_SPACE_RE = re.compile(r"[^a-z0-9\s]")
_WHITESPACE_RE = re.compile(r"\s+")
_ELONGATED_RE = re.compile(r"([a-z])\1{2,}")
_ALNUM_TOKEN_RE = re.compile(r"^[a-z0-9]+$")


@dataclass(frozen=True)
class PreprocessResult:
    """Structured output from FAQ query preprocessing for matching and UI feedback."""

    raw_text: str
    normalized_text: str
    cleaned_text: str
    tokens: list[str] = field(default_factory=list)
    raw_tokens: list[str] = field(default_factory=list)
    removed_stopwords: list[str] = field(default_factory=list)
    preserved_question_words: list[str] = field(default_factory=list)
    typo_corrections: list[dict[str, str]] = field(default_factory=list)
    is_empty: bool = False
    is_short_query: bool = False
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Convert the preprocessing result into a JSON-serializable dictionary."""
        return asdict(self)


def ensure_nltk_resources(auto_download: bool = False) -> None:
    """Verify required NLTK corpora exist, optionally downloading missing items."""
    module_dir = Path(__file__).resolve().parent
    for local_dir_name in (".nltk_data", "nltk_data"):
        local_dir = module_dir / local_dir_name
        if local_dir.is_dir():
            local_str = str(local_dir)
            if local_str not in nltk.data.path:
                nltk.data.path.insert(0, local_str)

    for resource_path, package_name in _REQUIRED_NLTK_RESOURCES:
        try:
            nltk.data.find(resource_path)
        except LookupError:
            if not auto_download:
                raise
            nltk.download(package_name, quiet=True)


def load_domain_vocabulary_from_kb(kb_path: Path | str) -> set[str]:
    """Extract clean vocabulary tokens from an FAQ JSON knowledge base."""
    path = Path(kb_path)
    if not path.is_file():
        return set()

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return set()

    vocab: set[str] = set()
    for faq in data.get("faqs", []):
        fragments: list[str] = [
            str(faq.get("category", "")),
            str(faq.get("question", "")),
            *[str(p) for p in faq.get("alternative_phrasings", [])],
            *[str(k) for k in faq.get("keywords", [])],
            *[str(t) for t in faq.get("tags", [])],
        ]
        for fragment in fragments:
            cleaned = _SEPARATORS_RE.sub(" ", fragment.lower())
            cleaned = _NON_ALNUM_SPACE_RE.sub(" ", cleaned)
            for word in cleaned.split():
                if len(word) >= 2:
                    vocab.add(word)
    return vocab


class FAQTextPreprocessor:
    """Preprocessor combining NLTK tokenization, stopword filtering, and lemmatization."""

    def __init__(
        self,
        *,
        domain_vocab: Iterable[str] | None = None,
        extra_stopwords: Iterable[str] | None = None,
        preserved_words: Iterable[str] | None = None,
        enable_fuzzy_typos: bool = True,
        auto_download_nltk: bool = True,
    ) -> None:
        ensure_nltk_resources(auto_download=auto_download_nltk)

        self.lemmatizer = WordNetLemmatizer()
        self.enable_fuzzy_typos = enable_fuzzy_typos

        self.preserved_words: set[str] = (
            set(QUESTION_WORDS)
            | set(NEGATION_WORDS)
            | set(DEFAULT_DOMAIN_TERMS)
            | {w.lower().strip() for w in (preserved_words or ()) if w}
        )

        base_stopwords = set(stopwords.words("english"))
        if extra_stopwords:
            base_stopwords.update(w.lower().strip() for w in extra_stopwords if w)
        self.stopwords: set[str] = base_stopwords - self.preserved_words

        self.domain_vocab: set[str] = set(DEFAULT_DOMAIN_TERMS) | set(
            COMMON_TYPO_MAP.values()
        )
        if domain_vocab:
            self.domain_vocab.update(w.lower().strip() for w in domain_vocab if w)

        # Vocabulary candidates eligible for conservative difflib typo correction.
        self._fuzzy_candidates: list[str] = sorted(
            {w for w in self.domain_vocab if len(w) >= 4 and w.isalpha()}
        )

    def preprocess(self, text: Any) -> PreprocessResult:
        """Normalize, tokenize, repair typos, filter stopwords, and lemmatize text."""
        if not isinstance(text, str):
            return PreprocessResult(
                raw_text="" if text is None else str(text),
                normalized_text="",
                cleaned_text="",
                is_empty=True,
                warnings=["non_string_input"],
            )

        if not text.strip():
            return PreprocessResult(
                raw_text=text,
                normalized_text="",
                cleaned_text="",
                is_empty=True,
                warnings=["empty_or_whitespace_input"],
            )

        normalized_text = self._normalize_raw_text(text)
        if not normalized_text:
            return PreprocessResult(
                raw_text=text,
                normalized_text="",
                cleaned_text="",
                is_empty=True,
                warnings=["punctuation_or_noise_only_input"],
            )

        raw_tokens = [
            tok
            for tok in word_tokenize(normalized_text)
            if _ALNUM_TOKEN_RE.match(tok) and tok not in string.punctuation
        ]

        if not raw_tokens:
            return PreprocessResult(
                raw_text=text,
                normalized_text=normalized_text,
                cleaned_text="",
                is_empty=True,
                warnings=["no_valid_tokens_extracted"],
            )

        final_tokens: list[str] = []
        removed_stopwords: list[str] = []
        preserved_question_words: list[str] = []
        typo_corrections: list[dict[str, str]] = []
        seen_corrections: set[tuple[str, str]] = set()

        for raw_token in raw_tokens:
            repaired_tokens = self._repair_token(raw_token)
            if repaired_tokens != [raw_token]:
                replacement = " ".join(repaired_tokens)
                pair = (raw_token, replacement)
                if pair not in seen_corrections:
                    seen_corrections.add(pair)
                    typo_corrections.append(
                        {"original": raw_token, "corrected": replacement}
                    )

            for token in repaired_tokens:
                if token in self.stopwords:
                    removed_stopwords.append(token)
                    continue

                lemma = self._lemmatize_token(token)
                if lemma in self.stopwords and lemma not in self.preserved_words:
                    removed_stopwords.append(token)
                    continue

                # Drop stray 1-character tokens unless explicitly protected (e.g., digits).
                if len(lemma) == 1 and lemma not in self.preserved_words:
                    continue

                final_tokens.append(lemma)
                if lemma in QUESTION_WORDS:
                    preserved_question_words.append(lemma)

        warnings: list[str] = []
        if not final_tokens:
            warnings.append("all_tokens_filtered_as_stopwords")

        cleaned_text = " ".join(final_tokens)
        return PreprocessResult(
            raw_text=text,
            normalized_text=normalized_text,
            cleaned_text=cleaned_text,
            tokens=final_tokens,
            raw_tokens=raw_tokens,
            removed_stopwords=removed_stopwords,
            preserved_question_words=preserved_question_words,
            typo_corrections=typo_corrections,
            is_empty=len(final_tokens) == 0,
            is_short_query=0 < len(final_tokens) <= 2,
            warnings=warnings,
        )

    def _normalize_raw_text(self, text: str) -> str:
        """Lowercase, normalize Unicode, expand contractions, and strip noise."""
        cleaned = unicodedata.normalize("NFKC", text).lower()
        cleaned = cleaned.replace("’", "'").replace("‘", "'").replace("`", "'")
        cleaned = _HTML_TAG_RE.sub(" ", cleaned)
        cleaned = _URL_RE.sub(" ", cleaned)

        # Expand apostrophe contractions and common apostrophe-free variants.
        words = cleaned.split()
        expanded_words = [CONTRACTIONS.get(w.strip(".,!?;:\"'()[]{}"), w) for w in words]
        cleaned = " ".join(expanded_words)

        cleaned = _SEPARATORS_RE.sub(" ", cleaned)
        cleaned = _NON_ALNUM_SPACE_RE.sub(" ", cleaned)
        cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
        return cleaned

    def _repair_token(self, token: str) -> list[str]:
        """Repair common chat typos, elongated letters, and close domain misspellings."""
        if token in COMMON_TYPO_MAP:
            return COMMON_TYPO_MAP[token].split()

        if token in self.preserved_words or token in self.stopwords:
            return [token]

        # Collapse elongated chat spelling such as "slowwww" or "cancellinggg".
        collapsed = _ELONGATED_RE.sub(r"\1\1", token)
        if collapsed != token:
            if collapsed in COMMON_TYPO_MAP:
                return COMMON_TYPO_MAP[collapsed].split()
            if self._is_known_word(collapsed):
                return [collapsed]
            single_collapsed = _ELONGATED_RE.sub(r"\1", token)
            if self._is_known_word(single_collapsed):
                return [single_collapsed]
            token = single_collapsed

        if not self.enable_fuzzy_typos or len(token) < 4 or not token.isalpha():
            return [token]

        if self._is_known_word(token):
            return [token]

        matches = get_close_matches(token, self._fuzzy_candidates, n=1, cutoff=0.82)
        if matches:
            return [matches[0]]

        return [token]

    def _is_known_word(self, token: str) -> bool:
        """Check whether a token exists in domain vocabulary, stopwords, or WordNet."""
        if (
            token in self.domain_vocab
            or token in self.preserved_words
            or token in self.stopwords
        ):
            return True
        return bool(wordnet.synsets(token))

    def _lemmatize_token(self, token: str) -> str:
        """Lemmatize nouns and inflected verbs while protecting domain acronyms."""
        if token in self.preserved_words or not token.isalpha():
            return token

        if token.endswith("s") and token[:-1] in self.preserved_words:
            return token[:-1]

        noun_lemma = self.lemmatizer.lemmatize(token, pos="n")
        if noun_lemma != token:
            return noun_lemma

        # Only apply verb lemmatization for obvious verb inflections so domain
        # nouns like "billing" or "pricing" remain recognizable or map consistently.
        if token.endswith(("ing", "ed")) and len(token) > 4:
            verb_lemma = self.lemmatizer.lemmatize(token, pos="v")
            if verb_lemma != token:
                return verb_lemma

        return token


_DEFAULT_KB_PATH = Path(__file__).resolve().parent / "faq_knowledge_base.json"
_DEFAULT_PREPROCESSOR: FAQTextPreprocessor | None = None


def get_default_preprocessor() -> FAQTextPreprocessor:
    """Return a lazily initialized preprocessor seeded with the FAQ knowledge base."""
    global _DEFAULT_PREPROCESSOR
    if _DEFAULT_PREPROCESSOR is None:
        kb_vocab = load_domain_vocabulary_from_kb(_DEFAULT_KB_PATH)
        _DEFAULT_PREPROCESSOR = FAQTextPreprocessor(domain_vocab=kb_vocab)
    return _DEFAULT_PREPROCESSOR


def preprocess_text(text: Any, *, enable_fuzzy_typos: bool = True) -> PreprocessResult:
    """Preprocess an FAQ query and return cleaned text plus transparent diagnostics.

    Args:
        text: User query or document string (non-strings are handled safely).
        enable_fuzzy_typos: Whether to run conservative close-match typo repair
            against the FAQ domain vocabulary.

    Returns:
        PreprocessResult containing ``cleaned_text``, ``tokens``,
        ``removed_stopwords``, ``preserved_question_words``, ``typo_corrections``,
        and edge-case ``warnings``.
    """
    if enable_fuzzy_typos:
        return get_default_preprocessor().preprocess(text)

    kb_vocab = load_domain_vocabulary_from_kb(_DEFAULT_KB_PATH)
    return FAQTextPreprocessor(
        domain_vocab=kb_vocab, enable_fuzzy_typos=False
    ).preprocess(text)


if __name__ == "__main__":
    sample_inputs: list[Any] = [
        "How do I RESET my forgotten pasword???",
        "   WHAT'S   included in the FREE tier?!  ",
        "Why am I geting HTTP 429 errors on the API??",
        "can't uplaod my scanned PDFs... keeps timing out!!",
        "Where can I downlaod invocie & add VAT id?",
        "2FA",
        "sso",
        "   ",
        "???!!!---...",
        None,
        12345,
    ]

    print("=" * 88)
    print("FAQ Chatbot Text Preprocessing — Sample Input/Output Diagnostics")
    print("=" * 88)
    for item in sample_inputs:
        res = preprocess_text(item)
        print(f"RAW       : {item!r}")
        print(f"CLEANED   : {res.cleaned_text!r}")
        print(f"TOKENS    : {res.tokens}")
        print(
            f"DIAGNOSTIC: q_words={res.preserved_question_words}, "
            f"stopped={res.removed_stopwords}, typos={res.typo_corrections}, "
            f"short={res.is_short_query}, empty={res.is_empty}, warnings={res.warnings}"
        )
        print("-" * 88)
