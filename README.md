# CodeAlpha_FAQ_Chatbot

[![Tests](https://github.com/hammad11248/CodeAlpha_FAQ_Chatbot/actions/workflows/tests.yml/badge.svg)](https://github.com/hammad11248/CodeAlpha_FAQ_Chatbot/actions/workflows/tests.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

An interactive AI FAQ chatbot built with **NLTK**, **scikit-learn (TF-IDF + cosine similarity)**, and **Streamlit**. Designed around Human-Computer Interaction (HCI) principles for explainable retrieval, typo resilience, short acronym/code support, and non-dead-end fallback recovery.

---

## Key Features

- **Structured Knowledge Base (`faq_knowledge_base.json`)**:
  - `30` curated Q&A entries organized into `6` topic categories (`Account & Access`, `Billing & Subscriptions`, `Features & Usage`, `Integrations & API`, `Troubleshooting & Performance`, `Privacy, Security & Compliance`).
  - Each entry carries `id`, `category`, `question`, `alternative_phrasings`, `answer` (with built-in next steps), `keywords`, `tags`, `related_ids`, and `follow_up_prompts`.
- **NLTK Text Preprocessing (`text_preprocessor.py`)**:
  - Uses `word_tokenize`, English `stopwords`, and `WordNetLemmatizer`.
  - Preserves crucial question words (`what`, `how`, `where`, `when`, `why`, `who`, `which`), negations (`not`, `no`, `never`, `cannot`), and domain terms (`2fa`, `429`, `sso`, `vat`, `gdpr`, `api`).
  - Repairs common chat typos (`pasword` → `password`, `invocie` → `invoice`, `slowwww` → `slow`), expands contractions, and handles empty/noisy/non-string inputs without throwing.
- **Weighted Multi-Field TF-IDF Matching Engine (`faq_matcher.py`)**:
  - Uses `TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)` across `question`, `alternative_phrasings`, `keywords`, `tags`, and `category`.
  - Returns confidence score (`0.0–1.0`), confidence tier (`High`, `Medium`, `Low / No Match`), matched terms, human-readable `match_reason`, field-level scores, runner-up `alternative_matches`, `related_faqs`, and `follow_up_prompts`.
  - Supports configurable `similarity_threshold` (default `0.22`) and `category_filter`.
- **HCI-First Streamlit Chat UI (`app.py`)**:
  - `@st.cache_resource` cached matcher, native `st.chat_message` and `st.chat_input`.
  - Live system status header (`Indexed FAQs`, `Active similarity threshold`, `Active category filter`) and confidence badges.
  - Topic pills (`Explore by topic`), category-grouped starter chips, clickable follow-ups/related questions, sidebar `Knowledge base explorer`, and `Show match transparency` diagnostics.

---

## Architecture

```text
User Query
   │
   ▼
text_preprocessor.py (NLTK word_tokenize, stopwords, WordNetLemmatizer, typo repair)
   │  PreprocessResult (cleaned_text, tokens, typo_corrections, warnings)
   ▼
faq_matcher.py (scikit-learn TfidfVectorizer 1-2 ngrams + multi-field cosine similarity)
   │  FAQMatchResult (confidence_score, tier, matched_terms, alternatives, fallback)
   ▼
app.py (Streamlit Chat UI: badges, follow-up chips, transparency panel, KB explorer)
```

---

## Project Structure

```text
├── .github/workflows/tests.yml   # GitHub Actions CI test pipeline
├── .streamlit/config.toml        # Clean Streamlit light theme settings
├── .gitignore
├── LICENSE                       # MIT License
├── README.md
├── app.py                        # Interactive Streamlit chat UI
├── faq_knowledge_base.json       # 30-entry structured FAQ knowledge base
├── faq_matcher.py                # TF-IDF & cosine-similarity matching engine + CLI demo
├── requirements.txt              # Python dependencies (nltk, scikit-learn, streamlit)
├── text_preprocessor.py          # NLTK preprocessing & diagnostics module
├── test_app.py                   # Streamlit AppTest end-to-end UI tests
├── test_faq_matcher.py           # Matching engine unit tests
└── test_text_preprocessor.py     # Preprocessing unit tests
```

---

## Quickstart

### 1. Clone the repository

```bash
git clone https://github.com/hammad11248/CodeAlpha_FAQ_Chatbot.git
cd CodeAlpha_FAQ_Chatbot
```

### 2. Create a virtual environment and install dependencies

```bash
python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 3. Download NLTK corpora (optional—also auto-downloads on first run)

```bash
python -m nltk.downloader punkt_tab stopwords wordnet omw-1.4
```

### 4. Launch the Streamlit app

```bash
streamlit run app.py
```

---

## CLI Verification & Running Tests

Run the standalone preprocessing diagnostics:

```bash
python text_preprocessor.py
```

Run the TF-IDF matching CLI verification suite:

```bash
python faq_matcher.py
```

Run all unit and Streamlit UI tests (`20` tests across `test_text_preprocessor.py`, `test_faq_matcher.py`, and `test_app.py`):

```bash
python -m unittest discover -v
```

---

## Author

- **GitHub**: [@hammad11248](https://github.com/hammad11248)

## License

This project is licensed under the [MIT License](LICENSE).
