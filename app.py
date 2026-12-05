"""Interactive Streamlit chat UI for the NovaPulse AI FAQ Chatbot.

Follows core Human-Computer Interaction (HCI) principles:
- Visibility of system status (KB size, active threshold, filter, confidence badges)
- Recognition over recall (topic pills, starter chips, follow-up & related question buttons)
- User control, freedom & transparency (sidebar controls, match breakdown, KB explorer)
- Error prevention & helpful recovery (non-dead-end fallbacks with clickable alternatives)
"""

from __future__ import annotations

from typing import Any

import streamlit as st

from faq_matcher import DEFAULT_SIMILARITY_THRESHOLD, FAQMatcher

st.set_page_config(
    page_title="NovaPulse FAQ assistant",
    page_icon="💬",
    layout="wide",
    initial_sidebar_state="expanded",
)

_CONFIDENCE_COLORS: dict[str, str] = {
    "High": "green",
    "Medium": "orange",
    "Low / No Match": "red",
}

_FIELD_LABELS: dict[str, str] = {
    "question": "Question text",
    "alternative_phrasings": "Alternative phrasings",
    "keywords": "Keywords",
    "tags": "Tags",
    "category": "Category",
    "unified": "Combined index",
}


@st.cache_resource(show_spinner="Loading FAQ knowledge base...")
def load_matcher() -> FAQMatcher:
    """Initialize and cache the TF-IDF FAQ matcher for snappy interactions."""
    return FAQMatcher(similarity_threshold=DEFAULT_SIMILARITY_THRESHOLD)


def init_session_state() -> None:
    """Ensure required Streamlit session state keys exist."""
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "pending_query" not in st.session_state:
        st.session_state.pending_query = None
    if "starter_topic_filter" not in st.session_state:
        st.session_state.starter_topic_filter = "All topics"


def queue_query(query: str) -> None:
    """Queue a question triggered by a chip, button, or explorer action."""
    st.session_state.pending_query = query


def clear_conversation() -> None:
    """Reset the chat transcript and any queued prompt."""
    st.session_state.messages = []
    st.session_state.pending_query = None


def render_header_status(
    matcher: FAQMatcher,
    *,
    threshold: float,
    selected_category: str | None,
) -> None:
    """Display title and live workspace/knowledge base status indicators."""
    st.title("NovaPulse FAQ assistant")
    st.caption(
        "Ask product, billing, account, API, or privacy questions in plain language—"
        "typos, shorthand, and acronyms are handled automatically."
    )

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Indexed FAQs", f"{len(matcher.faqs)} entries")
    with col2:
        st.metric("Active similarity threshold", f"{threshold:.2f}")
    with col3:
        st.metric("Active category filter", selected_category or "All categories")


def render_sidebar(matcher: FAQMatcher) -> tuple[float, str | None, bool]:
    """Render user controls, match transparency toggle, and KB explorer."""
    with st.sidebar:
        st.header("Controls")

        if st.button("Clear conversation", width="stretch", icon="🗑️"):
            clear_conversation()
            st.rerun()

        st.divider()

        threshold = st.slider(
            "Similarity threshold",
            min_value=0.05,
            max_value=0.75,
            value=DEFAULT_SIMILARITY_THRESHOLD,
            step=0.01,
            help=(
                "Minimum TF-IDF cosine score required to accept an answer. "
                "Lower values increase recall; higher values enforce stricter precision."
            ),
        )

        category_names = [str(cat["name"]) for cat in matcher.categories]
        category_choice = st.selectbox(
            "Category filter",
            options=["All categories", *category_names],
            index=0,
            help="Optionally restrict matching to a single FAQ topic category.",
        )
        selected_category = (
            None if category_choice == "All categories" else category_choice
        )

        show_transparency = st.toggle(
            "Show match transparency",
            value=True,
            help=(
                "Display matched terms, why an answer was chosen, field similarity "
                "scores, typo repairs, and alternative matches."
            ),
        )

        st.divider()
        render_knowledge_base_explorer(matcher)

    return threshold, selected_category, show_transparency


def render_knowledge_base_explorer(matcher: FAQMatcher) -> None:
    """Allow users to browse categories and FAQs directly from the sidebar."""
    with st.expander("Knowledge base explorer", expanded=False):
        category_names = [str(cat["name"]) for cat in matcher.categories]
        browse_category = st.selectbox(
            "Browse category",
            options=["All categories", *category_names],
            key="kb_explorer_category",
        )

        filtered_faqs = [
            faq
            for faq in matcher.faqs
            if browse_category == "All categories"
            or faq.get("category") == browse_category
        ]
        st.caption(f"Showing {len(filtered_faqs)} FAQ entries")

        for faq in filtered_faqs:
            faq_id = str(faq["id"])
            with st.container(border=True):
                st.markdown(f"**{faq['question']}**")
                st.caption(f"{faq['category']} · `{faq_id}`")
                if faq.get("tags"):
                    st.caption("Tags: " + ", ".join(f"`{t}`" for t in faq["tags"]))
                if st.button(
                    "Ask this question",
                    key=f"explorer_ask_{faq_id}",
                    width="stretch",
                ):
                    queue_query(str(faq["question"]))
                    st.rerun()


def render_starter_area(
    matcher: FAQMatcher,
    *,
    selected_category: str | None,
    compact: bool = False,
) -> None:
    """Render clickable topic pills and category-grouped starter question chips."""
    faqs_by_id = matcher.faqs_by_id
    categories = matcher.categories

    if selected_category:
        visible_categories = [
            cat for cat in categories if cat["name"] == selected_category
        ]
    else:
        topic_options = ["All topics", *[str(cat["name"]) for cat in categories]]
        chosen_topic = st.pills(
            "Explore by topic",
            options=topic_options,
            selection_mode="single",
            default="All topics",
            key="topic_explorer_pills" if not compact else "topic_explorer_pills_compact",
        )
        if chosen_topic and chosen_topic != "All topics":
            visible_categories = [
                cat for cat in categories if cat["name"] == chosen_topic
            ]
        else:
            visible_categories = categories

    for cat in visible_categories:
        cat_name = str(cat["name"])
        starter_ids = [
            fid for fid in cat.get("starter_question_ids", []) if fid in faqs_by_id
        ]
        if not starter_ids:
            continue

        st.markdown(f"**{cat_name}** — {cat.get('description', '')}")
        cols = st.columns(len(starter_ids))
        for col, faq_id in zip(cols, starter_ids):
            question_text = str(faqs_by_id[faq_id]["question"])
            with col:
                if st.button(
                    question_text,
                    key=f"starter_{'compact_' if compact else ''}{cat['id']}_{faq_id}",
                    width="stretch",
                ):
                    queue_query(question_text)
                    st.rerun()


def render_confidence_header(result: dict[str, Any]) -> None:
    """Render status badge, similarity score, and category label on an answer."""
    tier = str(result.get("confidence_tier", "Low / No Match"))
    score = float(result.get("confidence_score", 0.0))
    badge_color = _CONFIDENCE_COLORS.get(tier, "gray")
    matched_faq = result.get("matched_faq")

    header_cols = st.columns([2, 2, 4])
    with header_cols[0]:
        st.badge(f"{tier} confidence", color=badge_color)
    with header_cols[1]:
        st.caption(f"Similarity score: **{score:.2f}** (threshold {result.get('applied_threshold', 0.22):.2f})")
    with header_cols[2]:
        if matched_faq:
            st.caption(
                f"Topic: **{matched_faq['category']}** · ID `{matched_faq['id']}`"
            )
        elif result.get("category_filter"):
            st.caption(f"Filtered by: **{result['category_filter']}**")


def render_transparency_panel(
    result: dict[str, Any],
    *,
    message_idx: int,
) -> None:
    """Render explainable matching diagnostics and alternative candidates."""
    with st.expander("Match transparency & diagnostics", expanded=False):
        st.markdown(f"**Why this result was returned:** {result.get('match_reason', '')}")

        prep = result.get("preprocessing", {})
        typo_fixes = prep.get("typo_corrections", [])
        if typo_fixes:
            fixes_text = ", ".join(
                f"`{item['original']}` → `{item['corrected']}`"
                for item in typo_fixes
            )
            st.info(f"Typo normalization applied: {fixes_text}")

        matched_terms = result.get("matched_terms", [])
        if matched_terms:
            st.markdown(
                "**Matched terms:** " + ", ".join(f"`{term}`" for term in matched_terms)
            )

        cleaned_query = prep.get("cleaned_text", "")
        tokens = prep.get("tokens", [])
        st.caption(
            f"Preprocessed query: `{cleaned_query or '(empty)'}` · Extracted tokens: `{tokens}`"
        )

        field_scores = result.get("field_scores", {})
        if field_scores:
            st.markdown("**Field similarity breakdown**")
            score_cols = st.columns(3)
            items = [
                (key, val)
                for key, val in field_scores.items()
                if key in _FIELD_LABELS
            ]
            for idx, (field_key, score_val) in enumerate(items):
                with score_cols[idx % 3]:
                    st.caption(f"{_FIELD_LABELS[field_key]}: **{score_val:.2f}**")
                    st.progress(min(1.0, max(0.0, float(score_val))))

        alternatives = result.get("alternative_matches", [])
        if alternatives:
            st.markdown("**Alternative matches**")
            for alt_idx, alt in enumerate(alternatives):
                alt_cols = st.columns([5, 2])
                with alt_cols[0]:
                    st.caption(
                        f"**{alt['question']}** ({alt['category']} · score {alt['confidence_score']:.2f})"
                    )
                with alt_cols[1]:
                    if st.button(
                        "Ask instead",
                        key=f"alt_{message_idx}_{alt_idx}_{alt['id']}",
                        width="stretch",
                    ):
                        queue_query(str(alt["question"]))
                        st.rerun()


def render_follow_up_actions(
    result: dict[str, Any],
    *,
    message_idx: int,
) -> None:
    """Render clickable recovery options, follow-up prompts, and related FAQs."""
    matched = bool(result.get("matched"))
    alternatives = result.get("alternative_matches", [])
    follow_ups = result.get("follow_up_prompts", [])
    related_faqs = result.get("related_faqs", [])

    if not matched and alternatives:
        st.markdown("**Did you mean one of these?**")
        alt_cols = st.columns(len(alternatives))
        for idx, alt in enumerate(alternatives):
            with alt_cols[idx]:
                label = f"{alt['question']} ({alt['confidence_score']:.2f})"
                if st.button(
                    label,
                    key=f"fallback_alt_{message_idx}_{idx}_{alt['id']}",
                    width="stretch",
                ):
                    queue_query(str(alt["question"]))
                    st.rerun()

    if follow_ups:
        heading = "Suggested follow-ups" if matched else "Try a starter question"
        st.markdown(f"**{heading}**")
        cols = st.columns(min(3, len(follow_ups)))
        for idx, prompt in enumerate(follow_ups[:3]):
            with cols[idx % len(cols)]:
                if st.button(
                    prompt,
                    key=f"followup_{message_idx}_{idx}",
                    width="stretch",
                ):
                    queue_query(str(prompt))
                    st.rerun()

    if matched and related_faqs:
        st.markdown("**Related questions**")
        rel_cols = st.columns(min(3, len(related_faqs)))
        for idx, rel in enumerate(related_faqs[:3]):
            with rel_cols[idx % len(rel_cols)]:
                if st.button(
                    f"{rel['question']}",
                    key=f"related_{message_idx}_{idx}_{rel['id']}",
                    width="stretch",
                ):
                    queue_query(str(rel["question"]))
                    st.rerun()

    if not matched:
        suggested_cats = result.get("suggested_categories", [])
        cats_with_starters = [
            cat for cat in suggested_cats if cat.get("starter_questions")
        ]
        if cats_with_starters:
            st.markdown("**Explore a topic category**")
            cat_cols = st.columns(min(3, len(cats_with_starters)))
            for idx, cat in enumerate(cats_with_starters):
                starter_q = str(cat["starter_questions"][0]["question"])
                with cat_cols[idx % len(cat_cols)]:
                    if st.button(
                        str(cat["name"]),
                        key=f"fallback_cat_{message_idx}_{idx}_{cat['id']}",
                        help=f"Ask: {starter_q}",
                        width="stretch",
                    ):
                        queue_query(starter_q)
                        st.rerun()


def render_assistant_message(
    result: dict[str, Any],
    *,
    message_idx: int,
    show_transparency: bool,
    is_latest: bool,
    current_threshold: float,
    current_category: str | None,
    raw_query: str,
    matcher: FAQMatcher,
) -> None:
    """Render a complete assistant turn with status badge, answer, and next steps."""
    render_confidence_header(result)

    if result.get("matched"):
        st.markdown(result.get("answer", ""))
        tags = result.get("matched_faq", {}).get("tags", [])
        if tags:
            st.caption("Tags: " + " ".join(f"`{t}`" for t in tags))
    else:
        st.warning(result.get("answer", ""))

    if is_latest and (
        abs(float(result.get("applied_threshold", 0.22)) - current_threshold) > 1e-6
        or result.get("category_filter") != current_category
    ):
        if st.button(
            f"Re-evaluate with threshold {current_threshold:.2f} / "
            f"{current_category or 'All categories'}",
            key=f"reeval_{message_idx}",
        ):
            updated = matcher.match(
                raw_query,
                similarity_threshold=current_threshold,
                category_filter=current_category,
            ).to_dict()
            st.session_state.messages[message_idx]["result"] = updated
            st.rerun()

    render_follow_up_actions(result, message_idx=message_idx)

    if show_transparency:
        render_transparency_panel(result, message_idx=message_idx)


def process_query(
    matcher: FAQMatcher,
    query: str,
    *,
    threshold: float,
    selected_category: str | None,
) -> None:
    """Run the matching engine on ``query`` and append both chat turns."""
    display_text = query if isinstance(query, str) and query.strip() else repr(query)
    result = matcher.match(
        query,
        similarity_threshold=threshold,
        category_filter=selected_category,
    ).to_dict()

    st.session_state.messages.append({"role": "user", "content": display_text})
    st.session_state.messages.append(
        {"role": "assistant", "query": query, "result": result}
    )


def main() -> None:
    """Application entrypoint rendering the FAQ chatbot interface."""
    init_session_state()
    matcher = load_matcher()

    threshold, selected_category, show_transparency = render_sidebar(matcher)
    render_header_status(
        matcher,
        threshold=threshold,
        selected_category=selected_category,
    )

    queued = st.session_state.pop("pending_query", None)
    if queued is not None:
        process_query(
            matcher,
            queued,
            threshold=threshold,
            selected_category=selected_category,
        )

    st.divider()

    if not st.session_state.messages:
        st.subheader("Popular questions by topic")
        st.caption(
            "Select a topic pill to narrow starter questions, or type your own question below."
        )
        render_starter_area(matcher, selected_category=selected_category, compact=False)
    else:
        with st.expander("Quick topic & starter questions", expanded=False):
            render_starter_area(
                matcher, selected_category=selected_category, compact=True
            )

        last_idx = len(st.session_state.messages) - 1
        for idx, msg in enumerate(st.session_state.messages):
            if msg["role"] == "user":
                with st.chat_message("user"):
                    st.markdown(msg["content"])
            else:
                with st.chat_message("assistant"):
                    render_assistant_message(
                        msg["result"],
                        message_idx=idx,
                        show_transparency=show_transparency,
                        is_latest=(idx == last_idx),
                        current_threshold=threshold,
                        current_category=selected_category,
                        raw_query=str(msg.get("query", "")),
                        matcher=matcher,
                    )

    user_prompt = st.chat_input(
        "Ask a question about accounts, billing, features, API, or privacy..."
    )
    if user_prompt is not None:
        process_query(
            matcher,
            user_prompt,
            threshold=threshold,
            selected_category=selected_category,
        )
        st.rerun()


if __name__ == "__main__":
    main()
