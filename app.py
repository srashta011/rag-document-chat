from __future__ import annotations

import streamlit as st

from rag_pipeline import RAGPipeline, resolve_api_key

st.set_page_config(
    page_title="LexiVault · Document Intelligence",
    page_icon=":material/auto_stories:",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def inject_styles() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Instrument+Serif:ital@0;1&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

        html, body, [class*="css"] {
            font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
        }

        .hero-banner {
            background: linear-gradient(125deg, #0f172a 0%, #1e293b 58%, #134e4a 100%);
            border: 1px solid rgba(255, 255, 255, 0.08);
            border-radius: 20px;
            padding: 1.75rem 2rem;
            margin-bottom: 1.25rem;
            color: #f8fafc;
            box-shadow: 0 14px 34px -18px rgba(15, 23, 42, 0.55);
        }

        .hero-kicker {
            display: inline-flex;
            align-items: center;
            gap: 0.45rem;
            font-size: 0.75rem;
            font-weight: 600;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: #5eead4;
            background: rgba(94, 234, 212, 0.12);
            border: 1px solid rgba(94, 234, 212, 0.25);
            padding: 0.28rem 0.7rem;
            border-radius: 999px;
            margin-bottom: 0.75rem;
        }

        .hero-title {
            font-family: 'Instrument Serif', Georgia, serif;
            font-size: clamp(2.1rem, 3.6vw, 3rem);
            font-weight: 400;
            line-height: 1.08;
            letter-spacing: -0.01em;
            margin: 0 0 0.5rem 0;
            color: #ffffff;
        }

        .hero-subtitle {
            font-size: 0.96rem;
            line-height: 1.55;
            color: #cbd5e1;
            max-width: 62ch;
            margin: 0;
        }

        .stat-pill {
            background: #f8fafc;
            border: 1px solid #e2e8f0;
            border-radius: 14px;
            padding: 0.85rem 1rem;
        }

        .stat-label {
            font-size: 0.74rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #64748b;
            margin-bottom: 0.2rem;
        }

        .stat-value {
            font-size: 1.15rem;
            font-weight: 700;
            color: #0f172a;
        }

        .doc-chip {
            display: inline-block;
            background: #f0fdfa;
            color: #0f766e;
            border: 1px solid #99f6e4;
            border-radius: 999px;
            padding: 0.22rem 0.7rem;
            font-size: 0.8rem;
            font-weight: 500;
            margin: 0.18rem 0.25rem 0.18rem 0;
        }

        div[data-testid="stChatMessage"] {
            border-radius: 16px;
            padding: 0.35rem 0.65rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource
def init_rag_engine(api_key: str | None) -> RAGPipeline | None:
    if not api_key:
        return None
    return RAGPipeline(api_key=api_key, use_ephemeral_store=True)


def init_session(pipeline: RAGPipeline | None) -> None:
    existing_files = pipeline.list_indexed_sources() if pipeline else []
    defaults = {
        "chat_history": [],
        "indexed_files": existing_files,
        "top_k": 4,
        "strict_citations": True,
        "queued_prompt": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def render_hero(pipeline: RAGPipeline | None) -> None:
    status_text = "Online" if pipeline is not None else "API Key Needed"
    st.markdown(
        """
        <div class="hero-banner">
            <div class="hero-kicker">
                <span>&#9679;</span> Retrieval-Augmented Workspace
            </div>
            <h1 class="hero-title">LexiVault Document Studio</h1>
            <p class="hero-subtitle">
                Upload PDFs, notes, and technical docs to query across your knowledge base with
                verifiable source passages and tunable retrieval depth.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    m1, m2, m3, m4 = st.columns(4)
    stats = [
        ("Engine Status", status_text),
        ("Indexed Files", str(len(st.session_state.indexed_files))),
        ("Conversation Turns", str(len(st.session_state.chat_history) // 2)),
        ("Retrieval Top-K", f"{st.session_state.top_k} chunks"),
    ]
    for col, (label, value) in zip([m1, m2, m3, m4], stats):
        with col:
            st.markdown(
                f"""
                <div class="stat-pill">
                    <div class="stat-label">{label}</div>
                    <div class="stat-value">{value}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_citations(citations: list[dict]) -> None:
    if not citations:
        return
    with st.expander(f"Referenced Passages ({len(citations)})", expanded=False):
        for idx, item in enumerate(citations, start=1):
            header = f"**[{idx}] {item.get('file', 'Document')}**"
            if item.get("section"):
                header += f" — {item['section']}"
            if item.get("score") is not None:
                header += f" · Match `{item['score']:.2f}`"
            st.markdown(header)
            st.caption(item.get("snippet", ""))
            if idx < len(citations):
                st.divider()


def render_chat_tab(pipeline: RAGPipeline | None, active_files: list[str]) -> None:
    top_bar_left, top_bar_right = st.columns([4, 1], vertical_alignment="center")
    with top_bar_left:
        if active_files:
            chips_html = "".join(
                f'<span class="doc-chip">{name}</span>' for name in active_files
            )
            st.markdown(f"**Active scope:** {chips_html}", unsafe_allow_html=True)
        else:
            st.caption("Active scope: All indexed documents.")
    with top_bar_right:
        if st.button("Reset Thread", disabled=not st.session_state.chat_history, width="stretch"):
            st.session_state.chat_history = []
            st.session_state.queued_prompt = None
            st.rerun()

    if not st.session_state.chat_history:
        st.markdown("#### Suggested Prompts")
        c1, c2, c3 = st.columns(3)
        prompts = [
            "Give a structured executive summary of the uploaded files.",
            "Extract key deadlines, figures, and obligations from the docs.",
            "Compare how different sections address the main topic.",
        ]
        for col, text in zip([c1, c2, c3], prompts):
            with col:
                if st.button(text, width="stretch"):
                    st.session_state.queued_prompt = text
                    st.rerun()

    for entry in st.session_state.chat_history:
        with st.chat_message(entry["role"]):
            st.markdown(entry["content"])
            if entry["role"] == "assistant":
                render_citations(entry.get("citations", []))

    typed_input = st.chat_input("Ask a question grounded in your documents...")
    prompt = typed_input or st.session_state.queued_prompt
    st.session_state.queued_prompt = None

    if prompt:
        st.session_state.chat_history.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            if pipeline is None:
                answer = "Set `GEMINI_API_KEY` or `GOOGLE_API_KEY` in `.env` or Streamlit Secrets first."
                citations = []
                st.markdown(answer)
            else:
                try:
                    stream, citations, notice = pipeline.stream_answer(
                        question=prompt,
                        top_k=st.session_state.top_k,
                        strict_citations=st.session_state.strict_citations,
                        selected_files=active_files or None,
                        recent_turns=st.session_state.chat_history[:-1],
                    )
                    if notice:
                        answer = notice
                        st.markdown(answer)
                    else:
                        answer = st.write_stream(stream)
                        render_citations(citations)
                except Exception as exc:
                    answer = f"Error generating response: {exc}"
                    citations = []
                    st.error(answer)

        st.session_state.chat_history.append(
            {
                "role": "assistant",
                "content": answer,
                "citations": citations,
            }
        )


def render_library_tab(pipeline: RAGPipeline | None) -> list[str]:
    st.markdown("### Document Library & Ingestion")
    st.caption("Upload files to parse, chunk, and store embeddings in your vector database.")

    files = st.file_uploader(
        "Select documents to index",
        type=["pdf", "txt", "md"],
        accept_multiple_files=True,
    )

    col_idx, col_clr = st.columns([2, 1])
    with col_idx:
        index_clicked = st.button(
            "Process & Index Files",
            type="primary",
            disabled=not files or pipeline is None,
            width="stretch",
        )
    with col_clr:
        clear_clicked = st.button(
            "Clear Indexed Data",
            disabled=pipeline is None or not st.session_state.indexed_files,
            width="stretch",
        )

    if clear_clicked and pipeline is not None:
        pipeline.clear_store()
        st.session_state.indexed_files = []
        st.toast("Cleared indexed documents.", icon=":material/delete:")
        st.rerun()

    if index_clicked and files and pipeline is not None:
        with st.status("Running ingestion pipeline...", expanded=True) as status:
            st.write("Parsing document text and splitting chunks...")
            summary = pipeline.ingest_uploaded_files(files)
            st.write("Updating vector embeddings...")
            for name in summary["files"]:
                if name not in st.session_state.indexed_files:
                    st.session_state.indexed_files.append(name)
            status.update(
                label=f"Completed: {len(summary['files'])} file(s), {summary['chunks_added']} chunks",
                state="complete",
                expanded=False,
            )
        if summary.get("skipped"):
            st.info(f"Skipped already-indexed files: {', '.join(summary['skipped'])}")
        if summary.get("empty"):
            st.warning(f"No selectable text found in: {', '.join(summary['empty'])}")
        st.toast("Knowledge base updated.", icon=":material/check_circle:")

    st.divider()
    st.markdown("#### Indexed Knowledge Base")
    if not st.session_state.indexed_files:
        st.info("No files have been indexed yet.")
        return []

    selected = st.multiselect(
        "Include in chat retrieval",
        options=st.session_state.indexed_files,
        default=st.session_state.indexed_files,
    )
    return selected


def render_settings_tab() -> None:
    st.markdown("### Retrieval & Answer Controls")
    st.caption("Tune how many context chunks are fetched and how strictly answers stay grounded.")

    st.session_state.top_k = st.slider(
        "Top-K retrieved chunks",
        min_value=1,
        max_value=12,
        value=st.session_state.top_k,
    )
    st.session_state.strict_citations = st.toggle(
        "Strict source grounding",
        value=st.session_state.strict_citations,
        help="Encourage responses to rely closely on retrieved passages.",
    )


def main() -> None:
    api_key = resolve_api_key(st.secrets if hasattr(st, "secrets") else None)
    pipeline = init_rag_engine(api_key)
    init_session(pipeline)
    inject_styles()

    render_hero(pipeline)
    st.write("")

    tab_chat, tab_library, tab_settings = st.tabs(
        [
            ":material/forum: Chat Workspace",
            ":material/folder_open: Document Library",
            ":material/tune: Retrieval Settings",
        ]
    )

    with tab_library:
        active_files = render_library_tab(pipeline)

    with tab_settings:
        render_settings_tab()

    with tab_chat:
        render_chat_tab(pipeline, active_files)


if __name__ == "__main__":
    main()

  st.markdown(
    """
    <div class="info-box">
        <div style="font-size:3rem;margin-bottom:1rem;">🧠</div>
        <div style="font-size:1.1rem;margin-bottom:0.5rem;">Ready to explore your documents</div>
        <div style="font-size:0.9rem;">Upload a PDF using the sidebar to get started</div>
    </div>
    """,
    unsafe_allow_html=True,
)
