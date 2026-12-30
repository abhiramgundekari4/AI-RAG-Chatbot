import html

import streamlit as st
from dotenv import load_dotenv
from langchain_community.embeddings import HuggingFaceEmbeddings

from doc_utils import (
    DEFAULT_MODEL,
    EMBEDDING_MODEL,
    MODEL_CHOICES,
    build_qa_chain,
    build_vectorstore,
    compare_documents,
    flashcards_to_csv,
    format_source_label,
    generate_bullet_points,
    generate_flashcards,
    load_uploaded_file,
    split_documents,
)

load_dotenv()

st.set_page_config(
    page_title="DocKit",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container {
        max-width: 900px;
        padding-top: 2.75rem;
        padding-bottom: 3rem;
    }
    .header-row {
        display: flex;
        align-items: baseline;
        justify-content: space-between;
        gap: 1rem;
        margin-bottom: 0.2rem;
    }
    .app-title {
        font-size: 2.25rem;
        font-weight: 700;
        letter-spacing: -0.03em;
        color: #f0f6fc;
        margin: 0;
        line-height: 1.15;
    }
    .app-subtitle {
        color: #9ca3af;
        font-size: 0.98rem;
        margin: 0.3rem 0 1.4rem 0;
    }
    .file-chips {
        display: flex;
        flex-wrap: wrap;
        gap: 6px;
        margin: 0.2rem 0 1rem 0;
    }
    .file-chip {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        font-size: 0.78rem;
        padding: 4px 10px;
        border-radius: 999px;
        background: rgba(139, 148, 158, 0.12);
        border: 1px solid rgba(139, 148, 158, 0.28);
        color: #c9d1d9;
    }
    .file-chip span {
        color: #8b949e;
    }
    .sidebar-file {
        padding: 7px 10px;
        border-radius: 8px;
        border: 1px solid rgba(139, 148, 158, 0.22);
        background: rgba(139, 148, 158, 0.06);
        margin-bottom: 6px;
        font-size: 0.82rem;
    }
    .sidebar-file-name {
        font-weight: 600;
        word-break: break-word;
    }
    .sidebar-file-meta {
        color: #8b949e;
        font-size: 0.75rem;
        margin-top: 2px;
    }
    .source-tag {
        display: inline-block;
        font-size: 0.74rem;
        padding: 2px 8px;
        border-radius: 4px;
        border: 1px solid rgba(139, 148, 158, 0.3);
        background: rgba(139, 148, 158, 0.08);
        margin-bottom: 4px;
        color: #c9d1d9;
    }
    .source-text {
        font-size: 0.82rem;
        color: #9ca3af;
        margin-bottom: 0.85rem;
        line-height: 1.5;
    }
    .flashcard {
        border: 1px solid rgba(139, 148, 158, 0.3);
        border-left: 4px solid #3b82f6;
        border-radius: 10px;
        background: rgba(22, 27, 34, 0.85);
        padding: 2rem 1.75rem;
        min-height: 185px;
        display: flex;
        flex-direction: column;
        justify-content: center;
        margin: 0.75rem 0 0.9rem 0;
    }
    .flashcard-answer {
        border-left-color: #2ea043;
    }
    .flashcard-label {
        font-size: 0.72rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #8b949e;
        margin-bottom: 0.6rem;
    }
    .flashcard-body {
        font-size: 1.1rem;
        line-height: 1.55;
        color: #f0f6fc;
    }
    .compare-box {
        border: 1px solid rgba(139, 148, 158, 0.24);
        border-radius: 8px;
        background: rgba(139, 148, 158, 0.05);
        padding: 0.75rem 0.95rem;
        margin-bottom: 0.75rem;
    }
    .compare-box-name {
        font-weight: 600;
        font-size: 0.9rem;
        word-break: break-word;
    }
    .compare-box-meta {
        font-size: 0.78rem;
        color: #8b949e;
        margin-top: 2px;
    }
    .feature-grid {
        display: grid;
        grid-template-columns: repeat(2, minmax(0, 1fr));
        gap: 10px;
        margin-top: 1.25rem;
    }
    .feature-item {
        border: 1px solid rgba(139, 148, 158, 0.22);
        border-radius: 8px;
        padding: 0.85rem 1rem;
        background: rgba(22, 27, 34, 0.5);
    }
    .feature-item strong {
        display: block;
        font-size: 0.88rem;
        margin-bottom: 0.2rem;
    }
    .feature-item span {
        font-size: 0.8rem;
        color: #8b949e;
        line-height: 1.45;
    }
    .author-links a {
        font-size: 0.8rem;
        margin-right: 12px;
        text-decoration: none;
    }
    @media (max-width: 640px) {
        .feature-grid {
            grid-template-columns: 1fr;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def get_groq_api_key():
    import os

    key = os.environ.get("GROQ_API_KEY")
    if key:
        return key
    try:
        return st.secrets.get("GROQ_API_KEY")
    except Exception:
        return None


@st.cache_resource(show_spinner=False)
def get_embeddings():
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
    )


def init_state():
    defaults = {
        "files": {},  # name -> {"pages": int | None, "chunks": list[Document], "type": str}
        "vectorstore": None,
        "chain": None,
        "chain_model": None,
        "messages": [],
        "total_questions": 0,
        "active_view": "Chat",
        "summaries": {},  # cache key -> markdown string
        "flashcards": {},  # cache key -> list[{"q", "a"}]
        "card_index": 0,
        "card_flipped": False,
        "comparison": None,  # {"key": str, "markdown": str, "a": str, "b": str}
        "uploader_key": 0,
        "confirm_reset": False,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def reset_workspace():
    st.session_state.files = {}
    st.session_state.vectorstore = None
    st.session_state.chain = None
    st.session_state.chain_model = None
    st.session_state.messages = []
    st.session_state.total_questions = 0
    st.session_state.summaries = {}
    st.session_state.flashcards = {}
    st.session_state.card_index = 0
    st.session_state.card_flipped = False
    st.session_state.comparison = None
    st.session_state.confirm_reset = False
    st.session_state.uploader_key += 1


def ingest_files(uploaded_files, api_key, model_name):
    added = []
    skipped = []
    errors = []

    for f in uploaded_files:
        if f.name in st.session_state.files:
            skipped.append(f.name)
            continue
        try:
            docs = load_uploaded_file(f)
            chunks = split_documents(docs)
            if not chunks:
                errors.append(f"{f.name}: no extractable text found (might be a scanned PDF).")
                continue
            is_pdf = f.name.lower().endswith(".pdf")
            st.session_state.files[f.name] = {
                "pages": len(docs) if is_pdf else None,
                "chunks": chunks,
                "type": "PDF" if is_pdf else f.name.rsplit(".", 1)[-1].upper(),
            }
            added.append(f.name)
        except Exception as err:
            errors.append(f"{f.name}: {err}")

    if added:
        all_chunks = [c for info in st.session_state.files.values() for c in info["chunks"]]
        vectorstore = build_vectorstore(all_chunks, get_embeddings())
        st.session_state.vectorstore = vectorstore
        st.session_state.chain = build_qa_chain(vectorstore, api_key, model_name)
        st.session_state.chain_model = model_name
        # Invalidate "All files" caches when the file set changes
        st.session_state.summaries = {
            k: v for k, v in st.session_state.summaries.items() if not k.startswith("All files::")
        }
        st.session_state.flashcards = {
            k: v for k, v in st.session_state.flashcards.items() if not k.startswith("All files::")
        }
        if not st.session_state.messages:
            summary_list = ", ".join(f"**{n}**" for n in added)
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": (
                        f"Indexed {summary_list}. Ask a question here, or switch to "
                        "**Bullet Points**, **Flashcards**, or **Compare** above."
                    ),
                    "sources": [],
                }
            )
    return added, skipped, errors


def ensure_chain_model(api_key, model_name):
    if st.session_state.vectorstore is not None and st.session_state.chain_model != model_name:
        st.session_state.chain = build_qa_chain(st.session_state.vectorstore, api_key, model_name)
        st.session_state.chain_model = model_name


def get_chunks_for_target(target):
    if target == "All files":
        return [c for info in st.session_state.files.values() for c in info["chunks"]]
    return st.session_state.files[target]["chunks"]


def file_meta_text(info):
    parts = [info["type"]]
    if info["pages"] is not None:
        parts.append(f"{info['pages']}p")
    n_chunks = len(info["chunks"])
    parts.append(f"{n_chunks} {'chunk' if n_chunks == 1 else 'chunks'}")
    return " · ".join(parts)


init_state()
api_key = get_groq_api_key()

with st.sidebar:
    st.markdown("### DocKit")
    file_names = list(st.session_state.files.keys())

    if file_names:
        for name in file_names:
            info = st.session_state.files[name]
            st.markdown(
                f"""
                <div class="sidebar-file">
                    <div class="sidebar-file-name">{html.escape(name)}</div>
                    <div class="sidebar-file-meta">{file_meta_text(info)}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with st.expander("Add more files"):
            extra_files = st.file_uploader(
                "Upload PDF, TXT, or MD",
                type=["pdf", "txt", "md"],
                accept_multiple_files=True,
                key=f"sidebar_uploader_{st.session_state.uploader_key}",
                label_visibility="collapsed",
            )
            if extra_files and st.button("Index added files", use_container_width=True):
                if not api_key:
                    st.error("GROQ_API_KEY is missing.")
                else:
                    with st.spinner("Indexing..."):
                        added, skipped, errors = ingest_files(
                            extra_files, api_key, st.session_state.chain_model or DEFAULT_MODEL
                        )
                    st.session_state.uploader_key += 1
                    for err in errors:
                        st.error(err)
                    if added:
                        st.rerun()
                    elif skipped:
                        st.info("Already loaded: " + ", ".join(skipped))
    else:
        st.caption("No files loaded yet.")

    st.markdown("---")
    model_options = list(MODEL_CHOICES.keys())
    default_idx = model_options.index(DEFAULT_MODEL) if DEFAULT_MODEL in model_options else 0
    selected_model = st.selectbox(
        "Model",
        options=model_options,
        index=default_idx,
        format_func=lambda m: MODEL_CHOICES.get(m, m),
    )

    if file_names:
        total_chunks = sum(len(info["chunks"]) for info in st.session_state.files.values())
        n_files = len(file_names)
        n_qs = st.session_state.total_questions
        st.caption(
            f"{n_files} {'file' if n_files == 1 else 'files'} · "
            f"{total_chunks} {'chunk' if total_chunks == 1 else 'chunks'} · "
            f"{n_qs} {'Q' if n_qs == 1 else 'Qs'}"
        )

        col1, col2 = st.columns(2)
        with col1:
            if st.button("Clear chat", use_container_width=True):
                st.session_state.messages = []
                st.session_state.total_questions = 0
                st.rerun()
        with col2:
            if st.button("Reset files", use_container_width=True):
                st.session_state.confirm_reset = True

        if st.session_state.confirm_reset:
            st.warning("Remove all loaded files and chat history?")
            c1, c2 = st.columns(2)
            with c1:
                if st.button("Confirm", use_container_width=True, key="sidebar_confirm_reset"):
                    reset_workspace()
                    st.rerun()
            with c2:
                if st.button("Cancel", use_container_width=True, key="sidebar_cancel_reset"):
                    st.session_state.confirm_reset = False
                    st.rerun()

    st.markdown("---")
    st.caption("LangChain · FAISS · all-MiniLM-L6-v2 · Groq")
    st.caption("Abhiram Gundekari · B.E. CSE (2025)")
    st.markdown(
        """
        <div class="author-links">
            <a href="https://github.com/abhiramgundekari4" target="_blank">GitHub</a>
            <a href="https://www.linkedin.com/in/abhiram-gundekari24/" target="_blank">LinkedIn</a>
        </div>
        """,
        unsafe_allow_html=True,
    )

# Main header
st.markdown('<div class="app-title">DocKit</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="app-subtitle">Read, summarize, make flashcards, and compare PDFs or text notes.</div>',
    unsafe_allow_html=True,
)

if not api_key:
    st.error(
        "GROQ_API_KEY is not configured. Add it to your local .env file or Streamlit Cloud Secrets."
    )
    st.stop()

ensure_chain_model(api_key, selected_model)

# Empty state / initial upload
if not st.session_state.files:
    uploaded = st.file_uploader(
        "Upload one or more PDF, TXT, or MD files",
        type=["pdf", "txt", "md"],
        accept_multiple_files=True,
    )
    st.caption("Drop a single file for Q&A, bullet points, or flashcards — or two+ files to compare them.")

    if uploaded:
        n_up = len(uploaded)
        with st.spinner(f"Indexing {n_up} {'file' if n_up == 1 else 'files'}..."):
            added, _, errors = ingest_files(uploaded, api_key, selected_model)
        for err in errors:
            st.error(err)
        if added:
            st.rerun()

    st.markdown(
        """
        <div class="feature-grid">
            <div class="feature-item">
                <strong>Grounded Q&amp;A</strong>
                <span>Ask questions over your files and inspect the exact chunks used for each answer.</span>
            </div>
            <div class="feature-item">
                <strong>Bullet Point Notes</strong>
                <span>Turn a chapter, paper, or report into concise or detailed bullet summaries.</span>
            </div>
            <div class="feature-item">
                <strong>Flashcards</strong>
                <span>Review generated Q&amp;A cards directly in the app or export them as CSV for Anki.</span>
            </div>
            <div class="feature-item">
                <strong>Compare Files</strong>
                <span>Upload two PDFs or notes to see similarities, differences, and unique sections.</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.stop()

# Loaded document chips
chips_html = "".join(
    f'<span class="file-chip">{html.escape(name)} <span>{file_meta_text(info)}</span></span>'
    for name, info in st.session_state.files.items()
)
st.markdown(f'<div class="file-chips">{chips_html}</div>', unsafe_allow_html=True)

# View switcher
views = ["Chat", "Bullet Points", "Flashcards", "Compare"]
if hasattr(st, "segmented_control"):
    active_view = st.segmented_control(
        "Workspace view",
        options=views,
        default=st.session_state.active_view,
        label_visibility="collapsed",
    )
    if active_view is None:
        active_view = st.session_state.active_view
    st.session_state.active_view = active_view
else:
    active_view = st.radio(
        "Workspace view",
        options=views,
        index=views.index(st.session_state.active_view),
        horizontal=True,
        label_visibility="collapsed",
    )
    st.session_state.active_view = active_view

st.markdown("---")

# Chat view
if active_view == "Chat":
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            sources = msg.get("sources") or []
            if sources:
                with st.expander(f"Sources ({len(sources)})", expanded=False):
                    for idx, src in enumerate(sources, 1):
                        snippet = html.escape(src["text"][:320]).replace("\n", " ")
                        label = html.escape(src["label"])
                        st.markdown(
                            f'<span class="source-tag">{idx}. {label}</span>'
                            f'<div class="source-text">{snippet}...</div>',
                            unsafe_allow_html=True,
                        )

    placeholder = (
        f"Ask about {file_names[0]}"
        if len(file_names) == 1
        else f"Ask across {len(file_names)} loaded files"
    )
    if user_input := st.chat_input(placeholder):
        st.session_state.messages.append({"role": "user", "content": user_input})
        with st.spinner("Searching documents..."):
            try:
                result = st.session_state.chain.invoke({"query": user_input})
                answer = result["result"]
                source_data = [
                    {
                        "text": doc.page_content,
                        "label": format_source_label(doc.metadata),
                    }
                    for doc in result["source_documents"]
                ]
                st.session_state.total_questions += 1
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": answer,
                        "sources": source_data,
                    }
                )
            except Exception as err:
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": f"Couldn't generate an answer: `{err}`",
                        "sources": [],
                    }
                )
        st.rerun()

# Bullet Points view
elif active_view == "Bullet Points":
    targets = (["All files"] + file_names) if len(file_names) > 1 else file_names
    c1, c2, c3 = st.columns([2.2, 1.3, 1.2])
    with c1:
        target = st.selectbox("Source", options=targets, key="summary_target")
    with c2:
        detail = st.selectbox("Style", options=["Concise", "Detailed"], key="summary_detail")
    with c3:
        st.write("")
        st.write("")
        gen_clicked = st.button("Generate", type="primary", use_container_width=True, key="gen_summary")

    cache_key = f"{target}::{detail.lower()}::{selected_model}"
    if gen_clicked:
        with st.spinner(f"Summarizing {target}..."):
            try:
                chunks = get_chunks_for_target(target)
                summary = generate_bullet_points(
                    chunks,
                    api_key,
                    selected_model,
                    detail=detail.lower(),
                    doc_label=target,
                )
                st.session_state.summaries[cache_key] = summary
            except Exception as err:
                st.error(f"Couldn't generate summary: {err}")

    if cache_key in st.session_state.summaries:
        summary_md = st.session_state.summaries[cache_key]
        with st.container(border=True):
            st.markdown(summary_md)
        st.write("")
        safe_name = target.replace(" ", "_").rsplit(".", 1)[0]
        st.download_button(
            "Download notes (.md)",
            data=summary_md.encode("utf-8"),
            file_name=f"{safe_name}_notes.md",
            mime="text/markdown",
        )
    else:
        st.caption("Pick a file and click Generate to create structured bullet-point notes.")

# Flashcards view
elif active_view == "Flashcards":
    targets = (["All files"] + file_names) if len(file_names) > 1 else file_names
    c1, c2, c3 = st.columns([2.2, 1.3, 1.2])
    with c1:
        target = st.selectbox("Source", options=targets, key="fc_target")
    with c2:
        count = st.selectbox("Cards", options=[5, 8, 12], index=1, key="fc_count")
    with c3:
        st.write("")
        st.write("")
        gen_clicked = st.button("Generate", type="primary", use_container_width=True, key="gen_fc")

    cache_key = f"{target}::{count}::{selected_model}"
    if gen_clicked:
        with st.spinner(f"Creating {count} flashcards from {target}..."):
            try:
                chunks = get_chunks_for_target(target)
                cards = generate_flashcards(
                    chunks,
                    api_key,
                    selected_model,
                    count=count,
                    doc_label=target,
                )
                st.session_state.flashcards[cache_key] = cards
                st.session_state.card_index = 0
                st.session_state.card_flipped = False
            except Exception as err:
                st.error(f"Couldn't generate flashcards: {err}")

    if cache_key in st.session_state.flashcards:
        cards = st.session_state.flashcards[cache_key]
        idx = min(st.session_state.card_index, len(cards) - 1)
        st.session_state.card_index = idx
        current = cards[idx]

        view_mode = st.radio(
            "Display",
            options=["Deck view", "List view"],
            horizontal=True,
            label_visibility="collapsed",
        )

        if view_mode == "Deck view":
            st.progress((idx + 1) / len(cards))
            st.caption(f"Card {idx + 1} of {len(cards)}")

            card_class = "flashcard flashcard-answer" if st.session_state.card_flipped else "flashcard"
            label = "Answer" if st.session_state.card_flipped else "Question"
            body = html.escape(current["a"] if st.session_state.card_flipped else current["q"])
            st.markdown(
                f"""
                <div class="{card_class}">
                    <div class="flashcard-label">{label}</div>
                    <div class="flashcard-body">{body}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            b1, b2, b3 = st.columns([1, 1.4, 1])
            with b1:
                if st.button("Previous", disabled=idx == 0, use_container_width=True):
                    st.session_state.card_index = max(0, idx - 1)
                    st.session_state.card_flipped = False
                    st.rerun()
            with b2:
                flip_label = "Show question" if st.session_state.card_flipped else "Show answer"
                if st.button(flip_label, type="primary", use_container_width=True):
                    st.session_state.card_flipped = not st.session_state.card_flipped
                    st.rerun()
            with b3:
                if st.button("Next", disabled=idx == len(cards) - 1, use_container_width=True):
                    st.session_state.card_index = min(len(cards) - 1, idx + 1)
                    st.session_state.card_flipped = False
                    st.rerun()
        else:
            for i, card in enumerate(cards, 1):
                with st.expander(f"{i}. {card['q']}", expanded=False):
                    st.write(card["a"])

        st.write("")
        safe_name = target.replace(" ", "_").rsplit(".", 1)[0]
        st.download_button(
            "Download CSV (Anki / Quizlet)",
            data=flashcards_to_csv(cards),
            file_name=f"{safe_name}_flashcards.csv",
            mime="text/csv",
        )
    else:
        st.caption("Pick a file and card count, then click Generate to build a study deck.")

# Compare view
elif active_view == "Compare":
    if len(file_names) < 2:
        st.info("Upload a second PDF, TXT, or MD file using **Add more files** in the sidebar to compare documents.")
    else:
        c1, c2 = st.columns(2)
        with c1:
            name_a = st.selectbox("File A", options=file_names, index=0, key="cmp_a")
        with c2:
            b_index = 1 if len(file_names) > 1 and file_names[0] == name_a else 0
            name_b = st.selectbox("File B", options=file_names, index=b_index, key="cmp_b")

        topic = st.text_input(
            "Focus topic (optional)",
            placeholder="e.g. methodology, key findings, pricing, conclusion",
            key="cmp_topic",
        )

        # Side-by-side summary strip
        m1, m2 = st.columns(2)
        with m1:
            st.markdown(
                f"""
                <div class="compare-box">
                    <div class="compare-box-name">{html.escape(name_a)}</div>
                    <div class="compare-box-meta">{file_meta_text(st.session_state.files[name_a])}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with m2:
            st.markdown(
                f"""
                <div class="compare-box">
                    <div class="compare-box-name">{html.escape(name_b)}</div>
                    <div class="compare-box-meta">{file_meta_text(st.session_state.files[name_b])}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        if name_a == name_b:
            st.warning("Select two different files to compare.")
        else:
            cmp_key = f"{name_a}||{name_b}||{topic.strip().lower()}||{selected_model}"
            if st.button("Compare files", type="primary"):
                with st.spinner(f"Comparing {name_a} and {name_b}..."):
                    try:
                        md = compare_documents(
                            name_a,
                            st.session_state.files[name_a]["chunks"],
                            name_b,
                            st.session_state.files[name_b]["chunks"],
                            get_embeddings(),
                            api_key,
                            selected_model,
                            topic=topic,
                        )
                        st.session_state.comparison = {
                            "key": cmp_key,
                            "markdown": md,
                            "a": name_a,
                            "b": name_b,
                        }
                    except Exception as err:
                        st.error(f"Couldn't compare files: {err}")

            cmp = st.session_state.comparison
            if cmp and cmp["key"] == cmp_key:
                with st.container(border=True):
                    st.markdown(cmp["markdown"])
                st.write("")
                st.download_button(
                    "Download comparison (.md)",
                    data=cmp["markdown"].encode("utf-8"),
                    file_name="comparison.md",
                    mime="text/markdown",
                )
