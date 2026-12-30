import html
import os
import tempfile

import streamlit as st
from dotenv import load_dotenv
from langchain.chains import RetrievalQA
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

DEFAULT_MODEL = os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b")
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

st.set_page_config(
    page_title="PDF Q&A",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container {
        max-width: 820px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }
    .app-title {
        font-size: 1.9rem;
        font-weight: 700;
        margin-bottom: 0.15rem;
        letter-spacing: -0.02em;
    }
    .app-subtitle {
        color: #8b949e;
        font-size: 0.95rem;
        margin-bottom: 1.5rem;
    }
    .doc-meta {
        font-size: 0.85rem;
        color: #8b949e;
        margin: 0.25rem 0 0.75rem 0;
    }
    .meta-row {
        display: flex;
        justify-content: space-between;
        font-size: 0.85rem;
        padding: 3px 0;
        border-bottom: 1px solid rgba(128, 128, 128, 0.15);
    }
    .meta-row span:first-child {
        color: #8b949e;
    }
    .source-tag {
        display: inline-block;
        font-size: 0.75rem;
        padding: 2px 8px;
        border-radius: 4px;
        border: 1px solid rgba(128, 128, 128, 0.3);
        margin-bottom: 4px;
    }
    .source-text {
        font-size: 0.82rem;
        color: #9ca3af;
        margin-bottom: 0.85rem;
        line-height: 1.5;
    }
    .author-links a {
        font-size: 0.82rem;
        margin-right: 12px;
        text-decoration: none;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

PROMPT_TEMPLATE = """Answer the question using only the context below.
If the answer isn't in the context, reply: "I couldn't find that in the uploaded document."
Keep the answer clear and concise.

Context:
{context}

Question: {question}

Answer:"""


def get_groq_api_key():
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


def build_qa_chain(vectorstore, api_key, model_name):
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    llm = ChatGroq(
        model_name=model_name,
        temperature=0,
        max_tokens=2048,
        groq_api_key=api_key,
    )
    prompt = PromptTemplate(
        template=PROMPT_TEMPLATE,
        input_variables=["context", "question"],
    )
    return RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True,
        chain_type_kwargs={"prompt": prompt},
    )


def index_pdf(uploaded_file, api_key, model_name):
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(uploaded_file.getvalue())
            tmp_path = tmp.name

        loader = PyPDFLoader(tmp_path)
        docs = loader.load()
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        separators=["\n\n", "\n", ".", " "],
    )
    chunks = splitter.split_documents(docs)
    if not chunks:
        raise ValueError(
            "No extractable text was found in this PDF. Scanned image-only PDFs aren't supported yet."
        )

    vectorstore = FAISS.from_documents(chunks, get_embeddings())
    chain = build_qa_chain(vectorstore, api_key, model_name)
    return chain, len(chunks), len(docs)


def format_page(metadata):
    page = metadata.get("page")
    if isinstance(page, int):
        return page + 1
    return "?"


def reset_session():
    st.session_state.messages = []
    st.session_state.chain = None
    st.session_state.doc_name = None
    st.session_state.doc_pages = 0
    st.session_state.doc_chunks = 0
    st.session_state.total_questions = 0
    st.session_state.confirm_reset = False


def init_state():
    defaults = {
        "messages": [],
        "chain": None,
        "doc_name": None,
        "doc_pages": 0,
        "doc_chunks": 0,
        "total_questions": 0,
        "confirm_reset": False,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


init_state()
api_key = get_groq_api_key()

with st.sidebar:
    st.subheader("PDF Q&A")

    if st.session_state.chain:
        st.caption(f"Loaded: {st.session_state.doc_name}")
    else:
        st.caption("No document loaded")

    st.markdown("---")
    st.markdown(
        f"""
        <div class="meta-row"><span>Pages</span><span>{st.session_state.doc_pages}</span></div>
        <div class="meta-row"><span>Chunks</span><span>{st.session_state.doc_chunks}</span></div>
        <div class="meta-row"><span>Questions</span><span>{st.session_state.total_questions}</span></div>
        <div class="meta-row"><span>Model</span><span>{html.escape(DEFAULT_MODEL)}</span></div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("---")
    col1, col2 = st.columns(2)
    with col1:
        if st.button("Clear chat", use_container_width=True):
            st.session_state.messages = []
            st.session_state.total_questions = 0
            st.rerun()
    with col2:
        if st.button("New PDF", use_container_width=True):
            reset_session()
            st.rerun()

    st.markdown("---")
    st.caption(
        "Stack: Streamlit, LangChain, FAISS, sentence-transformers (all-MiniLM-L6-v2), Groq."
    )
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

st.markdown('<div class="app-title">PDF Q&A</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="app-subtitle">Upload a PDF and ask questions grounded in its contents.</div>',
    unsafe_allow_html=True,
)

if not api_key:
    st.error(
        "GROQ_API_KEY is not configured. Add it to your local .env file or Streamlit Cloud Secrets."
    )
    st.stop()

if st.session_state.chain is None:
    uploaded = st.file_uploader("Upload a PDF", type=["pdf"])
    st.caption("Works with text-based PDFs such as notes, reports, textbooks, and papers.")

    if uploaded:
        try:
            with st.spinner(f"Indexing {uploaded.name}..."):
                chain, n_chunks, n_pages = index_pdf(uploaded, api_key, DEFAULT_MODEL)
            st.session_state.chain = chain
            st.session_state.doc_name = uploaded.name
            st.session_state.doc_pages = n_pages
            st.session_state.doc_chunks = n_chunks
            st.session_state.messages = [
                {
                    "role": "assistant",
                    "content": f"Indexed **{uploaded.name}** ({n_pages} pages, {n_chunks} chunks). Go ahead and ask a question.",
                    "sources": [],
                }
            ]
            st.rerun()
        except ValueError as err:
            st.warning(str(err))
        except Exception as err:
            st.error(f"Couldn't process the PDF: {err}")
else:
    col_doc, col_btn = st.columns([4, 1])
    with col_doc:
        st.markdown(
            f'<div class="doc-meta">Document: <strong>{html.escape(st.session_state.doc_name)}</strong> '
            f'({st.session_state.doc_pages} pages)</div>',
            unsafe_allow_html=True,
        )
    with col_btn:
        if st.button("Switch PDF", use_container_width=True):
            st.session_state.confirm_reset = True

    if st.session_state.confirm_reset:
        st.warning("Switching PDFs will clear the current chat.")
        c1, c2, _ = st.columns([1, 1, 3])
        with c1:
            if st.button("Confirm", use_container_width=True):
                reset_session()
                st.rerun()
        with c2:
            if st.button("Cancel", use_container_width=True):
                st.session_state.confirm_reset = False
                st.rerun()

    st.markdown("---")

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            sources = msg.get("sources") or []
            if sources:
                with st.expander(f"Sources ({len(sources)})", expanded=False):
                    for idx, src in enumerate(sources, 1):
                        snippet = html.escape(src["text"][:320]).replace("\n", " ")
                        st.markdown(
                            f'<span class="source-tag">Chunk {idx} · Page {src["page"]}</span>'
                            f'<div class="source-text">{snippet}...</div>',
                            unsafe_allow_html=True,
                        )

    if user_input := st.chat_input(f"Ask a question about {st.session_state.doc_name}"):
        st.session_state.messages.append({"role": "user", "content": user_input})

        with st.spinner("Searching document..."):
            try:
                result = st.session_state.chain.invoke({"query": user_input})
                answer = result["result"]
                source_data = [
                    {
                        "text": doc.page_content,
                        "page": format_page(doc.metadata),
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
                        "content": f"Something went wrong while generating the answer: `{err}`",
                        "sources": [],
                    }
                )
        st.rerun()
