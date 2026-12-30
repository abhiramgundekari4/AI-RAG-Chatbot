import csv
import io
import json
import os
import re
import tempfile

from langchain.chains import RetrievalQA
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq
from langchain_text_splitters import RecursiveCharacterTextSplitter

DEFAULT_MODEL = os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b")
MODEL_CHOICES = {
    "openai/gpt-oss-120b": "GPT-OSS 120B (stronger)",
    "openai/gpt-oss-20b": "GPT-OSS 20B (faster)",
}
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

QA_PROMPT = """Answer the question using only the context below.
If the answer isn't in the context, reply: "I couldn't find that in the uploaded document(s)."
Keep the answer clear and concise.

Context:
{context}

Question: {question}

Answer:"""


def load_uploaded_file(uploaded_file):
    """Load a PDF, TXT, or MD file into LangChain Documents."""
    name = uploaded_file.name
    ext = os.path.splitext(name)[1].lower()
    raw_bytes = uploaded_file.getvalue()

    if ext == ".pdf":
        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(raw_bytes)
                tmp_path = tmp.name
            docs = PyPDFLoader(tmp_path).load()
        finally:
            if tmp_path and os.path.exists(tmp_path):
                os.unlink(tmp_path)

        for doc in docs:
            doc.metadata["source"] = name
            page = doc.metadata.get("page")
            doc.metadata["page_label"] = page + 1 if isinstance(page, int) else "?"
        return docs

    if ext in {".txt", ".md"}:
        text = raw_bytes.decode("utf-8", errors="replace").strip()
        if not text:
            return []
        return [Document(page_content=text, metadata={"source": name, "page_label": None})]

    raise ValueError(f"Unsupported file type: {ext or 'unknown'}")


def split_documents(docs, chunk_size=600, chunk_overlap=60):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ".", " "],
    )
    return splitter.split_documents(docs)


def build_llm(api_key, model_name=DEFAULT_MODEL, temperature=0, max_tokens=2048):
    return ChatGroq(
        model_name=model_name,
        temperature=temperature,
        max_tokens=max_tokens,
        groq_api_key=api_key,
    )


def build_vectorstore(chunks, embeddings):
    return FAISS.from_documents(chunks, embeddings)


def build_qa_chain(vectorstore, api_key, model_name=DEFAULT_MODEL, k=4):
    retriever = vectorstore.as_retriever(search_kwargs={"k": k})
    llm = build_llm(api_key, model_name=model_name, temperature=0, max_tokens=2048)
    prompt = PromptTemplate(template=QA_PROMPT, input_variables=["context", "question"])
    return RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True,
        chain_type_kwargs={"prompt": prompt},
    )


def sample_chunks_text(chunks, max_chars=9000):
    """Pick chunks evenly across the list so summaries cover the whole document."""
    if not chunks:
        return ""

    total_len = sum(len(c.page_content) for c in chunks)
    if total_len <= max_chars:
        selected = chunks
    else:
        target_count = max(1, max_chars // max(1, total_len // len(chunks)))
        step = len(chunks) / target_count
        indices = sorted({min(len(chunks) - 1, int(i * step)) for i in range(target_count)})
        selected = [chunks[i] for i in indices]

    parts = []
    used = 0
    for c in selected:
        text = c.page_content.strip()
        if not text:
            continue
        if used + len(text) > max_chars and parts:
            break
        parts.append(text)
        used += len(text)
    return "\n\n---\n\n".join(parts)


def generate_bullet_points(chunks, api_key, model_name, detail="concise", doc_label="document"):
    excerpt = sample_chunks_text(chunks, max_chars=10000)
    if not excerpt:
        raise ValueError("Not enough text to summarize.")

    if detail == "detailed":
        instruction = (
            "Write a well-structured set of detailed bullet points grouped by topic or section. "
            "Cover key concepts, arguments, definitions, and concrete details."
        )
    else:
        instruction = (
            "Write 6 to 10 crisp bullet points capturing the main ideas and key facts. "
            "Keep each bullet to one or two sentences."
        )

    prompt = (
        f"You are summarizing '{doc_label}'. Use only the text below and do not invent details.\n"
        f"{instruction}\n\n"
        f"Text:\n{excerpt}"
    )
    llm = build_llm(api_key, model_name=model_name, temperature=0.2, max_tokens=2048)
    response = llm.invoke(prompt)
    return response.content.strip()


def parse_flashcards_json(raw_text):
    """Extract a list of {'q', 'a'} dicts from an LLM response."""
    cleaned = raw_text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if fence:
        cleaned = fence.group(1).strip()

    start = cleaned.find("[")
    end = cleaned.rfind("]")
    if start != -1 and end != -1 and end > start:
        cleaned = cleaned[start : end + 1]

    data = json.loads(cleaned)
    if not isinstance(data, list):
        raise ValueError("Flashcard output was not a JSON array.")

    cards = []
    for item in data:
        if not isinstance(item, dict):
            continue
        q = str(item.get("q") or item.get("question") or "").strip()
        a = str(item.get("a") or item.get("answer") or "").strip()
        if q and a:
            cards.append({"q": q, "a": a})

    if not cards:
        raise ValueError("No valid flashcards were returned.")
    return cards


def generate_flashcards(chunks, api_key, model_name, count=8, doc_label="document"):
    excerpt = sample_chunks_text(chunks, max_chars=9500)
    if not excerpt:
        raise ValueError("Not enough text to create flashcards.")

    prompt = (
        f"Create {count} study flashcards from '{doc_label}' using only the text below.\n"
        "Cover distinct, important concepts, definitions, or facts.\n"
        "Return ONLY a valid JSON array where each item has keys \"q\" (question) and \"a\" (concise answer).\n"
        "Do not include any extra text before or after the JSON array.\n\n"
        f"Text:\n{excerpt}"
    )
    llm = build_llm(api_key, model_name=model_name, temperature=0.2, max_tokens=3072)
    response = llm.invoke(prompt)
    return parse_flashcards_json(response.content)


def flashcards_to_csv(cards):
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["Question", "Answer"])
    for card in cards:
        writer.writerow([card["q"], card["a"]])
    return buf.getvalue().encode("utf-8")


def _select_chunks_for_topic(chunks, embeddings, topic, max_chars=5500):
    if topic and topic.strip():
        vs = FAISS.from_documents(chunks, embeddings)
        matched = vs.similarity_search(topic.strip(), k=min(8, len(chunks)))
        return sample_chunks_text(matched, max_chars=max_chars)
    return sample_chunks_text(chunks, max_chars=max_chars)


def compare_documents(
    name_a,
    chunks_a,
    name_b,
    chunks_b,
    embeddings,
    api_key,
    model_name,
    topic="",
):
    text_a = _select_chunks_for_topic(chunks_a, embeddings, topic, max_chars=5500)
    text_b = _select_chunks_for_topic(chunks_b, embeddings, topic, max_chars=5500)
    if not text_a or not text_b:
        raise ValueError("Both documents need extractable text to compare.")

    focus_line = f"Focus specifically on: {topic.strip()}.\n" if topic and topic.strip() else ""
    prompt = (
        f"Compare the two documents below using only the provided excerpts.\n"
        f"{focus_line}\n"
        "Structure the response with these exact markdown headings:\n"
        "### Overview\n"
        "A short paragraph describing how the two documents relate.\n\n"
        "### Similarities\n"
        "Bullet points covering shared ideas, facts, or themes.\n\n"
        "### Key Differences\n"
        "A concise markdown table comparing points side by side with columns: Topic | "
        f"{name_a} | {name_b}.\n\n"
        f"### Only in {name_a}\n"
        "Bullet points (or write 'Nothing notable in the excerpts.' if none).\n\n"
        f"### Only in {name_b}\n"
        "Bullet points (or write 'Nothing notable in the excerpts.' if none).\n\n"
        f"Document A ({name_a}):\n{text_a}\n\n"
        f"Document B ({name_b}):\n{text_b}"
    )
    llm = build_llm(api_key, model_name=model_name, temperature=0.1, max_tokens=3072)
    response = llm.invoke(prompt)
    return response.content.strip()


def format_source_label(metadata):
    source = metadata.get("source") or "Document"
    page_label = metadata.get("page_label")
    if page_label is None:
        return source
    return f"{source} · p. {page_label}"
